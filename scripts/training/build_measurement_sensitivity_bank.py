"""Build train-only static and teacher-adjoint Poisson-sensitivity banks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.measurement_objectives import poisson_deviance
from models.sampling import load_checkpoint
from scripts.training.measurement_pilot_data import MeasurementSplitDataset, prepare_measurement_batch


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def normalize(v):
    flat = v.flatten(1)
    norm = flat.norm(dim=1).clamp_min(1e-20)
    return (flat / norm[:, None]).reshape_as(v), norm


def suffix_rollout(model, state, start_step, steps, sinogram, dose, spatial):
    z = state
    dt = 1. / steps
    for k in range(start_step, steps):
        t = torch.full((len(z),), k * dt, device=z.device, dtype=z.dtype)
        z = z + dt * model(z, t, sinogram, None, None, dose, spatial_condition=spatial)
    return z


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=ROOT / 'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm')
    p.add_argument('--split-manifest', type=Path)
    p.add_argument('--count-split-root', type=Path, default=ROOT / 'runs/experiments/measurement_adjoint_pilot/count_splits')
    p.add_argument('--teacher', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--times', type=float, nargs='+', default=(.125, .375, .625, .875))
    p.add_argument('--input-fraction', type=float, default=.8)
    p.add_argument('--heldout-fraction', type=float, default=.2)
    p.add_argument('--source-seed', type=int, default=82271)
    p.add_argument('--target-gradient-pressure', type=float, default=.25)
    p.add_argument('--target-endpoint-gradient-ratio', type=float, default=.25)
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES', '0') != '0':
        raise RuntimeError('Use physical GPU0 for bank construction')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    if a.steps < 1 or a.batch_size < 1 or not a.times:
        p.error('Positive steps/batch and nonempty times are required')
    if any(t <= 0 or t >= 1 or abs(round(t*a.steps)/a.steps-t) > 1e-7 for t in a.times):
        p.error('Each time must lie on the teacher Euler grid and be inside (0,1)')

    data_root = a.data_root.resolve()
    split_manifest = a.split_manifest.resolve() if a.split_manifest else data_root / 'model_split_manifest.json'
    count_root = a.count_split_root.resolve()
    count_manifest = json.loads((count_root / 'manifest.json').read_text())
    if count_manifest.get('status') != 'complete':
        raise ValueError('Count-split manifest is incomplete')
    if abs(count_manifest['input_fraction']-a.input_fraction) > 1e-9 or abs(count_manifest['heldout_fraction']-a.heldout_fraction) > 1e-9:
        raise ValueError('Count fractions differ from prepared splits')
    out = a.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty bank directory: {out}')
    out.mkdir(parents=True, exist_ok=True)

    torch.cuda.set_device(0)
    device = torch.device('cuda:0')
    torch.manual_seed(a.source_seed)
    torch.cuda.manual_seed(a.source_seed)
    source_generator = torch.Generator(device=device).manual_seed(a.source_seed)
    teacher, scale, checkpoint = load_checkpoint(a.teacher.resolve(), device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    dataset = MeasurementSplitDataset(data_root, split_manifest, count_root, 'train', scale)
    n, ntime = len(dataset), len(a.times)
    shape = (n, ntime, 1, 128, 128)
    static_bank = np.lib.format.open_memmap(out/'static_direction.npy', mode='w+', dtype=np.float16, shape=shape)
    adjoint_bank = np.lib.format.open_memmap(out/'adjoint_direction.npy', mode='w+', dtype=np.float16, shape=shape)
    static_pressure, adjoint_pressure, endpoint_ratios = [], [], []
    pixel_count = 128 * 128
    loader = DataLoader(dataset, batch_size=a.batch_size, shuffle=False, num_workers=0)

    for batch_no, batch in enumerate(loader):
        batchpack = prepare_measurement_batch(teacher, batch, device, scale,
            a.input_fraction, a.heldout_fraction, teacher.source_noise_std, source_generator)
        target, source = batchpack['target'], batchpack['source']
        sino, dose, spatial = batchpack['sinogram'], batchpack['dose'], batchpack['spatial']
        heldout, trans, held_exp = batchpack['y_heldout'], batchpack['transmission'], batchpack['heldout_exposure']

        # One frozen-teacher endpoint per case defines the static measurement sensitivity.
        with torch.no_grad():
            teacher_endpoint = suffix_rollout(teacher, source, 0, a.steps, sino, dose, spatial)
        endpoint_leaf = teacher_endpoint.detach().requires_grad_(True)
        endpoint_image = (endpoint_leaf * scale).clamp_min(0.)
        endpoint_mean = teacher.pet_operator.forward(endpoint_image, trans, held_exp)
        endpoint_obj = poisson_deviance(heldout, endpoint_mean, reduction='none')
        static_grad = torch.autograd.grad(endpoint_obj.sum(), endpoint_leaf)[0].detach()
        static_dir, static_norm = normalize(static_grad)

        indices = batch['case_index'].numpy()
        for ti, time in enumerate(a.times):
            start_step = int(round(time * a.steps))
            bridge = ((1.-time)*source + time*target).detach()
            leaf = bridge.requires_grad_(True)
            suffix = suffix_rollout(teacher, leaf, start_step, a.steps, sino, dose, spatial)
            image = (suffix * scale).clamp_min(0.)
            predicted = teacher.pet_operator.forward(image, trans, held_exp)
            dev = poisson_deviance(heldout, predicted, reduction='none')
            adj_grad = torch.autograd.grad(dev.sum(), leaf)[0].detach()
            adj_dir, _ = normalize(adj_grad)
            static_bank[indices, ti] = static_dir.half().cpu().numpy()
            adjoint_bank[indices, ti] = adj_dir.half().cpu().numpy()

            # Train-only scale calibration for directional losses. This measures output-space pressure,
            # not parameter-gradient or Adam-update equivalence.
            with torch.no_grad():
                tvec = torch.full((len(bridge),), float(time), device=device)
                residual = teacher(bridge, tvec, sino, None, None, dose, spatial_condition=spatial) - (target-source)
                en = residual.flatten(1).norm(dim=1).clamp_min(1e-20)
                for direction, store in ((static_dir, static_pressure), (adj_dir, adjoint_pressure)):
                    projection = (direction.flatten(1)*residual.flatten(1)).sum(1)
                    action = direction.flatten(1)*projection[:, None]
                    store.extend((pixel_count*action.norm(dim=1)/en).cpu().tolist())
                base_grad_norm = (2.*residual.flatten(1)/pixel_count).norm(dim=1).clamp_min(1e-20)
                endpoint_ratios.extend((static_norm/base_grad_norm).cpu().tolist())
        if (batch_no+1) % 20 == 0 or batch_no == 0:
            print(f'bank cases {min((batch_no+1)*a.batch_size,n)}/{n}', flush=True)

    static_bank.flush(); adjoint_bank.flush()
    med_s = float(np.median(static_pressure)); med_a = float(np.median(adjoint_pressure))
    rho = a.target_gradient_pressure / (max(med_s, med_a) + a.target_gradient_pressure)
    endpoint_ratio = float(np.median(endpoint_ratios))
    endpoint_weight = a.target_endpoint_gradient_ratio / max(endpoint_ratio, 1e-20)
    meta = dict(status='complete', kind='mask_free_measurement_sensitivity_bank',
        data_root=str(data_root), split_manifest=str(split_manifest), count_split_root=str(count_root),
        count_split_manifest_sha256=hashlib.sha256((count_root/'manifest.json').read_bytes()).hexdigest(),
        split='train', teacher_checkpoint=str(a.teacher.resolve()), teacher_sha256=sha256(a.teacher.resolve()),
        teacher_epoch=int(checkpoint['epoch']), activity_scale=scale, steps=a.steps, times=list(a.times),
        input_fraction=a.input_fraction, heldout_fraction=a.heldout_fraction,
        static_shape=list(shape), adjoint_shape=list(shape),
        static_sha256=sha256(out/'static_direction.npy'), adjoint_sha256=sha256(out/'adjoint_direction.npy'),
        metric_calibration=dict(target_output_gradient_pressure=a.target_gradient_pressure,
            static_median_pressure=med_s, adjoint_median_pressure=med_a, rho=float(rho)),
        endpoint_loss_calibration=dict(target_endpoint_gradient_ratio=a.target_endpoint_gradient_ratio,
            median_endpoint_to_velocity_gradient_ratio=endpoint_ratio, poisson_weight=float(endpoint_weight)),
        roi_masks_used=False, test_split_used=False,
        limitations=['Calibration is train-only output-space scaling, not parameter-gradient or optimizer-update matching.',
                     'Teacher directions are fixed banks; they are not recomputed from the student during training.',
                     'Phantom GT images remain the standard CFM velocity targets in this pilot.'])
    (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(json.dumps(dict(status='complete', rho=rho, endpoint_weight=endpoint_weight,
                          static_pressure_median=med_s, adjoint_pressure_median=med_a,
                          endpoint_gradient_ratio=endpoint_ratio, out=str(out)), indent=2), flush=True)


if __name__ == '__main__':
    main()
