"""Train mask-free measurement-loss CFM pilot arms A-D on phantom splits."""
import argparse
import csv
import hashlib
import json
import os
import random
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.activity_coordinates import decode_activity
from models.conditional_fm import ConditionalFMUNet
from models.measurement_objectives import (integrate_differentiable,
    normalized_directional_penalty, poisson_deviance)
from models.osem_condition import attach_osem_operator
from scripts.data.brainweb_dataset import resolve_path
from scripts.training.measurement_pilot_data import MeasurementSplitDataset, prepare_measurement_batch


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed(seed)


def save_checkpoint(path, model, optimizer, epoch, val_fm, args, best_val):
    torch.save(dict(epoch=epoch, validation_loss=val_fm, best_validation_loss=best_val,
        model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
        model_config=model.get_config(), activity_scale=args.activity_scale,
        training_args=vars(args)), path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=('A','B','C','D'), required=True)
    p.add_argument('--data-root', type=Path, default=ROOT/'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm')
    p.add_argument('--split-manifest', type=Path)
    p.add_argument('--count-split-root', type=Path, default=ROOT/'runs/experiments/measurement_adjoint_pilot/count_splits')
    p.add_argument('--bank-dir', type=Path)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=20); p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--learning-rate', type=float, default=2e-4); p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--base-channels', type=int, default=32); p.add_argument('--activity-scale', type=float, default=6.)
    p.add_argument('--source-noise-std', type=float, default=1.); p.add_argument('--osem-iterations', type=int, default=10)
    p.add_argument('--osem-subsets', type=int, default=6); p.add_argument('--input-fraction', type=float, default=.8)
    p.add_argument('--heldout-fraction', type=float, default=.2); p.add_argument('--flow-steps', type=int, default=8)
    p.add_argument('--directional-calibration', choices=('shared','per-arm'), default='shared',
        help='For C/D, use the original shared rho or calibrate each direction to the same output-space pressure.')
    p.add_argument('--seed', type=int, default=2027); p.add_argument('--num-workers', type=int, default=0)
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1 or a.flow_steps < 1:
        p.error('epochs, batch size, and flow steps must be positive')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    if visible not in ('0','3'):
        raise RuntimeError('Use physical GPU0 or GPU3')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    data_root = resolve_path(a.data_root)
    split_manifest = resolve_path(a.split_manifest) if a.split_manifest else data_root/'model_split_manifest.json'
    count_root = resolve_path(a.count_split_root)
    a.data_root=data_root; a.split_manifest=split_manifest; a.count_split_root=count_root
    count_manifest = json.loads((count_root/'manifest.json').read_text())
    if abs(count_manifest['input_fraction']-a.input_fraction)>1e-9 or abs(count_manifest['heldout_fraction']-a.heldout_fraction)>1e-9:
        p.error('CLI count fractions differ from prepared split manifest')
    bank = None
    if a.arm in ('C','D'):
        if a.bank_dir is None:
            p.error('C/D require --bank-dir')
        bank_dir = resolve_path(a.bank_dir)
        bank = json.loads((bank_dir/'manifest.json').read_text())
        if bank.get('status') != 'complete' or bank.get('kind') != 'mask_free_measurement_sensitivity_bank':
            p.error('Invalid measurement bank')
        if Path(bank['data_root']).resolve() != data_root.resolve() or Path(bank['count_split_root']).resolve() != count_root.resolve():
            p.error('Bank data/count roots differ from training inputs')
        if abs(bank['input_fraction']-a.input_fraction)>1e-9 or abs(bank['heldout_fraction']-a.heldout_fraction)>1e-9:
            p.error('Bank count fractions differ')
    if a.arm == 'B':
        if a.bank_dir is None:
            p.error('B requires the train-only calibration manifest in --bank-dir')
        bank_dir = resolve_path(a.bank_dir)
        bank = json.loads((bank_dir/'manifest.json').read_text())
        if bank.get('status') != 'complete':
            p.error('Endpoint-loss calibration manifest is incomplete')
    run = resolve_path(a.run_dir)
    if run.exists() and any(run.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty run directory: {run}')
    run.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0); device=torch.device('cuda:0'); seed_all(a.seed)
    train = MeasurementSplitDataset(data_root, split_manifest, count_root, 'train', a.activity_scale)
    val = MeasurementSplitDataset(data_root, split_manifest, count_root, 'validation', a.activity_scale)
    loader_rng=torch.Generator().manual_seed(a.seed)
    train_loader=DataLoader(train,batch_size=a.batch_size,shuffle=True,num_workers=a.num_workers,
        pin_memory=True,generator=loader_rng)
    val_loader=DataLoader(val,batch_size=a.batch_size,shuffle=False,num_workers=0,pin_memory=True)
    model=ConditionalFMUNet(base_channels=a.base_channels,source_noise_std=a.source_noise_std,
        osem_iterations=a.osem_iterations,osem_subsets=a.osem_subsets).to(device)
    attach_osem_operator(model,data_root/'projection_matrix.pt',device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.learning_rate,weight_decay=a.weight_decay)
    rho=0.
    if a.arm in ('C','D'):
        calibration=bank['metric_calibration']
        if a.directional_calibration=='per-arm':
            key='static_median_pressure' if a.arm=='C' else 'adjoint_median_pressure'
            target=float(calibration['target_output_gradient_pressure'])
            pressure=float(calibration[key])
            rho=target/(pressure+target)
        else:
            rho=float(calibration['rho'])
    dc_weight=float(bank['endpoint_loss_calibration']['poisson_weight']) if a.arm=='B' else 0.
    direction_array=None
    if a.arm in ('C','D'):
        direction_name='static_direction.npy' if a.arm=='C' else 'adjoint_direction.npy'
        direction_array=np.load(resolve_path(a.bank_dir)/direction_name,mmap_mode='r')
        if direction_array.shape[0]!=len(train) or direction_array.shape[-3:]!=(1,128,128):
            p.error('Measurement direction bank shape mismatch')
    count_split_manifest=json.loads((count_root/'manifest.json').read_text())
    args_dict=vars(a).copy()
    config=dict(arm=a.arm,parameters=sum(x.numel() for x in model.parameters()),data_root=str(data_root),
        split_manifest=str(split_manifest),count_split_root=str(count_root),count_split_manifest_sha256=hashlib.sha256((count_root/'manifest.json').read_bytes()).hexdigest(),
        input_fraction=a.input_fraction,heldout_fraction=a.heldout_fraction,activity_scale=a.activity_scale,
        endpoint_poisson_weight=dc_weight,qoi_rho=rho,directional_calibration=a.directional_calibration,
        roi_masks_used_for_training=False,
        ground_truth_used_as_cfm_target=True,checkpoint_selection='unweighted velocity MSE on fixed validation input split',
        bank_dir=str(resolve_path(a.bank_dir)) if a.bank_dir else None,training_args=args_dict)
    (run/'config.json').write_text(json.dumps(config,indent=2,default=str)+'\n')
    best=float('inf')
    with (run/'losses.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','train_total','train_fm','train_measurement','validation_fm'])
        writer.writeheader()
        train_gen=torch.Generator(device=device).manual_seed(a.seed+20000)
        for epoch in range(1,a.epochs+1):
            model.train(); sums=np.zeros(3,dtype=np.float64); nobs=0
            for batch in train_loader:
                bp=prepare_measurement_batch(model,batch,device,a.activity_scale,a.input_fraction,
                    a.heldout_fraction,a.source_noise_std,train_gen)
                target,source=bp['target'],bp['source']; bsz=len(target)
                time=torch.rand((bsz,),device=device,generator=train_gen)
                t=time[:,None,None,None]
                state=(1.-t)*source+t*target
                velocity=model(state,time,bp['sinogram'],None,None,bp['dose'],spatial_condition=bp['spatial'])
                residual=velocity-(target-source)
                fm=residual.square().flatten(1).mean(1).mean()
                measurement=fm.new_zeros(())
                if a.arm=='B':
                    endpoint=integrate_differentiable(model,source,bp['sinogram'],bp['dose'],bp['spatial'],a.flow_steps)
                    image=decode_activity(endpoint,'linear',a.activity_scale,nonnegative=True)
                    expected=model.pet_operator.forward(image,bp['transmission'],bp['heldout_exposure'])
                    measurement=poisson_deviance(bp['y_heldout'],expected)
                    loss=fm+dc_weight*measurement
                elif a.arm in ('C','D'):
                    cases=batch['case_index'].numpy()
                    time_bin=torch.floor(time.detach()*direction_array.shape[1]).long().clamp(0,direction_array.shape[1]-1).cpu().numpy()
                    directions=np.stack([direction_array[c,ti] for c,ti in zip(cases,time_bin)]).astype(np.float32)
                    direction=torch.from_numpy(directions).to(device=device,dtype=residual.dtype)
                    metric=normalized_directional_penalty(residual,direction)
                    loss=(1.-rho)*fm+rho*metric
                else:
                    loss=fm
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                sums += np.asarray([float(loss.detach()),float(fm.detach()),float(measurement.detach())])*bsz
                nobs += bsz
            model.eval();val_sum=0.;val_n=0
            val_gen=torch.Generator(device=device).manual_seed(a.seed+100000)
            with torch.no_grad():
                for batch in val_loader:
                    bp=prepare_measurement_batch(model,batch,device,a.activity_scale,a.input_fraction,
                        a.heldout_fraction,a.source_noise_std,val_gen)
                    target,source=bp['target'],bp['source'];bsz=len(target)
                    time=torch.rand((bsz,),device=device,generator=val_gen);t=time[:,None,None,None]
                    state=(1.-t)*source+t*target
                    velocity=model(state,time,bp['sinogram'],None,None,bp['dose'],spatial_condition=bp['spatial'])
                    val_sum+=float((velocity-(target-source)).square().flatten(1).mean(1).sum());val_n+=bsz
            val_fm=val_sum/val_n
            writer.writerow(dict(epoch=epoch,train_total=sums[0]/nobs,train_fm=sums[1]/nobs,
                train_measurement=sums[2]/nobs,validation_fm=val_fm));f.flush()
            if val_fm<best:
                best=val_fm;save_checkpoint(run/'best.pt',model,optimizer,epoch,val_fm,a,best)
            save_checkpoint(run/'last.pt',model,optimizer,epoch,val_fm,a,best)
            print(f'arm={a.arm} epoch={epoch} total={sums[0]/nobs:.6g} fm={sums[1]/nobs:.6g} '
                  f'meas={sums[2]/nobs:.6g} val_fm={val_fm:.6g} best={best:.6g}',flush=True)


if __name__=='__main__':
    main()
