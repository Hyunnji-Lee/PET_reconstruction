"""Evaluate measurement-pilot checkpoints on independent validation count splits."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.activity_coordinates import decode_activity
from models.measurement_objectives import poisson_deviance
from models.osem_condition import osem_condition
from models.sampling import integrate_flow, load_checkpoint
from scripts.data.brainweb_dataset import resolve_path
from scripts.evaluation.metrics import scoped_image_metrics
from scripts.training.measurement_pilot_data import MeasurementSplitDataset


def crps_ensemble(samples, truth):
    first=np.abs(samples-truth).mean()
    pair=np.abs(samples[:,None]-samples[None,:]).mean()
    return float(first-.5*pair)


def write_csv(path, rows):
    if not rows: return
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data-root',type=Path,default=ROOT/'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm')
    p.add_argument('--split-manifest',type=Path)
    p.add_argument('--count-split-root',type=Path,default=ROOT/'runs/experiments/measurement_adjoint_pilot/count_splits')
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--split',choices=('validation',),default='validation')
    p.add_argument('--allow-independent-eval-count-split',action='store_true',
        help='Allow a separately generated held-out count split for validation data outside the training dataset.')
    p.add_argument('--draws',type=int,default=16);p.add_argument('--ode-steps',type=int,default=16)
    p.add_argument('--repeats',type=int,default=5);p.add_argument('--seed',type=int,default=7813)
    p.add_argument('--batch-size',type=int,default=1);p.add_argument('--max-cases',type=int)
    a=p.parse_args()
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','0')
    if visible!='0':raise RuntimeError('Use physical GPU0 for evaluation')
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    if min(a.draws,a.ode_steps,a.repeats,a.batch_size)<1:p.error('draws/steps/repeats/batch must be positive')
    data_root=resolve_path(a.data_root);split_manifest=resolve_path(a.split_manifest) if a.split_manifest else data_root/'model_split_manifest.json'
    count_root=resolve_path(a.count_split_root);checkpoint=resolve_path(a.checkpoint);out=resolve_path(a.out_dir)
    if out.exists() and any(out.iterdir()):raise FileExistsError(f'Refusing to overwrite nonempty evaluation directory: {out}')
    out.mkdir(parents=True,exist_ok=True)
    torch.cuda.set_device(0);device=torch.device('cuda:0')
    model,scale,ckpt=load_checkpoint(checkpoint,device);model.eval()
    manifest=json.loads((count_root/'manifest.json').read_text())
    training_args=ckpt['training_args']
    if Path(training_args['count_split_root']).resolve()!=count_root and not a.allow_independent_eval_count_split:
        raise ValueError('Checkpoint and evaluation count-split roots differ')
    if a.allow_independent_eval_count_split:
        split_path=resolve_path(a.split_manifest) if a.split_manifest else data_root/'model_split_manifest.json'
        if Path(manifest.get('source_split_manifest','')).resolve()!=split_path.resolve():
            raise ValueError('Independent evaluation count split does not match the requested validation manifest')
    if abs(float(training_args['input_fraction'])-manifest['input_fraction'])>1e-9 or abs(float(training_args['heldout_fraction'])-manifest['heldout_fraction'])>1e-9:
        raise ValueError('Checkpoint and evaluation count fractions differ')
    available_repeats=int(manifest.get('validation_repeats',1))
    if a.repeats>available_repeats:
        raise ValueError(f'Requested {a.repeats} repeats, but only {available_repeats} were prepared')
    repeat_count=a.repeats
    all_rows=[]
    for repeat in range(repeat_count):
        dataset=MeasurementSplitDataset(data_root,split_manifest,count_root,a.split,scale,
            repeat_index=repeat,include_expected=True)
        if a.max_cases is not None:
            from torch.utils.data import Subset
            dataset=Subset(dataset,list(range(min(a.max_cases,len(dataset)))))
        loader=DataLoader(dataset,batch_size=a.batch_size,shuffle=False,num_workers=0)
        generator=torch.Generator(device=device).manual_seed(a.seed+repeat)
        for batch_no,batch in enumerate(loader):
            target=batch['target'].to(device);y_input=batch['input_counts'].to(device);y_hold=batch['heldout_counts'].to(device)
            expected_full=batch['expected_sinogram'].to(device)
            input_budget=batch['input_budget'].to(device).reshape(-1);held_budget=batch['heldout_budget'].to(device).reshape(-1)
            transmission=batch['attenuation_factors'].to(device);full_exposure=batch['acquisition_scale'].to(device)
            input_exposure=full_exposure*manifest['input_fraction'];held_exposure=full_exposure*manifest['heldout_fraction']
            sino=torch.log1p(y_input)/torch.log1p(input_budget)[:,None,None,None]
            dose=torch.log10(input_budget/1_000_000.)
            spatial,source_activity=osem_condition(model,y_input,transmission,input_exposure,scale,return_activity=True)
            samples=integrate_flow(model,sino,None,None,dose,a.draws,a.draws,a.ode_steps,scale,generator,
                spatial_condition=spatial,readout='pixel',source_activity=source_activity)
            # Evaluation-only ROI/tissue reads; no mask is passed into the model or training objective.
            for local in range(len(batch['case_index'])):
                case_index=int(batch['case_index'][local]);record=manifest['cases'][a.split][case_index]
                case_dir=Path(record['case_path']);phantom_path=case_dir.parent/f'{case_dir.name}_phantom.npz'
                with np.load(phantom_path) as z:
                    truth=np.asarray(z['activity'],dtype=np.float32)
                    tm=np.asarray(z['target_roi'],dtype=np.float32)
                    rm=np.asarray(z['reference_roi'],dtype=np.float32)
                    labels=np.asarray(z['tissue_labels'])
                generated=samples[local].astype(np.float64)
                tw=tm.astype(np.float64);rw=rm.astype(np.float64)
                tw/=max(tw.sum(),1e-20);rw/=max(rw.sum(),1e-20)
                t_samples=(generated*tw).sum((1,2));r_samples=(generated*rw).sum((1,2))
                q_samples=t_samples/np.maximum(r_samples,1e-8)
                t_gt=float((truth*tw).sum());r_gt=float((truth*rw).sum());q_gt=t_gt/max(r_gt,1e-8)
                mean_image=generated.mean(0)
                brain=np.isin(labels,[1,2,3])
                image_scores=scoped_image_metrics(truth,mean_image,brain)
                lesion_mae=float((np.abs(mean_image-truth)*tm).sum()/max(float(tm.sum()),1e-20))
                # Each posterior mean is compared against the held-out Poisson split only.
                with torch.no_grad():
                    image_tensor=torch.as_tensor(mean_image,dtype=torch.float32,device=device)[None,None]
                    pred=model.pet_operator.forward(image_tensor,transmission[local:local+1],held_exposure[local:local+1])
                    dev=float(poisson_deviance(y_hold[local:local+1],pred).cpu())
                    expected_dev=float(poisson_deviance(expected_full[local:local+1]*manifest['heldout_fraction'],pred).cpu())
                subject_parts=case_dir.relative_to(data_root).parts
                all_rows.append(dict(case_path=record['case_path'],case_index=case_index,repeat_index=repeat,
                    subject_id=subject_parts[0] if subject_parts else case_dir.parent.name,
                    condition=case_dir.name,
                    qoi_ratio_truth=q_gt,qoi_ratio_mean=float(q_samples.mean()),qoi_ratio_bias=float(q_samples.mean()-q_gt),
                    qoi_ratio_mae=float(abs(q_samples.mean()-q_gt)),
                    qoi_ratio_crps=crps_ensemble(q_samples,q_gt),qoi_coverage90=float(np.quantile(q_samples,.05)<=q_gt<=np.quantile(q_samples,.95)),
                    target_activity_bias=float(t_samples.mean()-t_gt),target_activity_mae=float(abs(t_samples.mean()-t_gt)),
                    reference_activity_bias=float(r_samples.mean()-r_gt),reference_activity_mae=float(abs(r_samples.mean()-r_gt)),
                    full_image_mae=image_scores['full_mae'],brain_mae=image_scores['mae'],brain_ssim=image_scores['ssim'],
                    target_roi_voxel_mae=lesion_mae,
                    lesion_voxel_mae=lesion_mae if case_dir.name!='normal_matched' else float('nan'),
                    heldout_observed_deviance=dev,heldout_expected_deviance=expected_dev))
        print(f'completed validation repeat {repeat+1}/{repeat_count}',flush=True)
    write_csv(out/'observations.csv',all_rows)
    import pandas as pd
    frame=pd.DataFrame(all_rows)
    summary=frame.mean(numeric_only=True).to_dict()
    summary.update(checkpoint=str(checkpoint),split=a.split,draws=a.draws,ode_steps=a.ode_steps,
        repeats=repeat_count,roi_masks_used_for_model=False,roi_masks_used_for_training=False,
        qoi_roi_usage='evaluation only',heldout_metric='Poisson deviance against independent held-out count split')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
