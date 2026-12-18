"""Independent full dataset using the validated TorchRadon128 PET operator.

Copies phantoms; preserves subject splits, lesion cases and count budgets.
Stores known simulation transmission/exposure for ROI-free online OSEM.
"""
import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.pet_torch_radon import TorchRadonPET


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm'))
    p.add_argument('--out',type=Path,required=True,help='A new independent output directory; the frozen source is never overwritten')
    p.add_argument('--matrix',type=Path,default=None,help='Defaults to SOURCE/projection_matrix.pt')
    args=p.parse_args()
    args.matrix=args.matrix or args.source/'projection_matrix.pt'
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Set CUDA_VISIBLE_DEVICES=0')
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError(args.out)
    args.out.mkdir(parents=True);torch.set_num_threads(4);torch.cuda.set_device(0)
    m=json.loads((args.source/'dataset_manifest.json').read_text());s=json.loads((args.source/'model_split_manifest.json').read_text())
    shutil.copyfile(args.matrix,args.out/'projection_matrix.pt')
    op=TorchRadonPET().load_matrix(args.out/'projection_matrix.pt')
    geometry=copy.deepcopy(m['image_grid'])
    geometry.update(measurement_model='TorchRadon sparse impulse-response P; 4mm Gaussian PSF; tissue attenuation; known simulator exposure; Poisson',
        projector_backend='torchradon_sparse_matched',operator_file='projection_matrix.pt')
    records=[]
    for start in range(0,len(m['samples']),32):
        batch=m['samples'][start:start+32];loaded=[];oldfolders=[];budgets=[];seeds=[]
        for row in batch:
            rel=Path(row['subject_id'])/f"z{row['z']:03d}"/f"pattern{row['pattern_id']:02d}"/row['case']
            folder=args.source/rel;oldfolders.append(folder)
            with np.load(folder.parent/(folder.name+'_phantom.npz')) as f:
                loaded.append((f['activity'],f['attenuation_mu_cm_inv']))
            with np.load(folder/'count20_counts.npz') as f:
                budgets.append(int(f['target_counts']));seeds.append(int(f['seed']))
        activity=torch.tensor(np.stack([a for a,mu in loaded]),device='cuda:0')[:,None]
        mu=torch.tensor(np.stack([mu for a,mu in loaded]),device='cuda:0')[:,None]
        transmission=op.transmission(mu);shape=op.forward(activity,transmission,1.)
        n=torch.tensor(budgets,device='cuda:0')[:,None,None,None]
        exposure=n/shape.sum((1,2,3),keepdim=True);expected=shape*exposure
        assert torch.allclose(expected.sum((1,2,3)),n.flatten().float(),rtol=1e-6)
        expected=expected[:,0].cpu().numpy();transmission=transmission[:,0].cpu().numpy();exposure=exposure.flatten().cpu().numpy()
        for i,(row,old) in enumerate(zip(batch,oldfolders)):
            rel=old.relative_to(args.source);dest=args.out/rel;dest.mkdir(parents=True)
            observed=np.random.default_rng(seeds[i]).poisson(expected[i]).astype(np.uint32)
            np.savez_compressed(dest/'count20_counts.npz',expected_sinogram=expected[i],observed_sinogram=observed,
                target_counts=np.int64(budgets[i]),seed=np.uint32(seeds[i]),acquisition_scale=np.float64(exposure[i]),
                attenuation_factors=transmission[i],angles_deg=np.arange(0,180,2,dtype=np.float32),
                count_fraction=np.float32(.2),full_volume_reference_counts=500_000_000,
                projector_backend='torchradon_sparse_matched')
            phantom=dest.parent/(dest.name+'_phantom.npz')
            shutil.copyfile(old.parent/(old.name+'_phantom.npz'),phantom)
            meta=json.loads((old/'metadata.json').read_text())
            meta.update(image_grid=geometry,acquisition_scale=float(exposure[i]),
                measurement_regeneration_source=str(old),projector_backend='torchradon_sparse_matched')
            (dest/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
            new=copy.deepcopy(row);new.update(folder=str(dest),phantom_file=str(phantom));records.append(new)
        if len(records)%512==0 or len(records)==len(m['samples']):print(f'TorchRadon cases {len(records)}/{len(m["samples"])}',flush=True)
    m.update(samples=records,image_grid=geometry,measurement_regeneration_source=str(args.source))
    m['activity_and_projector_assumptions']['matched128_measurements']=geometry
    s.update(root=str(args.out),image_grid=geometry)
    for name,ids in s['subject_ids_by_split'].items():
        s['split_summary'][name]['activity_case_paths']=[r['folder'] for r in records if r['subject_id'] in ids]
    s['noise_sampling'].update(validation_repeats=str(args.out/'repeated_poisson_validation'),test_repeats=str(args.out/'repeated_poisson_test'))
    for name in ['count_calibration.json','count_allocation.csv','lesion_placements.csv','slice_replacements.csv']:
        source=args.source/name
        if source.exists():shutil.copyfile(source,args.out/name)
    a=json.loads((args.source/'count_protocol_audit.json').read_text())
    a.update(projector_backend='torchradon_sparse_matched',heldout_noise_repeats='Generate anew for TorchRadon expectations')
    a.pop('validation_noise_measurements',None);a.pop('test_noise_measurements',None)
    for name,obj in [('dataset_manifest.json',m),('model_split_manifest.json',s),('count_protocol_audit.json',a)]:
        (args.out/name).write_text(json.dumps(obj,indent=2)+'\n')
    print('Independent TorchRadon dataset complete',flush=True)


if __name__=='__main__':main()
