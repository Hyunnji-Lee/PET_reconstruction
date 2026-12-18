"""Independent60slice/subject held-out set, preserving old48cases byte-for-byte.

Reproduces native block averaging, majority tissue labels and128pixel area
averaging. Checks reconstruction of old phantoms before adding new slices.
Select validation (default) or test; source assets are never modified or linked.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import netCDF4
import numpy as np
import pandas as pd
from scipy import ndimage
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.pet_torch_radon import TorchRadonPET

SOURCE=ROOT/'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm'
OUT=ROOT/'data/processed/brainweb_pet2d_validation60_torchradon128_count20'
CASES=[('normal_matched',0.),('lesion_0.5x_wm',.5),('lesion_1x_wm',1.),('lesion_1.5x_wm',1.5)]
MU=np.array([0,.096,.096,.096,.086,.096,.096,.145,.096,.096,.096,.145],dtype=np.float32)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seed_for(*parts):return int.from_bytes(hashlib.sha256('|'.join(map(str,parts)).encode()).digest()[:4],'little')
def write(path,value):path.write_text(json.dumps(value,indent=2,default=str)+'\n')


def read_minc(path):
    # BrainWeb scalar MINC variables need netCDF4; nibabel's older bundled
    # netCDF reader fails on some fuzzy MINC files. Decode real ranges explicitly.
    with netCDF4.Dataset('memory',memory=gzip.open(path,'rb').read()) as f:
        f.set_auto_maskandscale(False);v=f['image'];raw=np.asarray(v[:]);valid=np.asarray(v.valid_range)
        if v.signtype=='unsigned':raw=raw.view(np.uint8)
        lo=np.asarray(f['image-min'][:]);hi=np.asarray(f['image-max'][:])
        if lo.ndim:lo=lo[:,None,None];hi=hi[:,None,None]
        return ((raw.astype(np.float32)-valid[0])/(valid[1]-valid[0])*(hi-lo)+lo).astype(np.float32)


def block_mean(volume):
    z,y,x=volume.shape
    if z%2 or y%2 or x%2:raise ValueError('Expected even half-mm native dimensions')
    return volume.reshape(z//2,2,y//2,2,x//2,2).mean((1,3,5),dtype=np.float32)


def native_subject(subject):
    raw=ROOT/'data/raw/brainweb/normal_20'/subject
    gm=block_mean(read_minc(raw/f'{subject}_gry.mnc.gz'))
    wm=block_mean(read_minc(raw/f'{subject}_wht.mnc.gz'))
    labels=read_minc(raw/f'{subject}_crisp.mnc.gz').astype(np.uint8)
    shape=labels.shape;mode=np.zeros((shape[0]//2,shape[1]//2,shape[2]//2),dtype=np.uint8);maximum=np.zeros_like(mode)
    for label in range(12):
        counts=(labels==label).reshape(shape[0]//2,2,shape[1]//2,2,shape[2]//2,2).sum((1,3,5),dtype=np.uint8)
        update=counts>maximum;mode[update]=label;maximum[update]=counts[update]
    # Tie goes to smallest label, matching argmax of class block occupancies.
    return dict(gm=np.pad(gm,((0,0),(0,0),(18,18))),wm=np.pad(wm,((0,0),(0,0),(18,18))),labels=np.pad(mode,((0,0),(0,0),(18,18))))


def area_matrix(source=217,destination=128):
    edges=np.linspace(0,source,destination+1);i=np.arange(source)
    return np.maximum(0,np.minimum(edges[1:,None],i[None,:]+1)-np.maximum(edges[:-1,None],i[None,:]))/(source/destination)


def area(image,matrix):return (matrix@image@matrix.T).astype(np.float32)


def circle(center,shape=(217,217),radius=6):
    y,x=np.ogrid[:shape[0],:shape[1]]
    return (y-center[0])**2+(x-center[1])**2<=radius**2


def masks(native,z,center):
    target=circle(center)
    confident=(native['labels'][z]==3)&(native['wm'][z]>=.8)
    if not (native['labels'][z][target]==3).all():raise ValueError('Target not contained in crisp WM')
    if native['wm'][z,center[0],center[1]]<.8:raise ValueError('Target center not in high-confidence WM')
    reference=confident&(native['gm'][z]<=.05)&~target
    if not reference.any():raise ValueError('Empty reference ROI')
    return target,reference


def choose_slices(feasible,required,count=60):
    feasible=sorted(set(feasible));required=sorted(set(required))
    if len(feasible)<count or not set(required)<=set(feasible):raise ValueError('Insufficient feasible slices or required slice invalid')
    grid=np.linspace(feasible[0],feasible[-1],count);slots={}
    for z in required:
        slot=min((i for i in range(count) if i not in slots),key=lambda i:abs(grid[i]-z));slots[slot]=z
    used=set(required)
    for slot in range(count):
        if slot in slots:continue
        z=min((z for z in feasible if z not in used),key=lambda z:(abs(z-grid[slot]),z));slots[slot]=z;used.add(z)
    return sorted(slots.values())


def center_candidates(native,z):
    valid=native['labels'][z]==3
    structure=circle((6,6),(13,13))
    return np.argwhere(ndimage.binary_erosion(valid,structure=structure,border_value=0)&(native['wm'][z]>=.8))


def project_fields(native,z,matrix):
    labels=native['labels'][z]
    # Keep double precision until categorical argmax: rounding fractional
    # occupancies first can turn near-ties into different tissue labels.
    inside=np.zeros_like(labels,dtype=bool);inside[:,18:-18]=True
    # Historical class-occupancy maps were zero-padded individually; padded
    # columns therefore have zero occupancy even in background class0.
    memberships=np.stack([matrix@((labels==k)&inside)@matrix.T for k in range(12)])
    return dict(activity=area(4*native['gm'][z]+native['wm'][z],matrix),wm_fuzzy=area(native['wm'][z],matrix),
                tissue_labels=memberships.argmax(0).astype(np.uint8),attenuation_mu_cm_inv=area(MU[labels],matrix))


def verify_original(subject,native,records,matrix,calibration):
    checks=[]
    mass=float((4*native['gm']+native['wm']).sum(dtype=np.float64))
    rel=abs(mass/calibration[subject]['full_normal_activity_integral']-1)
    if rel>1e-6:raise ValueError(f'Full-volume activity calibration changed: {subject} {rel}')
    for z in sorted({r['z'] for r in records}):
        fields=project_fields(native,z,matrix)
        for record in [r for r in records if r['z']==z and r['case']=='normal_matched']:
            old=Path(record['folder']);old=old if old.is_absolute() else ROOT/old
            meta=json.loads((old/'metadata.json').read_text());center=list(meta['native_center_yx']);center[1]+=18
            target,reference=masks(native,z,center)
            expected=dict(fields,target_roi=area(target.astype(np.float32),matrix),reference_roi=area(reference.astype(np.float32),matrix))
            with np.load(old.parent/(old.name+'_phantom.npz')) as f:
                for key,value in expected.items():
                    delta=float(np.abs(value.astype(float)-f[key]).max())
                    limit=0 if key=='tissue_labels' else 2e-6
                    if delta>limit:raise ValueError(f'Old phantom mismatch {subject} z{z} {key}: {delta}')
                    checks.append(dict(subject=subject,z=z,pattern=record['pattern_id'],field=key,max_abs_error=delta,full_volume_activity_relative_error=rel))
    return checks


def save_measurement(folder,expected,transmission,exposure,count,case_seed,qtrue,nativeq,repeats):
    folder.mkdir(parents=True,exist_ok=True)
    observed=np.random.default_rng(case_seed).poisson(expected).astype(np.uint32)
    np.savez_compressed(folder/'count20_counts.npz',expected_sinogram=expected,observed_sinogram=observed,
                        target_counts=np.int64(count),seed=np.uint32(case_seed),acquisition_scale=np.float64(exposure),
                        attenuation_factors=transmission,angles_deg=np.arange(0,180,2,dtype=np.float32),count_fraction=np.float32(.2),
                        full_volume_reference_counts=np.int64(500_000_000),projector_backend='torchradon_sparse_matched')
    rel=folder.relative_to(repeats.parent);dest=repeats/rel;dest.mkdir(parents=True,exist_ok=True)
    seeds=np.random.SeedSequence([case_seed,871]).generate_state(100)
    samples=np.stack([np.random.default_rng(int(seed)).poisson(expected).astype(np.uint32) for seed in seeds])
    np.savez_compressed(dest/'count20_repeats.npz',observed_sinograms=samples,replicate_seeds=seeds,expected_sinogram=expected,
                        angles_deg=np.arange(0,180,2,dtype=np.float32),target_counts=np.int64(count),ground_truth_roi_ratio=np.float64(qtrue))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=None);p.add_argument('--check-only',action='store_true')
    p.add_argument('--split',choices=['validation','test'],default='validation');args=p.parse_args()
    if args.out is None:args.out=OUT if args.split=='validation' else ROOT/'data/processed/brainweb_pet2d_test60_torchradon128_count20'
    heldout=args.split
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ['0','3']:raise RuntimeError('Physical GPU0/3 only')
    torch.set_num_threads(2);torch.cuda.set_device(0)
    original=json.loads((SOURCE/'dataset_manifest.json').read_text());split=json.loads((SOURCE/'model_split_manifest.json').read_text())
    calibration=json.loads((SOURCE/'count_calibration.json').read_text());subjects=split['subject_ids_by_split'][heldout]
    assert len(subjects)==2 and set(subjects).isdisjoint(split['subject_ids_by_split']['train'])
    other='test' if heldout=='validation' else 'validation'
    assert set(subjects).isdisjoint(split['subject_ids_by_split'][other])
    source_hash={str(p):sha(p) for p in [SOURCE/'dataset_manifest.json',SOURCE/'model_split_manifest.json',SOURCE/'projection_matrix.pt']}
    if args.out.exists() and any(args.out.iterdir()):
        status=args.out/'build_status.json'
        if not status.exists() or json.loads(status.read_text()).get('status')!='building' or any(args.out.rglob('*_phantom.npz')):
            raise FileExistsError(args.out)
        print('Retrying preparation-only directory; no generated cases exist.',flush=True)
    args.out.mkdir(parents=True,exist_ok=True);write(args.out/'build_status.json',dict(status='building',source=str(SOURCE),split=heldout))
    matrix=area_matrix();records=[];checks=[];selection=[];placement=[]
    op=TorchRadonPET().load_matrix(SOURCE/'projection_matrix.pt')
    shutil.copyfile(SOURCE/'projection_matrix.pt',args.out/'projection_matrix.pt')
    shutil.copyfile(SOURCE/'count_calibration.json',args.out/'count_calibration.json')
    repeats=args.out/f'repeated_poisson_{heldout}';repeats.mkdir(exist_ok=True)
    pool=ThreadPoolExecutor(max_workers=4);pending=[];begun=time.monotonic();copied=0;new=0
    try:
        for subject in subjects:
            print(f'Loading raw anatomy {subject}',flush=True);native=native_subject(subject)
            old_records=[r for r in original['samples'] if r['subject_id']==subject]
            checks.extend(verify_original(subject,native,old_records,matrix,calibration))
            pd.DataFrame(checks).to_csv(args.out/'source_reproduction_checks.csv',index=False)
            print(f'Old GT/masks/attenuation/labels reproduced: {subject}',flush=True)
            if args.check_only:continue
            candidates={z:center_candidates(native,z) for z in range(23,139)}
            feasible=[z for z,c in candidates.items() if len(c)>=2]
            selected=choose_slices(feasible,{r['z'] for r in old_records},60)
            for z in selected:
                existing=[r for r in old_records if r['z']==z]
                selection.append(dict(subject=subject,z=z,existing=bool(existing),feasible_centers=len(candidates[z])))
                if existing:
                    assert len(existing)==8
                    for record in existing:
                        old=Path(record['folder']);old=old if old.is_absolute() else ROOT/old;rel=old.relative_to(SOURCE);dest=args.out/rel
                        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(old,dest,symlinks=False)
                        shutil.copyfile(old.parent/(old.name+'_phantom.npz'),dest.parent/(dest.name+'_phantom.npz'))
                        rd=repeats/rel;rd.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(SOURCE/f'repeated_poisson_{heldout}'/rel,rd,symlinks=False)
                        update=copy.deepcopy(record);update.update(folder=str(dest),phantom_file=str(dest.parent/(dest.name+'_phantom.npz')),preserved_original=True);records.append(update);copied+=1
                    continue
                fields=project_fields(native,z,matrix);allowed=candidates[z];rng=np.random.default_rng(seed_for(2027,subject,z,'centers'))
                first=allowed[rng.integers(len(allowed))];dist=np.linalg.norm(allowed-first,axis=1);far=allowed[dist>=12]
                second=far[rng.integers(len(far))] if len(far) else allowed[int(np.argmax(dist))]
                payload=[]
                for pattern,center in enumerate([first,second]):
                    target,reference=masks(native,z,center);target128=area(target.astype(np.float32),matrix);reference128=area(reference.astype(np.float32),matrix)
                    placement.append(dict(subject=subject,z=z,pattern=pattern,center_y=int(center[0]),center_x=int(center[1]),native_area_mm2=int(target.sum())))
                    for name,strength in CASES:
                        activity_native=4*native['gm'][z]+native['wm'][z]+strength*native['wm'][z]*target
                        activity=area(activity_native,matrix)
                        nativeq=float(activity_native[target].mean()/activity_native[reference].mean())
                        qtrue=float((activity*target128).sum()/target128.sum()/((activity*reference128).sum()/reference128.sum()))
                        count=round(.2*calibration[subject]['full_count_per_activity_integral']*float(activity_native.sum(dtype=np.float64)))
                        rel=Path(subject)/f'z{z:03d}'/f'pattern{pattern:02d}'/name;dest=args.out/rel;dest.parent.mkdir(parents=True,exist_ok=True)
                        phantom=dict(fields,activity=activity,target_roi=target128,reference_roi=reference128,lesion_roi=target128 if strength else np.zeros_like(target128))
                        np.savez_compressed(dest.parent/(dest.name+'_phantom.npz'),**phantom)
                        record=dict(subject_id=subject,z=z,pattern_id=pattern,group='normal_matched' if not strength else 'synthetic_lesion',case=name,synthetic_disease=bool(strength),
                                    folder=str(dest),phantom_file=str(dest.parent/(dest.name+'_phantom.npz')),ground_truth_roi_ratio=qtrue,native_ground_truth_roi_ratio=nativeq,
                                    target_roi_voxels=float(target128.sum()),reference_roi_voxels=float(reference128.sum()),preserved_original=False)
                        records.append(record);payload.append((dest,activity,count,nativeq,qtrue,center.tolist(),name,pattern))
                activity=torch.tensor(np.stack([p[1] for p in payload]),device='cuda')[:,None]
                mu=torch.tensor(fields['attenuation_mu_cm_inv'],device='cuda')[None,None]
                with torch.no_grad():
                    transmission=op.transmission(mu);shape=op.forward(activity,transmission,1.)
                    counts=torch.tensor([p[2] for p in payload],device='cuda')[:,None,None,None]
                    exposure=counts/shape.sum((1,2,3),keepdim=True);expected=(shape*exposure)[:,0].cpu().numpy();transmission_np=transmission[0,0].cpu().numpy();exposure_np=exposure.flatten().cpu().numpy()
                for j,(dest,_,count,nativeq,qtrue,center,name,pattern) in enumerate(payload):
                    dest.mkdir(exist_ok=True)
                    metadata=dict(source_anatomy=subject,activity_definition='4*GM+WM+contrast*WM*targetROI',native_ground_truth_roi_ratio=nativeq,ground_truth_roi_ratio=qtrue,
                                  psf_fwhm_mm=4.,requested_diameter_mm=12.,native_area_mm2=113,native_center_yx=[center[0],center[1]-18],count_fraction=.2,target_counts=count,
                                  full_volume_reference_counts=500_000_000,image_grid=split['image_grid'],projector_backend='torchradon_sparse_matched',acquisition_scale=float(exposure_np[j]))
                    write(dest/'metadata.json',metadata)
                    pending.append(pool.submit(save_measurement,dest,expected[j],transmission_np,float(exposure_np[j]),count,seed_for(2027,subject,z,pattern,name),qtrue,nativeq,repeats));new+=1
                    if len(pending)>=16:pending.pop(0).result()
                if len(records)%80==0:print(f'Prepared{len(records)}/960; new{new}, copied{copied}; {time.monotonic()-begun:.1f}s',flush=True)
            del native
        for future in pending:future.result()
    finally:pool.shutdown(wait=True)
    if args.check_only:
        write(args.out/'build_status.json',dict(status='checks_complete',checks=len(checks)));return
    assert len(records)==960 and copied==48 and new==912
    records.sort(key=lambda r:(r['subject_id'],r['z'],r['pattern_id'],[n for n,_ in CASES].index(r['case'])))
    m=dict(root=str(args.out),image_grid=split['image_grid'],count_levels=['count20'],samples=records,
           synthetic_lesion_design=copy.deepcopy(original['synthetic_lesion_design']),activity_and_projector_assumptions=original['activity_and_projector_assumptions'],source=str(SOURCE),purpose=f'Independent expanded {heldout} only; original source untouched')
    m['synthetic_lesion_design'].update(shape_source='12mm native circle entirely in crisp WM, confident WM center; reference separately requires WM>=0.8 and GM<=0.05',expansion_preserves_original_cases=True)
    s=dict(root=str(args.out),seed=2027,image_grid=split['image_grid'],count_levels=['count20'],subject_ids_by_split={heldout:subjects},
           reserved_train_subjects=split['subject_ids_by_split']['train'],**{f'reserved_{other}_subjects':split['subject_ids_by_split'][other]},
           split_summary={heldout:dict(subject_ids=subjects,unique_subjects=2,unique_subject_slices=120,activity_cases=960,normal_activity_cases=240,synthetic_lesion_cases=720,activity_case_paths=[r['folder'] for r in records])},
           noise_sampling={f'{heldout}_repeats':str(repeats)},description=f'{heldout.capitalize()}-only dataset; other splits not referenced by case paths')
    write(args.out/'dataset_manifest.json',m);write(args.out/'model_split_manifest.json',s)
    pd.DataFrame(selection).to_csv(args.out/'selected_slices.csv',index=False);pd.DataFrame(placement).to_csv(args.out/'new_lesion_placements.csv',index=False)
    assert all(not p.is_symlink() for p in args.out.rglob('*'))
    assert all(sha(path)==digest for path,digest in source_hash.items())
    write(args.out/'build_status.json',dict(status='complete',split=heldout,**{f'{heldout}_cases':960},subjects=subjects,slices_per_subject=60,patterns=2,conditions=4,
          copied_original_cases=copied,new_cases=new,noise_repeats=100,symlinks=False,source_unchanged=True,test_used=heldout=='test',
          physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),selection='60 evenly spaced feasible native axial positions23..138, preserving all original3slices per subject',seconds=time.monotonic()-begun))
    print(f'Expanded {heldout} complete.',flush=True)


if __name__=='__main__':main()
