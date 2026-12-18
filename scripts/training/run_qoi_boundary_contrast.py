"""Prepare GT-aligned contrast bank/calibration, then use matched GPU workers."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import ndimage
import torch
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.qoi_boundary_metric import BoundaryMetric,load_bank
from scripts.training.train_qoi_comparison import train,launch,write,sha,reset,DATA
from scripts.training.train_conditional_fm import BrainWebCFMDataset,flow_matching_loss
from scripts.evaluation.evaluate_cfm_posterior import load_checkpoint

VAL=ROOT/'data/processed/brainweb_pet2d_validation60_torchradon128_count20'


# GT 조직 label(GM=2, WM=3)로 국소 대비 방향을 만든다. 추론 때는 이 bank를 사용하지 않는다.
def patch_bank(labels,target,rng,per_scale=16):
    contact=((labels==2)&ndimage.binary_dilation(labels==3))|((labels==3)&ndimage.binary_dilation(labels==2))
    # 병변과 주변4pixel을 모든 query 가중치에서 제외해 병변 활동도가 일반 조직 대비에 섞이지 않게 한다.
    allowed=~ndimage.binary_dilation(target>0,iterations=4);contact&=allowed
    gm=(labels==2)&allowed;wm=(labels==3)&allowed
    indices=[];weights=[];centers=[];sigmas=[]
    for sigma in [1.,2.]:
        radius=int(2*sigma);size=2*radius+1
        ng=ndimage.uniform_filter(gm.astype(float),size=size,mode='constant')*size**2
        nw=ndimage.uniform_filter(wm.astype(float),size=size,mode='constant')*size**2
        valid_mask=contact&(ng>=3-1e-8)&(nw>=3-1e-8)
        valid_mask[:radius]=False;valid_mask[-radius:]=False;valid_mask[:,:radius]=False;valid_mask[:,-radius:]=False
        valid=np.argwhere(valid_mask)
        if not len(valid):raise ValueError('No valid GM/WM contrast patches')
        selection=rng.choice(len(valid),per_scale,replace=len(valid)<per_scale)
        for k in selection:
            cy,cx=valid[k];yy,xx=np.mgrid[cy-radius:cy+radius+1,cx-radius:cx+radius+1]
            gaussian=np.exp(-((yy-cy)**2+(xx-cx)**2)/(2*sigma*sigma))
            g=gaussian*gm[yy,xx];w=gaussian*wm[yy,xx]
            # GM/WM 평균 차이 방향: 합은0, L2 norm은1. 상수 offset에는 반응하지 않는다.
            direction=g/g.sum()-w/w.sum();direction/=np.linalg.norm(direction)
            ind=np.zeros(81,dtype=np.int32);weight=np.zeros(81,dtype=np.float32)
            ind[:direction.size]=(yy*128+xx).ravel();weight[:direction.size]=direction.ravel()
            indices.append(ind);weights.append(weight);centers.append((cy,cx));sigmas.append(sigma)
    return np.stack(indices),np.stack(weights),np.array(centers),np.array(sigmas)


def prepare(root,resume=False):
    if root.exists() and any(root.iterdir()) and (not resume or (root/'protocol.json').exists()):raise FileExistsError(root)
    root.mkdir(parents=True,exist_ok=True)
    # 이 teacher는 train에서 경계 손실 계수를 보정하는 용도다. 학생의 초기 가중치로 쓰지 않는다.
    model,scale,checkpoint=load_checkpoint(ROOT/'runs/experiments/qoi_time_structure/A_seed2027/best.pt',torch.device('cuda:0'))
    dataset=BrainWebCFMDataset(DATA/'model_split_manifest.json','train',scale,'linear')
    all_indices=[];all_weights=[];case_to_group=[];groups={};bank_rows=[]
    if resume:
        cached=torch.load(root/'boundary_bank.pt',map_location='cpu',weights_only=False)
        assert cached['case_keys']==[i['case_path']+'|'+i['count_level'] for i in dataset.items]
        groups={i:i for i in range(len(cached['weights']))};del cached
    rng=np.random.default_rng(63217)
    for item in ([] if resume else dataset.items):
        folder=Path(item['case_path']);group=str(folder.parent)
        if group not in groups:
            normal=folder.parent/'normal_matched_phantom.npz'
            with np.load(normal) as f:labels=f['tissue_labels'];target=f['target_roi']
            inds,weights,centers,sigmas=patch_bank(labels,target,rng)
            group_index=len(groups);groups[group]=group_index;all_indices.append(inds);all_weights.append(weights)
            for j,(center,sigma) in enumerate(zip(centers,sigmas)):bank_rows.append(dict(group_index=group_index,group=group,query=j,sigma=sigma,y=int(center[0]),x=int(center[1])))
        case_to_group.append(groups[group])
    if not resume:
        weights=np.stack(all_weights);indices=np.stack(all_indices)
        assert np.allclose((weights*weights).sum(2),1,atol=1e-6) and np.max(abs(weights.sum(2)))<1e-6
        torch.save(dict(indices=torch.from_numpy(indices),weights=torch.from_numpy(weights),case_to_group=torch.tensor(case_to_group),
                        case_keys=[i['case_path']+'|'+i['count_level'] for i in dataset.items]),root/'boundary_bank.pt')
        pd.DataFrame(bank_rows).to_csv(root/'boundary_queries.csv',index=False)
    rho=0.0007315915465096912  # Frozen train-calibrated value used in the reported study.
    bank=load_bank(root/'boundary_bank.pt',torch.device('cuda:0'));reset(95317)
    callback=BoundaryMetric('D',bank,rho,1.,torch.Generator(device='cuda').manual_seed(95318))
    subject_z={}
    for index,item in enumerate(dataset.items):
        p=Path(item['case_path']);subject_z.setdefault(p.parts[-4],{}).setdefault(int(p.parts[-3][1:]),[]).append(index)
    chosen=[]
    for subject,zmap in sorted(subject_z.items()):
        zs=sorted(zmap)
        for k in [0,len(zs)//2,len(zs)-1]:chosen.extend(zmap[zs[k]])
    rows=[];alignment=[]
    parameters=list(model.parameters())
    for step,batch in enumerate(DataLoader(Subset(dataset,chosen),batch_size=32,shuffle=False,num_workers=0)):
        # A few train batches retain a graph to diagnose parameter gradients;
        # autograd.grad does not update parameters or populate .grad fields.
        with torch.set_grad_enabled(step<4):
            flow_matching_loss(model,batch,torch.device('cuda:0'),True,activity_scale=scale,qoi_metric=callback)
            for case,b,q in zip(batch['case_index'].tolist(),callback.last['raw_boundary_ratio'].tolist(),callback.last['raw_qoi_ratio'].tolist()):rows.append(dict(case_index=case,raw_boundary_ratio=b,raw_qoi_ratio=q))
            if step<4:
                gradients=[torch.autograd.grad(loss,parameters,retain_graph=True,allow_unused=True) for loss in callback.losses]
                def flat(g):return torch.cat([v.flatten() for v in g if v is not None])
                gf,gq,gb=map(flat,gradients)
                alignment.append(dict(batch=step,qoi_boundary_cosine=float(torch.nn.functional.cosine_similarity(gq[None],gb[None])),
                                      pixel_boundary_cosine=float(torch.nn.functional.cosine_similarity(gf[None],gb[None]))))
        callback.losses=None
    frame=pd.DataFrame(rows);frame.to_csv(root/'calibration.csv',index=False);pd.DataFrame(alignment).to_csv(root/'train_gradient_alignment.csv',index=False)
    # 기본 MSE 대비 출력 gradient 비율 중앙값을0.25로 맞춘다. Adam update 크기를 맞춘 것은 아니다.
    median=float(frame.raw_boundary_ratio.median());boundary_weight=.25/median
    cfg=dict(metric_family='qoi_boundary',status='prepared',data_root=str(DATA),validation_data_root=str(VAL),training_cases=7680,validation_cases=960,
             epochs=20,seeds=[2027,2028],batch_size=32,learning_rate=2e-4,weight_decay=1e-4,rho=rho,boundary_weight=boundary_weight,
             boundary_output_gradient_ratio_target=.25,calibration_boundary_median=median,calibration_train_cases=len(chosen),
             teacher=str(ROOT/'runs/experiments/qoi_time_structure/A_seed2027/best.pt'),teacher_epoch=checkpoint['epoch'],
             bank_path=str(root/'boundary_bank.pt'),bank_groups=len(groups),bank_patches_per_group=32,queries_per_case_update=8,
             query_scales_sigma_pixels=[1.,2.],query_patch_sizes=[5,9],exclude_target_dilation_pixels=4,
             weights=[1.,1.,1.,1.],task_budget_scale=1.,
             arms=dict(A='Pixel FM MSE',B='Pixel FM MSE + lambda boundary',C='Existing static QoI blend',D='Existing static QoI blend + same lambda boundary'),
             arm_labels=dict(A='baseline',B='boundary',C='qoi',D='joint'),
             physical_gpus=[0,3],concurrency=2,time_weighting=False,adjoint=False,gt_used_for_training_metric=True,roi_used_for_inference=False,
             selection='Minimum unweighted FM MSE on all960 expanded validation cases, fixed saved count observations',
             evaluation='validation960cases x5Poisson repeats x16draws Euler16; no test',
             gate=dict(qoi_mae_max_ratio=1.02,qoi_crps_max_ratio=1.02,boundary_mae_strictly_lower=True,lesion_voxel_mae_max_ratio=1.,
                       full_mae_max_ratio=1.02,expected_deviance_max_ratio=1.05,draw_brain_mae_max_ratio=1.02,normal_peak_offset_max_ratio=1.02),
             limits=['GT-dependent metric may alter the population conditional velocity target',
                     'Static local readout is not an exact downstream ODE endpoint constraint',
                     'Output-gradient calibration does not match parameter gradients or Adam updates',
                     'Same two repeatedly used validation subjects; no test generalization claim'])
    write(root/'protocol.json',cfg)
    assets=[Path(cfg['teacher']),DATA/'dataset_manifest.json',DATA/'model_split_manifest.json',DATA/'projection_matrix.pt',
            VAL/'dataset_manifest.json',VAL/'model_split_manifest.json',root/'boundary_bank.pt']
    write(root/'source_assets.json',{str(p):sha(p) for p in assets})
    print(json.dumps(cfg,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT/'runs/experiments/qoi_boundary_contrast')
    p.add_argument('--prepare',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--mode',choices=['A','B','C','D']);p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--resume-prepare',action='store_true',help='Reuse verified train bank after an interrupted calibration, before protocol exists')
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ['0','3']:raise RuntimeError('Physical GPU0/3 only')
    if a.launch:
        # Generic launcher calls the original module file for workers, whose
        # train() selects the metric family from protocol.json.
        launch(a.root,2,[0,3]);return
    torch.set_num_threads(2);torch.cuda.set_device(0)
    if a.prepare:prepare(a.root,a.resume_prepare)
    elif a.mode:train(a.root,a.mode,a.seed)
    else:p.error('Choose --prepare, --launch or --mode')


if __name__=='__main__':main()
