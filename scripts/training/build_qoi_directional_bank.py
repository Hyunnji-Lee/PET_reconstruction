"""Cache case-aligned train-only PET adjoints; no validation/test directions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.activity_coordinates import physical_source
from models.osem_condition import osem_condition
from models.qoi_directional import relative_adjoint_basis,static_basis,metric_terms
from scripts.training.train_conditional_fm import BrainWebCFMDataset,prepare_condition
from scripts.evaluation.evaluate_cfm_posterior import load_checkpoint


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs/experiments/qoi_directional/metric')
    p.add_argument('--teacher',type=Path,default=ROOT/'runs/experiments/activity_state_feedback/baseline/last.pt')
    p.add_argument('--data-root',type=Path,default=ROOT/'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm')
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--max-cases',type=int,default=None);args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('GPU0 only')
    torch.cuda.set_device(0);device=torch.device('cuda:0');torch.manual_seed(9227);torch.cuda.manual_seed(9227)
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError(args.out)
    args.out.mkdir(parents=True,exist_ok=True)
    teacher,scale,checkpoint=load_checkpoint(args.teacher,device)
    assert teacher.image_transform=='linear' and teacher.source_space=='activity' and teacher.activity_state=='none'
    # Teacher 파라미터는 고정한다. 방향 계산에서는 중간 영상 상태에 대한 미분만 필요하다.
    for parameter in teacher.parameters():parameter.requires_grad_(False)
    dataset=BrainWebCFMDataset(args.data_root/'model_split_manifest.json','train',scale,'linear')
    count=min(len(dataset),args.max_cases) if args.max_cases else len(dataset)
    # 네 시간 구간 중심에서 Euler8 suffix의 민감도를 저장한다. Student는 구간별 고정 bank를 조회한다.
    times=[.125,.375,.625,.875];shape=(count,4,2,128,128)
    bank=np.lib.format.open_memmap(args.out/'basis.npy',mode='w+',dtype=np.float16,shape=shape)
    coefs=np.lib.format.open_memmap(args.out/'ratio_coefficients.npy',mode='w+',dtype=np.float32,shape=(count,4,2))
    keys=[i['case_path']+'|'+i['count_level'] for i in dataset.items[:count]]
    cfg=dict(status='building',kind='case_aligned_linear_pet_adjoint_metric',data_root=str(args.data_root.resolve()),activity_scale=scale,case_keys=keys,basis_shape=list(shape),times=times,teacher_checkpoint=str(args.teacher.resolve()),teacher_sha256=sha(args.teacher),teacher_epoch=checkpoint['epoch'],teacher_euler_steps=8,split='train',seed=9227,posterior_preservation_claimed=False)
    (args.out/'manifest.json').write_text(json.dumps(cfg,indent=2)+'\n')
    stats=[];start=time.monotonic();max_quant_error=0.
    for batch_number,batch in enumerate(DataLoader(Subset(dataset,list(range(count))),batch_size=args.batch_size,shuffle=False)):
        target=batch['target'].to(device);mt=batch['target_roi'].to(device);mr=batch['reference_roi'].to(device)
        sino,dose,_,observed=prepare_condition(batch,device,True,return_observed=True)
        with torch.no_grad():
            spatial,activity=osem_condition(teacher,observed,batch['attenuation_factors'].to(device),batch['acquisition_scale'].to(device),scale,return_activity=True)
            source=physical_source(activity,torch.randn_like(activity),1.,'linear',scale)
        gt_means=torch.stack(((target*scale*mt).sum((1,2,3))/mt.sum((1,2,3)),(target*scale*mr).sum((1,2,3))/mr.sum((1,2,3))),1)
        label=target-source;indices=batch['case_index'].numpy()
        sb,sc=static_basis(target,mt,mr,scale)
        def field(t,state):return teacher(state,torch.full((len(state),),t,device=device),sino,None,None,dose,spatial_condition=spatial)
        for bin_index,t in enumerate(times):
            state=(1-t)*source+t*target
            # Teacher 예측 끝점의 상대 T/R/q gradient를 현재 보간 상태까지 VJP로 운반한다.
            basis,coef,trace=relative_adjoint_basis(field,state,t,mt,mr,gt_means,scale,8)
            quant=basis.half().float();relative=(quant-basis).flatten(1).norm(dim=1)/basis.flatten(1).norm(dim=1).clamp_min(1e-20);max_quant_error=max(max_quant_error,float(relative.max()))
            bank[indices,bin_index]=basis.reshape(-1,2,128,128).half().cpu().numpy();coefs[indices,bin_index]=coef.cpu().numpy()
            with torch.no_grad():
                residual=field(t,state)-label
                term,action=metric_terms(residual,basis,coef,True);sterm,saction=metric_terms(residual,sb,sc,True)
                error_norm=residual.flatten(1).norm(dim=1).clamp_min(1e-20);dimension=residual[0].numel()
                adj_ratio=dimension*action.norm(dim=1)/error_norm;static_ratio=dimension*saction.norm(dim=1)/error_norm
                for j,index in enumerate(indices):stats.append(dict(case_index=int(index),bin=bin_index,time=t,raw_relative_functional_error=float(term[j]*trace[j]),adjoint_metric_error=float(term[j]),static_metric_error=float(sterm[j]),image_mse=float(residual[j].square().mean()),adjoint_output_gradient_ratio=float(adj_ratio[j]),static_output_gradient_ratio=float(static_ratio[j])))
        elapsed=time.monotonic()-start;done=int(indices[-1])+1
        print(f'bank cases {done}/{count}; elapsed={elapsed:.1f}s; seconds/case={elapsed/done:.4f}; quantization_relL2_max={max_quant_error:.6f}',flush=True)
    bank.flush();coefs.flush()
    import pandas as pd
    frame=pd.DataFrame(stats);frame.to_csv(args.out/'teacher_calibration.csv',index=False)
    # Common blend: equalized at the teacher's output-gradient level, not tuned
    # on validation. Same rho for static/transported controls, frozen thereafter.
    median_adj=float(frame.adjoint_output_gradient_ratio.median());median_static=float(frame.static_output_gradient_ratio.median());target_ratio=.5
    # Rho는 train teacher의 출력 gradient 압력으로 정한다. validation/test 지표로 보정하지 않는다.
    rho=target_ratio/(max(median_adj,median_static)+target_ratio)
    cfg.update(status='complete',rho=rho,calibration=dict(output_gradient_ratio_target=target_ratio,median_adjoint_unscaled=median_adj,median_static_unscaled=median_static,median_adjoint_after_mix=rho/(1-rho)*median_adj,median_static_after_mix=rho/(1-rho)*median_static),basis_sha256=sha(args.out/'basis.npy'),coefficients_sha256=sha(args.out/'ratio_coefficients.npy'),max_float16_relative_l2_error=max_quant_error,build_seconds=time.monotonic()-start,source_noise_std=1.,source_space='activity',image_transform='linear',queries=['relative target mean','relative reference mean','relative target/reference ratio'],limitations=['One independently seeded online-Poisson observation and source per train case; bank is frozen across student noise/time variation','Four nearest time bins approximate an8-step teacher, not the16-step evaluation adjoint','GT ROI and activity normalization make this endpoint-dependent supervised regression; a correct posterior is not guaranteed','No patient directions are averaged across anatomy','Output-gradient calibration is not parameter-gradient/Adam update matching','Teacher construction cost is additional and reported separately from student training'])
    assert max_quant_error<.002 and 0<rho<1
    (args.out/'manifest.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(json.dumps({k:v for k,v in cfg.items() if k!='case_keys'},indent=2),flush=True)


if __name__=='__main__':main()
