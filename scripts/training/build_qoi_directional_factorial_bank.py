"""Build train-only endpoint x transport banks for a directional ablation.

This creates an isolated copy of the original directional bank and adds two
arms: teacher-endpoint static sensitivities and GT-endpoint sensitivities
transported through the frozen teacher flow. The source observations and
random source draws are regenerated with the original bank seed.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.activity_coordinates import physical_source
from models.osem_condition import osem_condition
from models.qoi_directional import metric_terms, static_basis
from scripts.training.train_conditional_fm import BrainWebCFMDataset,prepare_condition
from scripts.evaluation.evaluate_cfm_posterior import load_checkpoint


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'runs/experiments/qoi_directional_factorial/metric')
    p.add_argument('--source-bank',type=Path,default=ROOT/'runs/experiments/qoi_directional/metric')
    p.add_argument('--teacher',type=Path,default=ROOT/'runs/experiments/activity_state_feedback/baseline/last.pt')
    p.add_argument('--data-root',type=Path,default=ROOT/'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm')
    p.add_argument('--batch-size',type=int,default=16)
    args=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('GPU0 only')
    if args.out.exists() and any(args.out.iterdir()):raise FileExistsError(args.out)
    src=args.source_bank
    src_cfg=json.loads((src/'manifest.json').read_text())
    if src_cfg.get('status')!='complete':raise ValueError('Source bank is incomplete')
    args.out.mkdir(parents=True,exist_ok=True)
    for name in ['basis.npy','ratio_coefficients.npy']:
        shutil.copyfile(src/name,args.out/name)
    torch.cuda.set_device(0);device=torch.device('cuda:0')
    torch.manual_seed(9227);torch.cuda.manual_seed(9227)
    scale=float(src_cfg['activity_scale']);times=src_cfg['times'];n=len(src_cfg['case_keys']);bins=len(times)
    shape=(n,bins,2,128,128);teacher_shape=shape
    gt_adj=np.lib.format.open_memmap(args.out/'gt_adjoint_basis.npy',mode='w+',dtype=np.float16,shape=shape)
    gt_adj_coef=np.lib.format.open_memmap(args.out/'gt_adjoint_coefficients.npy',mode='w+',dtype=np.float32,shape=(n,bins,2))
    teacher_static=np.lib.format.open_memmap(args.out/'teacher_static_basis.npy',mode='w+',dtype=np.float16,shape=teacher_shape)
    teacher_static_coef=np.lib.format.open_memmap(args.out/'teacher_static_coefficients.npy',mode='w+',dtype=np.float32,shape=(n,bins,2))
    dataset=BrainWebCFMDataset(args.data_root/'model_split_manifest.json','train',scale,'linear')
    if len(dataset)!=n:raise ValueError('Train bank size differs from source manifest')
    teacher,loaded_scale,checkpoint=load_checkpoint(args.teacher,device)
    if loaded_scale!=scale or sha(args.teacher)!=src_cfg['teacher_sha256']:raise ValueError('Teacher differs from source bank')
    for param in teacher.parameters():param.requires_grad_(False)
    keys=[item['case_path']+'|'+item['count_level'] for item in dataset.items]
    if keys!=src_cfg['case_keys']:raise ValueError('Train case ordering differs')
    base_basis=np.load(args.source_bank/'basis.npy',mmap_mode='r')
    base_coef=np.load(args.source_bank/'ratio_coefficients.npy',mmap_mode='r')
    calibration=[];max_quant=0.;started=time.monotonic()
    for batch_no,batch in enumerate(DataLoader(Subset(dataset,list(range(n))),batch_size=args.batch_size,shuffle=False)):
        target=batch['target'].to(device);mt=batch['target_roi'].to(device);mr=batch['reference_roi'].to(device)
        sino,dose,_,observed=prepare_condition(batch,device,True,return_observed=True)
        with torch.no_grad():
            spatial,activity=osem_condition(teacher,observed,batch['attenuation_factors'].to(device),batch['acquisition_scale'].to(device),scale,return_activity=True)
            source=physical_source(activity,torch.randn_like(activity),1.,'linear',scale)
        count=len(target);case=batch['case_index'].numpy()
        mtf=mt.flatten(1);mtf=mtf/mtf.sum(1,keepdim=True)
        mrf=mr.flatten(1);mrf=mrf/mrf.sum(1,keepdim=True)
        gt_means=torch.stack(((target*scale*mt).sum((1,2,3))/mt.sum((1,2,3)),(target*scale*mr).sum((1,2,3))/mr.sum((1,2,3))),1)

        def field(t,state):
            return teacher(state,torch.full((len(state),),float(t),device=device),sino,None,None,dose,spatial_condition=spatial)

        mt4=mt/mt.sum((1,2,3),keepdim=True);mr4=mr/mr.sum((1,2,3),keepdim=True)
        gt,gr=gt_means.unbind(1)

        for bi,t in enumerate(times):
            state=(1-t)*source+t*target
            # GT endpoint functionals: their terminal gradients are evaluated
            # at the GT endpoint, then optionally pulled back through teacher.
            # GT-static의 끝점 방향. scale을 포함해 정규화 좌표 z에 대한 상대 활동도 gradient를 만든다.
            gbasis=torch.stack((scale*mtf/gt[:,None],scale*mrf/gr[:,None]),1)
            # 같은 시간/관측/source의 teacher rollout을 공유해 끝점과 운반의 영향을 분리한다.
            leaf=state.detach().requires_grad_(True);end_t=leaf
            for k in range(round(t*8),8):end_t=end_t+field(k/8,end_t)/8
            # The no-transport teacher arm uses the endpoint from this same
            # time-specific rollout, so transport is the only factor changed.
            with torch.no_grad():
                # Teacher-static은 clamp한 끝점에서 비율 계수만 읽고, 공간 방향은 운반하지 않는다.
                pred=(end_t.detach()*scale).clamp_min(0)
                pt=(pred*mt4).sum((1,2,3));pr=(pred*mr4).sum((1,2,3))
                if (pt<=1e-6).any() or (pr<=1e-6).any():raise FloatingPointError('Invalid teacher endpoint ROI activity')
                tbasis=torch.stack((scale*mtf/gt[:,None],scale*mrf/gr[:,None]),1)
                tcoef=torch.stack((gr/pr,-(pt/gt)*(gr/pr).square()),1)
                teacher_static[case,bi]=tbasis.reshape(-1,2,128,128).half().cpu().numpy()
                teacher_static_coef[case,bi]=tcoef.cpu().numpy()
            transported=[]
            for j in range(2):
                terminal=gbasis[:,j]
                # GT-adjoint는 raw end_t의 Jacobian을 사용한다. 위 teacher-static의 clamp와 구분한다.
                score=(end_t.flatten(1)*terminal).sum()
                transported.append(torch.autograd.grad(score.sum(),leaf,retain_graph=(j==0))[0].flatten(1))
            abasis=torch.stack(transported,1)
            # Keep the same GT ratio coefficients as the static-GT arm.
            q=abasis[:,0]-abasis[:,1]
            tr=(abasis.square().sum((1,2))+q.square().sum(1)).clamp_min(1e-20)
            # Trace 정규화 후 bank를float16으로 저장한다. 실제 student loss는 로드한 고정 방향을 사용한다.
            abasis=abasis/tr.sqrt()[:,None,None]
            quant=abasis.half().float();rel=(quant-abasis).flatten(1).norm(dim=1)/abasis.flatten(1).norm(dim=1).clamp_min(1e-20);max_quant=max(max_quant,float(rel.max()))
            gt_adj[case,bi]=abasis.reshape(-1,2,128,128).half().cpu().numpy()
            gt_adj_coef[case,bi]=torch.tensor([1.,-1.]).expand(count,-1).cpu().numpy()

            with torch.no_grad():
                residual=field(t,state)-(target-source)
                candidates=[('gt_static',*static_basis(target,mt,mr,scale)),
                            ('teacher_static',tbasis,tcoef),
                            ('gt_adjoint',abasis,torch.tensor([1.,-1.],device=device).expand(count,-1)),
                            ('teacher_adjoint',torch.from_numpy(np.array(base_basis[case,bi],copy=True)).to(device).flatten(2),torch.from_numpy(np.array(base_coef[case,bi],copy=True)).to(device))]
                en=residual.flatten(1).norm(dim=1).clamp_min(1e-20);dim=residual[0].numel()
                for name,basis,coef in candidates:
                    _,action=metric_terms(residual,basis,coef,True)
                    pressure=dim*action.norm(dim=1)/en
                    calibration.extend((name,float(x)) for x in pressure.cpu().tolist())
        if (batch_no+1)%20==0 or batch_no==0:
            print(f'bank cases {int(case[-1])+1}/{n}; elapsed={time.monotonic()-started:.1f}s; max fp16 relL2={max_quant:.6g}',flush=True)
    for arr in [gt_adj,gt_adj_coef,teacher_static,teacher_static_coef]:arr.flush()
    import pandas as pd
    cf=pd.DataFrame(calibration,columns=['arm','output_gradient_ratio'])
    med=cf.groupby('arm').output_gradient_ratio.median().to_dict()
    rho=.5/(max(med.values())+.5)
    cf.to_csv(args.out/'output_gradient_calibration.csv',index=False)
    cfg=dict(src_cfg)
    cfg.update(status='complete',kind='case_aligned_linear_pet_adjoint_metric',source_manifest_sha256=sha(src/'manifest.json'),
               basis_shape=list(np.load(args.out/'basis.npy',mmap_mode='r').shape),
               gt_adjoint_shape=list(shape),teacher_static_shape=list(teacher_shape),rho=float(rho),
               calibration=dict(target_max_median_output_gradient_ratio=.5,median_output_gradient_ratio={k:float(v) for k,v in med.items()},rho=float(rho)),
               factorial=dict(endpoint_factor=['GT','teacher'],transport_factor=['none','teacher_discrete_adjoint'],arms=['gt_static','gt_adjoint','teacher_static','teacher_adjoint']),
               gt_adjoint_basis_sha256=sha(args.out/'gt_adjoint_basis.npy'),gt_adjoint_coefficients_sha256=sha(args.out/'gt_adjoint_coefficients.npy'),
               teacher_static_basis_sha256=sha(args.out/'teacher_static_basis.npy'),teacher_static_coefficients_sha256=sha(args.out/'teacher_static_coefficients.npy'),
               max_float16_relative_l2_error=float(max_quant),bank_build_seconds=time.monotonic()-started,
               limitations=list(src_cfg.get('limitations',[]))+['Factorial endpoint contrast applies GT-scaled regional functionals to teacher-rollout endpoints for transported arms','All four arms use a shared train-only rho calibrated to the largest median output-gradient pressure','No time weighting is used in the factorial student comparison'])
    (args.out/'manifest.json').write_text(json.dumps(cfg,indent=2)+'\n')
    print(json.dumps({'status':'complete','rho':rho,'gradient_pressure_medians':med,'seconds':time.monotonic()-started,'max_quantization_rel_l2':max_quant},indent=2),flush=True)


if __name__=='__main__':main()
