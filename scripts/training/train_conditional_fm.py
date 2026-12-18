"""Linear OSEM-conditioned CFM; optional static/adjoint training metric."""
import argparse
import os
import csv
import hashlib
import json
from pathlib import Path
import random
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT_ROOT))
from models.conditional_fm import ConditionalFMUNet
from models.osem_condition import attach_osem_operator,osem_condition
from models.activity_coordinates import physical_source
from scripts.data.brainweb_dataset import BrainWebCFMDataset,resolve_path


# 영상은 선형 x/6 좌표지만 sinogram 조건에는 아래 log1p 정규화를 사용한다.
def prepare_condition(batch,device,training,return_observed=False):
    expected=batch['expected_sinogram'].to(device,non_blocking=True)
    counts=batch['total_counts'].to(device,non_blocking=True)
    # 학습은 매 update 새 Poisson 관측, 검증은 파일에 저장된 고정 관측을 사용한다.
    observed=torch.poisson(expected) if training else batch['observed_sinogram'].to(device,non_blocking=True)
    sino=torch.log1p(observed)/torch.log1p(counts)[:,None,None,None]
    dose=torch.log10(counts/1_000_000.)
    return (sino,dose,counts,observed) if return_observed else (sino,dose,counts)


# target:[B,1,H,W]=z1. ROI는 metric에서만 쓰고 네트워크 호출에는 None을 전달한다.
def flow_matching_loss(model,batch,device,training,generator=None,activity_scale=6.,qoi_metric=None):
    target=batch['target'].to(device,non_blocking=True)
    sino,dose,_,observed=prepare_condition(batch,device,training,True)
    # 난수 순서(Poisson -> source noise -> time)를 유지해야 방법 간 관측/source가 짝지어진다.
    noise=torch.randn(target.shape,device=device,generator=generator)
    # 방금 사용한 observed로 OSEM을 계산한다. OSEM 조건과 source가 서로 다른 관측을 쓰지 않게 한다.
    condition,activity=osem_condition(model,observed,batch['attenuation_factors'].to(device),
        batch['acquisition_scale'].to(device),activity_scale,return_activity=True)
    source=physical_source(activity,noise,model.source_noise_std,'linear',activity_scale)
    time=torch.rand((len(target),),device=device,generator=generator)
    t=time[:,None,None,None]
    # 직선 bridge: z_t=(1-t)z0+t*z1, 정답 속도 u=z1-z0. t는 촬영 시간이 아닌 flow 시간이다.
    state=(1.-t)*source+t*target
    error=model(state,time,sino,None,None,dose,spatial_condition=condition)-(target-source)
    # error에는 gradient가 남아 있다. GT 방향을 detach해도 네트워크 속도 학습은 계속된다.
    if training and qoi_metric is not None:return qoi_metric(error,time,batch,target)
    return error.square().flatten(1).mean(1).mean()


# optimizer와 Python/NumPy/Torch/CUDA/loader RNG를 저장하여 재개 시 난수 흐름도 복원한다.
def save_checkpoint(path,model,optimizer,epoch,validation_loss,args,loader_generator=None,best_validation_loss=None):
    torch.save(dict(epoch=epoch,validation_loss=validation_loss,model_state_dict=model.state_dict(),
        optimizer_state_dict=optimizer.state_dict(),model_config=model.get_config(),activity_scale=args.activity_scale,
        training_args=vars(args),best_validation_loss=validation_loss if best_validation_loss is None else best_validation_loss,
        rng_state=dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                       cuda=torch.cuda.get_rng_state(0),loader=loader_generator.get_state() if loader_generator is not None else None)),path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=PROJECT_ROOT/'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm')
    p.add_argument('--split-manifest',type=Path);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--resume',type=Path);p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--learning-rate',type=float,default=2e-4)
    p.add_argument('--weight-decay',type=float,default=1e-4);p.add_argument('--base-channels',type=int,default=32)
    p.add_argument('--activity-scale',type=float,default=6.);p.add_argument('--source-noise-std',type=float,default=1.)
    p.add_argument('--osem-iterations',type=int,default=10);p.add_argument('--osem-subsets',type=int,default=6)
    p.add_argument('--qoi-metric-dir',type=Path);p.add_argument('--qoi-metric-mode',choices=['static','adjoint','teacher-static','gt-adjoint'],default='adjoint')
    p.add_argument('--num-workers',type=int,default=0);p.add_argument('--seed',type=int,default=2027)
    args=p.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.activity_scale<=0:p.error('Positive epochs/batch/scale required')
    if os.environ.get('CUDA_VISIBLE_DEVICES','0') not in ['0','3']:
        raise RuntimeError('Use one authorized physical GPU0 or3 per worker')
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required')
    torch.cuda.set_device(0);device=torch.device('cuda:0')
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed(args.seed)
    data=resolve_path(args.data_root);manifest=resolve_path(args.split_manifest) if args.split_manifest else data/'model_split_manifest.json'
    if json.loads(manifest.read_text()).get('image_grid',{}).get('projector_backend')!='torchradon_sparse_matched':
        p.error('Matched TorchRadon data required')
    run=resolve_path(args.run_dir)
    if run.exists() and any(run.iterdir()):raise FileExistsError(run)
    train=BrainWebCFMDataset(manifest,'train',args.activity_scale)
    validation=BrainWebCFMDataset(manifest,'validation',args.activity_scale)
    metric=None
    args.qoi_metric_sha256=None
    if args.qoi_metric_dir:
        from models.qoi_directional import CaseDirectionalMetric
        metric_path=resolve_path(args.qoi_metric_dir)
        args.qoi_metric_sha256=hashlib.sha256((metric_path/'manifest.json').read_bytes()).hexdigest()
        metric=CaseDirectionalMetric(metric_path,args.qoi_metric_mode,data,[x['case_path']+'|'+x['count_level'] for x in train.items],args.activity_scale)
    # 데이터 순서용 RNG를 분리한다. 관측/source/time용 RNG와 shuffle이 섞이지 않게 한다.
    loader_rng=torch.Generator().manual_seed(args.seed)
    loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers,pin_memory=True,generator=loader_rng)
    val_loader=DataLoader(validation,batch_size=args.batch_size,shuffle=False,num_workers=args.num_workers,pin_memory=True)
    model=ConditionalFMUNet(base_channels=args.base_channels,source_noise_std=args.source_noise_std,
        osem_iterations=args.osem_iterations,osem_subsets=args.osem_subsets).to(device)
    attach_osem_operator(model,data/'projection_matrix.pt',device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay)
    epoch0=0;best=float('inf');previous_best=None
    # 다른 loss 설정의 checkpoint를 조용히 이어 학습하지 않도록 설정·split·metric hash를 확인한다.
    if args.resume:
        checkpoint=torch.load(resolve_path(args.resume),map_location='cpu',weights_only=False)
        old=checkpoint['training_args']
        if old.get('qoi_boundary_mode') or old.get('qoi_time_mode'):p.error('Custom comparison checkpoints require their dedicated trainer')
        for key in ['base_channels','activity_scale','batch_size','seed','learning_rate','weight_decay','source_noise_std','osem_iterations','osem_subsets','qoi_metric_sha256']:
            if old.get(key)!=getattr(args,key):p.error(f'Resume mismatch: {key}')
        for key,value in dict(image_transform='linear',source_space='activity',representation='image',activity_state='none',objective='cfm',weighting='none',conditioning='global-osem',source_distribution='osem',regional_strength=0.,edge_strength=0.,time_profile=None,metric_bank=None).items():
            if old.get(key,value)!=value:p.error(f'Unsupported resume configuration: {key}')
        if args.qoi_metric_dir and old.get('qoi_metric_mode')!=args.qoi_metric_mode:p.error('Resume metric mode differs')
        old_manifest=resolve_path(old['split_manifest']) if old.get('split_manifest') else resolve_path(old['data_root'])/'model_split_manifest.json'
        if old_manifest!=manifest:p.error('Resume split manifest differs')
        epoch0=int(checkpoint['epoch'])
        if args.epochs<=epoch0:p.error('--epochs must exceed checkpoint epoch')
        model.load_state_dict(checkpoint['model_state_dict']);optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        best_path=resolve_path(args.resume).parent/'best.pt'
        previous_best=torch.load(best_path,map_location='cpu',weights_only=False) if best_path.exists() else checkpoint
        if previous_best['epoch']>epoch0:previous_best=checkpoint
        if previous_best['validation_loss']>checkpoint['validation_loss']:previous_best=checkpoint
        best=float(previous_best['validation_loss'])
        state=checkpoint['rng_state']
        # 모델/optimizer를 복원한 뒤 RNG도 복원한다. 단순 seed 재설정과는 다르다.
        random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
        torch.cuda.set_rng_state(state['cuda'],device=0)
        if state.get('loader') is not None:loader_rng.set_state(state['loader'])
    run.mkdir(parents=True,exist_ok=True)
    (run/'config.json').write_text(json.dumps(dict(vars(args),parameters=sum(x.numel() for x in model.parameters()),
        image_input_channels=['z_t','OSEM/scale'],roi_used_for_inference=False,validation_loss='unweighted FM MSE'),indent=2,default=str)+'\n')
    if previous_best is not None:torch.save(previous_best,run/'best.pt')
    with (run/'losses.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','train_loss','validation_loss']);writer.writeheader()
        for epoch in range(epoch0+1,args.epochs+1):
            model.train();total=0.;count=0
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                loss=flow_matching_loss(model,batch,device,True,activity_scale=args.activity_scale,qoi_metric=metric)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
                n=len(batch['target']);total+=float(loss.detach())*n;count+=n
            # 검증은 방향 손실 없는 FM MSE이며 source/time generator를 매 epoch 같은 seed로 고정한다.
            model.eval();vtotal=0.;vcount=0;vg=torch.Generator(device=device).manual_seed(args.seed+100000)
            with torch.no_grad():
                for batch in val_loader:
                    loss=flow_matching_loss(model,batch,device,False,generator=vg,activity_scale=args.activity_scale)
                    n=len(batch['target']);vtotal+=float(loss)*n;vcount+=n
            value=vtotal/vcount
            writer.writerow(dict(epoch=epoch,train_loss=total/count,validation_loss=value));f.flush()
            # 학습 손실이 아닌 공통 validation MSE로 best를 선택한다.
            if value<best:best=value;save_checkpoint(run/'best.pt',model,optimizer,epoch,value,args,loader_rng,best)
            save_checkpoint(run/'last.pt',model,optimizer,epoch,value,args,loader_rng,best)
            print(f'epoch {epoch}: train={total/count:.6f}, validation={value:.6f}, best={best:.6f}',flush=True)


if __name__=='__main__':main()
