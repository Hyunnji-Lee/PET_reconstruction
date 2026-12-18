"""Shared paired-seed training/launcher for the main quantitative-boundary study.

Time-only profiling and training are archived under archive/time_weighting_20261130.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.conditional_fm import ConditionalFMUNet
from models.osem_condition import attach_osem_operator
from scripts.training.train_conditional_fm import BrainWebCFMDataset,flow_matching_loss,save_checkpoint
DATA=ROOT/'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm'


def write(path,value):path.write_text(json.dumps(value,indent=2,default=str)+'\n')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reset(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed(seed)


# A/B/C/D가 같은 초기화·관측/source/time·데이터 순서를 쓰도록 seed와 generator를 맞춘다.
def train(root,mode,seed):
    cfg=json.loads((root/'protocol.json').read_text());run=root/f'{mode}_seed{seed}'
    if cfg.get('metric_family')!='qoi_boundary':raise ValueError('Main qoi_boundary protocol required')
    if run.exists() and any(run.iterdir()):raise FileExistsError(run)
    run.mkdir(parents=True);reset(seed)
    args=argparse.Namespace(base_channels=32,batch_size=32,weight_decay=1e-4,
        activity_scale=6.,source_noise_std=1.,osem_iterations=10,osem_subsets=6)
    args.run_dir=str(run);args.data_root=str(DATA);args.seed=seed;args.epochs=cfg['epochs'];args.learning_rate=cfg['learning_rate']
    args.qoi_metric_dir=None;args.qoi_metric_sha256=None
    args.qoi_boundary_mode=mode;args.qoi_boundary_protocol=str(root/'protocol.json')
    # Fresh initialization, no trained teacher weights copied into students.
    # 가중치를 teacher에서 복사하지 않는다. 동일 구조의 학생을 seed로 새로 초기화한다.
    model=ConditionalFMUNet().cuda();model.objective='cfm'
    attach_osem_operator(model,DATA/'projection_matrix.pt',torch.device('cuda:0'))
    init_hash=hashlib.sha256(b''.join(x.detach().cpu().numpy().tobytes() for x in model.parameters())).hexdigest()
    dataset=BrainWebCFMDataset(DATA/'model_split_manifest.json','train',6.,'linear')
    validation_root=Path(cfg.get('validation_data_root',DATA))
    val=BrainWebCFMDataset(validation_root/'model_split_manifest.json','validation',6.,'linear')
    lg=torch.Generator().manual_seed(seed)
    loader=DataLoader(dataset,batch_size=32,shuffle=True,num_workers=0,pin_memory=True,generator=lg)
    vl=DataLoader(val,batch_size=32,shuffle=False,num_workers=0,pin_memory=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=1e-4)
    from models.qoi_boundary_metric import BoundaryMetric,load_bank
    bank=load_bank(Path(cfg['bank_path']),torch.device('cuda:0'))
    assert bank['case_keys']==[item['case_path']+'|'+item['count_level'] for item in dataset.items]
    # ROI는 metric에서만 사용한다. private query generator는 표준 source/time RNG와 분리한다.
    metric=BoundaryMetric(mode,bank,cfg['rho'],cfg['boundary_weight'],torch.Generator(device='cuda').manual_seed(seed+5000),cfg['queries_per_case_update'])
    write(run/'config.json',dict(vars(args),parameters=sum(p.numel() for p in model.parameters()),initial_hash=init_hash,from_scratch=True))
    rows=[];pressures=[];best=float('inf');start=time.monotonic()
    for epoch in range(1,cfg['epochs']+1):
        model.train();total=0.;count=0
        for step,batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            loss=flow_matching_loss(model,batch,torch.device('cuda:0'),True,activity_scale=6.,qoi_metric=metric)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            n=len(batch['target']);total+=float(loss.detach())*n;count+=n
            if step%60==0 and metric.last:
                for k,(t,r) in enumerate(zip(metric.last['time'].cpu().tolist(),metric.last['pressure'].cpu().tolist())):
                    row=dict(epoch=epoch,time=t,pressure=r)
                    row['qoi_pressure']=float(metric.last['qoi_pressure'][k])
                    pressures.append(row)
            metric.losses=None
        # 네 방법 모두 같은 비가중 validation loss로 best를 선택한다.
        model.eval();vtotal=0.;vcount=0;vg=torch.Generator(device='cuda').manual_seed(seed+100000)
        with torch.no_grad():
            for batch in vl:
                value=flow_matching_loss(model,batch,torch.device('cuda:0'),False,generator=vg,activity_scale=6.)
                vtotal+=float(value)*len(batch['target']);vcount+=len(batch['target'])
        v=vtotal/vcount
        if v<best:best=v;save_checkpoint(run/'best.pt',model,optimizer,epoch,v,args,lg,best)
        save_checkpoint(run/'last.pt',model,optimizer,epoch,v,args,lg,best)
        rows.append(dict(epoch=epoch,train_loss=total/count,validation_loss=v,seconds=time.monotonic()-start))
        pd.DataFrame(rows).to_csv(run/'losses.csv',index=False)
        print(f'{mode} seed{seed} '+json.dumps(rows[-1]),flush=True)
    pd.DataFrame(pressures).to_csv(run/'gradient_pressure.csv',index=False)
    torch.save(metric.generator.get_state(),run/'query_rng.pt')
    write(run/'complete.json',dict(status='complete',epochs=cfg['epochs'],initial_hash=init_hash,physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),peak_memory_mib=torch.cuda.max_memory_allocated()/1024**2))


def launch(root,jobs,gpus):
    if not gpus or not set(gpus)<=set([0,3]) or jobs<1:raise ValueError('Only GPU0/3 are authorized')
    tasks=[(seed,m) for seed in [2027,2028] for m in ['A','B','C','D']
           if not (root/f'{m}_seed{seed}'/'complete.json').exists()]
    running=[];logs=root/'logs';logs.mkdir(exist_ok=True)
    write(root/'launcher.json',dict(pid=os.getpid(),gpus=gpus,jobs=jobs))
    while tasks or running:
        occupied={item[4] for item in running}
        free=[gpu for gpu in gpus if gpu not in occupied]
        while tasks and len(running)<jobs and free:
            gpu=free.pop(0)
            seed,m=tasks.pop(0);log=(logs/f'{m}_seed{seed}.log').open('w')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
            child=subprocess.Popen([sys.executable,__file__,'--root',str(root),'--mode',m,'--seed',str(seed)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            running.append((child,log,m,seed,gpu));print(f'Started {m} seed{seed} pid{child.pid} on physical GPU{gpu}',flush=True)
        for child,log,m,seed,gpu in running[:]:
            code=child.poll()
            if code is not None:
                if log:log.close()
                running.remove((child,log,m,seed,gpu))
                if code:
                    # Stop only this launcher's children, never unrelated jobs.
                    for item in running:item[0].terminate()
                    raise RuntimeError(f'{m} seed{seed} failed; see logs')
                print(f'Finished {m} seed{seed}',flush=True)
        if running:time.sleep(5)
    # All matched streams should consume exactly the same random draws.
    # 학습 후 초기화 hash와 최종 RNG 상태를 비교해 짝지어진 실행이 유지됐는지 확인한다.
    for seed in [2027,2028]:
        cps=[torch.load(root/f'{m}_seed{seed}/last.pt',map_location='cpu',weights_only=False) for m in ['A','B','C','D']]
        hashes=[json.loads((root/f'{m}_seed{seed}/complete.json').read_text())['initial_hash'] for m in ['A','B','C','D']]
        assert len(set(hashes))==1
        for cp in cps[1:]:
            for key in ['torch','cuda','loader']:assert torch.equal(cp['rng_state'][key],cps[0]['rng_state'][key]),key
        if json.loads((root/'protocol.json').read_text()).get('metric_family')=='qoi_boundary':
            query_states=[torch.load(root/f'{m}_seed{seed}/query_rng.pt',map_location='cpu',weights_only=False) for m in ['A','B','C','D']]
            assert all(torch.equal(query_states[0],state) for state in query_states[1:])
    write(root/'training_report.json',dict(status='complete',paired_initialization_and_rng=True,epochs=json.loads((root/'protocol.json').read_text())['epochs'],seeds=[2027,2028],physical_gpus=gpus))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'runs/experiments/qoi_boundary_contrast')
    p.add_argument('--launch',action='store_true');p.add_argument('--mode',choices=['A','B','C','D'])
    p.add_argument('--seed',type=int,default=2027);p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--gpus',nargs='+',type=int,default=[0,3])
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ['0','3']:raise RuntimeError('Physical GPU0/3 only')
    if a.launch:launch(a.root,a.jobs,a.gpus);return
    torch.set_num_threads(2);torch.cuda.set_device(0)
    if a.mode:train(a.root,a.mode,a.seed)
    else:p.error('Choose --launch or --mode')

if __name__=='__main__':main()
