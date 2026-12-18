"""Checkpoint loading and Euler sampling for linear OSEM-conditioned CFM."""
from pathlib import Path
import numpy as np
import torch
from models.conditional_fm import ConditionalFMUNet
from models.osem_condition import attach_osem_operator
from models.activity_coordinates import physical_source,decode_activity

ROOT=Path(__file__).resolve().parents[1]


# 저장된 구조와 가중치를 복원하고 eval 모드로 전환한다. optimizer는 추론에 필요 없다.
def load_checkpoint(path,device):
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    if checkpoint.get('training_args',{}).get('objective','cfm')!='cfm':raise ValueError('Only CFM checkpoints are supported')
    model=ConditionalFMUNet(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state_dict']);model.to(device).eval()
    # checkpoint가 사용한 데이터의 연산자를 재사용해야 측정/OSEM의 물리 모델이 일치한다.
    data=Path(checkpoint['training_args']['data_root'])
    if not data.is_absolute():data=ROOT/data
    attach_osem_operator(model,data/'projection_matrix.pt',device)
    return model,float(checkpoint.get('activity_scale',6.)),checkpoint


# 추론 전체에서 gradient를 저장하지 않는다. GT/ROI 없이 OSEM 조건만으로 표본을 생성한다.
@torch.inference_mode()
def integrate_flow(model,sinogram,target_roi,reference_roi,dose,samples_per_observation,
                   max_batch_size,ode_steps,activity_scale,generator,spatial_condition=None,
                   readout='pixel',source_activity=None):
    """ROI arguments are accepted for caller compatibility but never used."""
    if spatial_condition is None:raise ValueError('OSEM of the same observation is required')
    if readout not in ['pixel','checkpoint']:raise ValueError('Only nonnegative pixel readout is supported')
    if min(samples_per_observation,max_batch_size,ode_steps)<1:raise ValueError('Positive draw/batch/step counts required')
    # condition:[관측수 n,1,H,W]. 관측마다 요청한 표본을 여러 chunk로 나눠 생성한다.
    n,_,h,w=spatial_condition.shape
    per_chunk=max(1,max_batch_size//n);outputs=[];done=0;dt=1./ode_steps
    actual=source_activity if source_activity is not None else decode_activity(spatial_condition,'linear',activity_scale)
    while done<samples_per_observation:
        k=min(per_chunk,samples_per_observation-done);count=n*k
        # 같은 관측의 조건을 k번 복제한다. 표본 간 차이는 아래에서 뽑는 noise에서 시작한다.
        sino=sinogram.repeat_interleave(k,dim=0);expanded_dose=dose.repeat_interleave(k,dim=0)
        condition=spatial_condition.repeat_interleave(k,dim=0)
        noise=torch.randn((count,1,h,w),device=sinogram.device,dtype=torch.float32,generator=generator)
        state=physical_source(actual.repeat_interleave(k,dim=0),noise,model.source_noise_std,'linear',activity_scale)
        # Euler 적분: z <- z+dt*v_theta. 적분 도중에는 음수값을 자르지 않는다.
        for step in range(ode_steps):
            time=torch.full((count,),step*dt,device=sinogram.device)
            state=state+dt*model(state,time,sino,None,None,expanded_dose,spatial_condition=condition)
        # 끝점에서만 활동도로 역변환·비음수화한다. 표본을 평균하지 않고 모두 반환한다.
        image=decode_activity(state,'linear',activity_scale)
        outputs.append(image[:,0].reshape(n,k,h,w).cpu().numpy());done+=k
    # 반환 shape:[n, samples_per_observation, H, W]. 평균 영상 계산은 평가기에서 수행한다.
    return np.concatenate(outputs,axis=1)
