"""Endpoint-dependent, case-aligned quadratic FM metrics (training only).

These supervised metrics are NOT claimed to preserve the population FM target.
A positive full-image floor is retained; all projection bases are detached.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


# GT에서 상대 T/R/q의 Jacobian을 만든다. target=z1이므로 scale을 곱해 활동도로 읽는다.
def static_basis(target,target_roi,reference_roi,scale=6.):
    mt=target_roi.flatten(1);mr=reference_roi.flatten(1)
    if (mt.sum(1)<=0).any() or (mr.sum(1)<=0).any():raise ValueError('Nonempty ROIs required')
    mt=mt/mt.sum(1,keepdim=True);mr=mr/mr.sum(1,keepdim=True)
    x=target.detach().flatten(1)*scale
    t=(x*mt).sum(1);r=(x*mr).sum(1)
    if (t<=1e-8).any() or (r<=1e-8).any():raise ValueError('Positive GT ROI activities required')
    # bT=grad_z T/T_GT, bR=grad_z R/R_GT. GT에서 상대 비율 방향은 bT-bR이다.
    basis=torch.stack((scale*mt/t[:,None],scale*mr/r[:,None]),1)
    coefficients=torch.tensor([1.,-1.],device=x.device,dtype=x.dtype).expand(len(x),-1)
    # 방향은 고정 supervision이다. 방향 생성 과정을 student parameter로 역전파하지 않는다.
    return basis.detach(),coefficients


def metric_terms(error,basis,coefficients,return_action=False):
    """Three relative-functional directions: T, R, Q; normalize trace to one.

    basis=[grad(muT)/Tgt, grad(muR)/Rgt], Q direction=a*basisT+b*basisR.
    For isotropic velocity errors, the expected scale matches mean pixel MSE.
    """
    flat=error.flatten(1);basis=basis.detach().to(flat.dtype);coefficients=coefficients.detach().to(flat.dtype)
    if basis.shape!=(len(flat),2,flat.shape[1]):raise ValueError('Metric basis dimension mismatch')
    a,b=coefficients.unbind(1)
    q=a[:,None]*basis[:,0]+b[:,None]*basis[:,1]
    directions=torch.cat((basis,q[:,None]),1)
    # 세 방향(T,R,q)의 제곱 norm 합으로 정규화한다. 세 방향의 span은 최대2차원이다.
    trace=directions.square().sum((1,2)).clamp_min(1e-20)
    projected=(directions*flat[:,None]).sum(2)
    # 방향별 내적을 각각 제곱한 뒤 합친다. 방향들을 먼저 평균하면 오차가 상쇄될 수 있다.
    value=projected.square().sum(1)/trace
    if not return_action:return value
    # M*error: gradient pressure 진단에 사용한다. 실제 loss gradient는 value에서 자동 계산된다.
    action=(projected[:,:,None]*directions).sum(1)/trace[:,None]
    return value,action


# Teacher-endpoint adjoint다. GT-adjoint의 raw 끝점 운반은 factorial bank builder에 따로 있다.
def relative_adjoint_basis(field,state,time,target_roi,reference_roi,gt_means,scale=6.,steps=8):
    """Frozen-model Euler adjoints for relative T/R/Q functionals.

    State and ROI depend on a training case: this is supervised, not a
    state-only target-preserving metric. Caller freezes field parameters.
    """
    start=round(time*steps)
    if abs(start/steps-time)>1e-7:raise ValueError('Time must be on the teacher Euler grid')
    # 중간 상태를 새 미분 leaf로 만든다. frozen teacher rollout의 상태 Jacobian만 계산한다.
    leaf=state.detach().requires_grad_(True);end=leaf
    for k in range(start,steps):end=end+field(k/steps,end)/steps
    mt=target_roi/target_roi.flatten(1).sum(1)[:,None,None,None]
    mr=reference_roi/reference_roi.flatten(1).sum(1)[:,None,None,None]
    # 이 teacher-endpoint 분기는 끝점을 clamp한 활동도로 읽으므로 clamp Jacobian도 VJP에 포함된다.
    x=(end*scale).clamp_min(0);pt=(x*mt).sum((1,2,3));pr=(x*mr).sum((1,2,3))
    if (pr<=1e-6).any():raise FloatingPointError('Degenerate teacher reference activity')
    gt,gr=gt_means.unbind(1)
    # grad(sum ROI means, leaf)는 각 사례의 J_rollout^T * endpoint-gradient를 구한다.
    p_t=torch.autograd.grad(pt.sum(),leaf,retain_graph=True)[0].flatten(1)/gt[:,None]
    p_r=torch.autograd.grad(pr.sum(),leaf)[0].flatten(1)/gr[:,None]
    coef=torch.stack((gr/pr,-(pt/gt)*(gr/pr).square()),1).detach()
    basis=torch.stack((p_t,p_r),1).detach()
    q=coef[:,0,None]*basis[:,0]+coef[:,1,None]*basis[:,1]
    trace=(basis.square().sum((1,2))+q.square().sum(1)).clamp_min(1e-20)
    # 미리 계산한 bank로 저장할 방향/계수는 detach한다. Student 학습에서 teacher를 다시 미분하지 않는다.
    return basis/trace.sqrt()[:,None,None],coef,trace.detach()


class CaseDirectionalMetric:
    """Frozen case/time bank for static or endpoint x adjoint comparisons."""
    def __init__(self,directory,mode,data_root,case_keys,scale=6.):
        self.directory=Path(directory);path=self.directory/'manifest.json'
        self.sha256=hashlib.sha256(path.read_bytes()).hexdigest();self.config=json.loads(path.read_text());c=self.config
        if c['status']!='complete' or c['kind']!='case_aligned_linear_pet_adjoint_metric':raise ValueError('Incomplete/unknown bank')
        files={'adjoint':('basis.npy','ratio_coefficients.npy','basis_shape'),
               'gt-adjoint':('gt_adjoint_basis.npy','gt_adjoint_coefficients.npy','gt_adjoint_shape'),
               'teacher-static':('teacher_static_basis.npy','teacher_static_coefficients.npy','teacher_static_shape')}
        if mode not in ['static',*files]:raise ValueError('Unsupported directional metric')
        if Path(c['data_root']).resolve()!=Path(data_root).resolve() or c['activity_scale']!=scale:raise ValueError('Bank data/scale mismatch')
        if c['case_keys']!=case_keys:raise ValueError('Bank case ordering mismatch')
        # times는 방향 bank의 시간bin이다. 별도의 시간 스칼라 가중 alpha(t)를 뜻하지 않는다.
        self.mode=mode;self.scale=scale;self.rho=float(c['rho']);self.bins=len(c['times'])
        if not 0<self.rho<1 or self.bins<1:raise ValueError('Invalid metric calibration')
        if mode!='static':
            basis,coef,shape=files[mode]
            self.bases=np.load(self.directory/basis,mmap_mode='r');self.coefficients=np.load(self.directory/coef,mmap_mode='r')
            if list(self.bases.shape)!=c[shape]:raise ValueError('Bank shape mismatch')

    def __call__(self,error,time,batch,target):
        if self.mode=='static':basis,coef=static_basis(target,batch['target_roi'].to(error.device),batch['reference_roi'].to(error.device),self.scale)
        else:
            # floor(t*bins)로 같은 사례/구간의 방향을 조회한다. bank는 해당 구간 중심에서 계산돼 있다.
            case=batch['case_index'].cpu().numpy();ti=(time.detach()*self.bins).long().clamp(0,self.bins-1).cpu().numpy()
            basis=torch.from_numpy(np.array(self.bases[case,ti],copy=True)).to(error.device,dtype=error.dtype).flatten(2)
            coef=torch.from_numpy(np.array(self.coefficients[case,ti],copy=True)).to(error.device,dtype=error.dtype)
        directional=metric_terms(error,basis,coef)
        full=error.square().flatten(1).mean(1)
        return ((1-self.rho)*full+self.rho*directional).mean()
