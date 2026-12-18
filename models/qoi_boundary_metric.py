"""Training-only GT-aligned local GM/WM contrast directions, no extra head."""
import torch
from models.qoi_directional import static_basis,metric_terms


# indices/weights:[B,K,81]. 5x5·9x9 patch를 같은 길이로 저장하며 빈 부분의 weight는0이다.
def boundary_terms(error,indices,weights):
    """Mean of squared signed projections; never square the mean projection.

    Each local direction has unit L2 norm. Indices/weights=[batch,query,81].
    Zero-weight padding allows two patch sizes in one compact bank.
    """
    flat=error.flatten(1);indices=indices.detach();weights=weights.detach().to(error.dtype)
    sampled=flat[:,None,:].expand(-1,indices.shape[1],-1).gather(2,indices)
    # 국소 GM-WM 대비 방향과 속도 오차의 내적. query별 제곱을 평균한다.
    projected=(sampled*weights).sum(2)
    value=projected.square().mean(1)
    # M_boundary*error를 영상 위치로 scatter한다. 학습 압력 진단용 반환값이다.
    action=torch.zeros_like(flat).scatter_add(1,indices.flatten(1),(weights*projected[:,:,None]/indices.shape[1]).flatten(1))
    return value,action


class BoundaryMetric:
    def __init__(self,mode,bank,rho,boundary_weight,generator,queries=8,scale=6.):
        if mode not in ['A','B','C','D']:raise ValueError(mode)
        self.mode=mode;self.bank=bank;self.rho=rho;self.boundary_weight=boundary_weight;self.generator=generator;self.queries=queries;self.scale=scale
        self.last=None;self.losses=None

    def __call__(self,error,time,batch,target):
        # 동일 slice/pattern의 정상·병변 조건은 같은 경계 방향 group을 공유한다.
        case=batch['case_index'].to(error.device)
        group=self.bank['case_to_group'][case]
        # A/C도 같은 query RNG를 소비한다. 다만 B/D에서만 경계 항이 최종 손실에 들어간다.
        # Consume private query RNG identically in all four arms.
        choice=torch.randint(self.bank['weights'].shape[1],(len(error),self.queries),device=error.device,generator=self.generator)
        indices=self.bank['indices'][group[:,None],choice]
        weights=self.bank['weights'][group[:,None],choice]
        boundary,b_action=boundary_terms(error,indices,weights)
        basis,coef=static_basis(target,batch['target_roi'].to(error.device),batch['reference_roi'].to(error.device),self.scale)
        qoi,q_action=metric_terms(error,basis,coef,True)
        full=error.square().flatten(1).mean(1)
        # 아래 norm/action 비율은 로그용 진단이다. detach는 실제 full/qoi/boundary 손실을 끊지 않는다.
        denominator=error.detach().flatten(1).norm(dim=1).clamp_min(1e-20)
        dimension=error[0].numel()
        b_ratio=dimension*b_action.detach().norm(dim=1)/denominator
        q_ratio=dimension*q_action.detach().norm(dim=1)/denominator
        q_active=self.mode in ['C','D'];b_active=self.mode in ['B','D']
        self.last=dict(time=time.detach(),pressure=(self.boundary_weight*b_ratio).detach() if b_active else b_ratio.detach()*0,
                       qoi_pressure=(self.rho/(1-self.rho)*q_ratio).detach() if q_active else q_ratio.detach()*0,
                       raw_boundary_ratio=b_ratio.detach(),raw_qoi_ratio=q_ratio.detach())
        self.losses=(full.mean(),qoi.mean(),boundary.mean())
        # A=full, B=full+lambda*boundary, C=(1-rho)*full+rho*qoi, D=C+lambda*boundary.
        base=((1-self.rho)*full+self.rho*qoi) if q_active else full
        return (base+self.boundary_weight*boundary if b_active else base).mean()


# bank의 방향·가중치는 학습 파라미터가 아니다. 사례 순서는 trainer에서 dataset과 대조한다.
def load_bank(path,device):
    bank=torch.load(path,map_location='cpu',weights_only=False)
    return dict(indices=bank['indices'].to(device=device,dtype=torch.long),weights=bank['weights'].to(device=device,dtype=torch.float32),
                case_to_group=bank['case_to_group'].to(device=device,dtype=torch.long),case_keys=bank.get('case_keys'))
