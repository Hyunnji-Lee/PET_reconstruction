"""ROI-free OSEM condition for the same raw count observation as CFM sees."""
import torch
from models.pet_torch_radon import TorchRadonPET
from models.activity_coordinates import encode_activity


# 고정 PET 연산자와 subset 행렬을 붙인다. 신경망이 학습하는 파라미터는 아니다.
def attach_osem_operator(model,matrix_path,device):
    model.pet_operator=TorchRadonPET(device=device).load_matrix(matrix_path)
    model.pet_operator.subset_matrices(model.osem_subsets)


# OSEM 계산으로 gradient를 전파하지 않는다. observed는 신경망 조건과 같은 관측이다.
@torch.no_grad()
def osem_condition(model,observed,transmission,exposure,activity_scale,return_activity=False):
    if observed.shape[-2:]!=(90,128):raise ValueError('OSEM baseline requires TorchRadon 90x128 counts')
    n=model.osem_iterations
    activity=model.pet_operator.osem(observed,transmission,exposure,iterations=n,
        subsets=model.osem_subsets,checkpoints=(n,))[n]
    if not torch.isfinite(activity).all():raise FloatingPointError('Nonfinite OSEM reconstruction')
    activity=activity.clamp_min(0)
    # state/condition은 x_OSEM/6, activity는 source 생성에 쓸 원래 활동도다.
    state=encode_activity(activity,'linear',activity_scale)
    return (state,activity) if return_activity else state
