"""Small conditional U-Net vector field for a 2D Flow Matching baseline."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


# 스칼라 flow time [B]를 sin/cos 주파수 특징 [B,time_dim]으로 바꾼다.
def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    frequencies = torch.exp(
        -math.log(10_000.0)
        * torch.arange(half, device=t.device, dtype=t.dtype)
        / max(half - 1, 1)
    )
    phase = t[:, None] * frequencies[None, :]
    embedding = torch.cat((torch.sin(phase), torch.cos(phase)), dim=1)
    if dim % 2:
        embedding = F.pad(embedding, (0, 1))
    return embedding


# condition:[B,C]에서 채널별 scale/shift를 예측해 공간 전체에 broadcast하는 residual block이다.
class ResidualFiLMBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, condition_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.film = nn.Linear(condition_dim, 2 * out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (nn.Identity() if in_channels == out_channels
                     else nn.Conv2d(in_channels, out_channels, kernel_size=1))

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(condition).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


# sinogram:[B,1,90,128] -> global feature:[B,128]. 영상 위치별 특징 지도는 아니다.
class SinogramEncoder(nn.Module):
    """Encode log-normalized sinogram counts into a global condition vector."""

    def __init__(self, output_dim: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.project = nn.Linear(128, output_dim)

    def forward(self, sinogram: torch.Tensor) -> torch.Tensor:
        return self.project(self.features(sinogram))


class ConditionalFMUNet(nn.Module):
    """Two-channel [z_t, OSEM/scale] CFM; ROI arguments are ignored.

    Legacy fixed configuration keys are accepted only for the existing
    linear/OSEM/image checkpoints. Removed experiment types raise an error.
    """
    def __init__(self,base_channels=32,condition_dim=256,time_dim=128,
                 source_noise_std=1.,osem_iterations=10,osem_subsets=6,**legacy):
        super().__init__()
        # 아래 legacy 키는 기존 checkpoint 호환성 검사다. 보조 상태/로그 영상 계산 분기는 존재하지 않는다.
        # This old metadata value has no effect when activity_state is none.
        legacy.pop('activity_state_weight',None)
        fixed=dict(conditioning='global-osem',source_distribution='osem',
                   image_transform='linear',source_space='activity',representation='image',
                   activity_state='none',reference_activity=1.,block_size=4,activity_state_weight=1.)
        if any(key not in fixed or value!=fixed[key] for key,value in legacy.items()):
            raise ValueError(f'Only linear OSEM image CFM is supported: {legacy}')
        if base_channels%8 or source_noise_std<=0:raise ValueError('Invalid channel count or source noise')
        self.base_channels=base_channels;self.condition_dim=condition_dim;self.time_dim=time_dim
        self.source_noise_std=source_noise_std;self.osem_iterations=osem_iterations;self.osem_subsets=osem_subsets
        for key,value in fixed.items():setattr(self,key,value)
        self.objective='cfm'
        b=base_channels
        self.sinogram_encoder = SinogramEncoder(output_dim=128)
        # sinogram 특징128개+count 조건1개를 condition_dim(기본256)으로 보낸다.
        self.condition_mlp = nn.Sequential(
            nn.Linear(129, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, condition_dim),
            nn.SiLU(),
            nn.Linear(condition_dim, condition_dim),
        )

        # 공간 입력은 정확히2채널:[z_t,OSEM/scale]. 출력1채널은 영상이 아니라 속도다.
        self.stem = nn.Conv2d(2,
                              b, kernel_size=3, padding=1)
        self.enc1 = ResidualFiLMBlock(b, b, condition_dim)
        self.down1 = nn.Conv2d(b, 2 * b, kernel_size=4, stride=2, padding=1)
        self.enc2 = ResidualFiLMBlock(2 * b, 2 * b, condition_dim)
        self.down2 = nn.Conv2d(2 * b, 4 * b, kernel_size=4, stride=2, padding=1)
        self.enc3 = ResidualFiLMBlock(4 * b, 4 * b, condition_dim)
        self.down3 = nn.Conv2d(4 * b, 4 * b, kernel_size=4, stride=2, padding=1)
        self.middle = ResidualFiLMBlock(4 * b, 4 * b, condition_dim)

        self.up3 = nn.Conv2d(8 * b, 4 * b, kernel_size=3, padding=1)
        self.dec3 = ResidualFiLMBlock(4 * b, 4 * b, condition_dim)
        self.up2 = nn.Conv2d(6 * b, 2 * b, kernel_size=3, padding=1)
        self.dec2 = ResidualFiLMBlock(2 * b, 2 * b, condition_dim)
        self.up1 = nn.Conv2d(3 * b, b, kernel_size=3, padding=1)
        self.dec1 = ResidualFiLMBlock(b, b, condition_dim)
        self.output_norm = nn.GroupNorm(8, b)
        self.output_conv = nn.Conv2d(b, 1, kernel_size=3, padding=1)

    def get_config(self):
        return dict(base_channels=self.base_channels,condition_dim=self.condition_dim,time_dim=self.time_dim,
                    source_noise_std=self.source_noise_std,osem_iterations=self.osem_iterations,osem_subsets=self.osem_subsets,
                    conditioning='global-osem',source_distribution='osem',image_transform='linear',source_space='activity',
                    representation='image',activity_state='none')

    def forward(self, x_t: torch.Tensor, t: torch.Tensor,
                    sinogram: torch.Tensor, target_roi: torch.Tensor | None,
                    reference_roi: torch.Tensor | None, dose: torch.Tensor,
                    spatial_condition: torch.Tensor | None = None) -> torch.Tensor:
        height, width = x_t.shape[-2:]
        pad_h = (-height) % 8
        pad_w = (-width) % 8
        if spatial_condition is None:raise ValueError('OSEM of the same observation is required')
        # x_t와 OSEM만 결합한다. target_roi/reference_roi 인자는 기존 호출 호환용이며 사용하지 않는다.
        model_input=torch.cat((x_t,spatial_condition),dim=1)
        if pad_h or pad_w:
            model_input = F.pad(model_input, (0, pad_w, 0, pad_h))

        sino_condition = self.sinogram_encoder(sinogram)
        # 관측/count embedding과 time embedding을 더해 모든 FiLM block에 같은 조건을 제공한다.
        condition = self.condition_mlp(
            torch.cat((sino_condition, dose[:, None]), dim=1)
        ) + self.time_mlp(timestep_embedding(t, self.time_mlp[0].in_features))

        stem=self.stem(model_input)
        # Encoder 해상도:H -> H/2 -> H/4 -> H/8. decoder는 skip feature와 함께 복원한다.
        e1 = self.enc1(stem, condition)
        e2 = self.enc2(self.down1(e1), condition)
        e3 = self.enc3(self.down2(e2), condition)
        h = self.middle(self.down3(e3), condition)

        h = F.interpolate(h, size=e3.shape[-2:], mode="nearest")
        h = self.dec3(self.up3(torch.cat((h, e3), dim=1)), condition)
        h = F.interpolate(h, size=e2.shape[-2:], mode="nearest")
        h = self.dec2(self.up2(torch.cat((h, e2), dim=1)), condition)
        h = F.interpolate(h, size=e1.shape[-2:], mode="nearest")
        h = self.dec1(self.up1(torch.cat((h, e1), dim=1)), condition)
        # [B,1,H,W]의 dz/dt를 반환한다. 최종 영상은 이 속도를 ODE 적분한 후 얻는다.
        velocity = self.output_conv(F.silu(self.output_norm(h)))
        velocity=velocity[..., :height, :width]
        return velocity
