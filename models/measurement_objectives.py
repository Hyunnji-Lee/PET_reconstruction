"""Mask-free PET measurement objectives for the phantom pilot."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def poisson_deviance(observed: torch.Tensor, expected: torch.Tensor,
                     reduction: str = 'mean') -> torch.Tensor:
    """Per-case Poisson deviance, averaged over sinogram bins by default."""
    y = observed.to(dtype=expected.dtype)
    lam = expected.clamp_min(1e-8)
    term = lam - y
    positive = y > 0
    term = term + torch.where(positive, y * (torch.log(y.clamp_min(1e-30)) - torch.log(lam)), 0.)
    value = 2. * term
    if reduction == 'none':
        return value.flatten(1).mean(1)
    if reduction == 'mean':
        return value.mean()
    if reduction == 'sum':
        return value.sum()
    raise ValueError(f'Unknown reduction: {reduction}')


def integrate_differentiable(model, source: torch.Tensor, sinogram: torch.Tensor,
                             dose: torch.Tensor, spatial_condition: torch.Tensor,
                             steps: int = 8) -> torch.Tensor:
    """Euler-integrate the student without inference_mode/no_grad."""
    if steps < 1:
        raise ValueError('steps must be positive')
    state = source
    dt = 1. / steps
    for k in range(steps):
        t = torch.full((len(state),), k * dt, device=state.device, dtype=state.dtype)
        def field(z, time):
            return model(z, time, sinogram, None, None, dose,
                         spatial_condition=spatial_condition)
        # Rematerialize each vector-field call in backward to bound memory for endpoint losses.
        velocity = checkpoint(field, state, t, use_reentrant=False)
        state = state + dt * velocity
    return state


def normalized_directional_penalty(error: torch.Tensor,
                                   direction: torch.Tensor) -> torch.Tensor:
    """Trace-one rank-one metric; isotropic expected scale matches pixel MSE."""
    e = error.flatten(1)
    p = direction.detach().to(dtype=e.dtype).flatten(1)
    if e.shape != p.shape:
        raise ValueError(f'Error/direction shape mismatch: {e.shape} != {p.shape}')
    denom = p.square().sum(1).clamp_min(1e-20)
    return ((e * p).sum(1).square() / denom).mean()


def measurement_counts_and_conditions(expected: torch.Tensor,
                                      total_counts: torch.Tensor,
                                      input_fraction: float,
                                      heldout_fraction: float,
                                      generator: torch.Generator | None = None):
    """Draw independent input/held-out Poisson counts from a common phantom mean."""
    if input_fraction <= 0 or heldout_fraction <= 0 or input_fraction + heldout_fraction > 1. + 1e-8:
        raise ValueError('Count fractions must be positive and sum to at most one')
    y_input = torch.poisson(expected * input_fraction, generator=generator)
    y_heldout = torch.poisson(expected * heldout_fraction, generator=generator)
    input_budget = total_counts * input_fraction
    heldout_budget = total_counts * heldout_fraction
    return y_input, y_heldout, input_budget, heldout_budget
