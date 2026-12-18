"""Region/ensemble/image metrics; all image errors are in activity units."""
import math
from collections import defaultdict
from typing import Iterable
import numpy as np
from scipy import ndimage
REGIONS=('target','reference','gm','wm')
BASE_IMAGE_FIELDS=('mae','rmse','nrmse','psnr_db','ssim')
SCOPED_IMAGE_FIELDS=tuple(BASE_IMAGE_FIELDS)+tuple('full_'+k for k in BASE_IMAGE_FIELDS)+('brain_fraction','outside_brain_mae','zero_gt_mae','brain_full_mae_contribution','outside_full_mae_contribution')

def region_mean(samples: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Mean over a binary ROI or fractional pixel-area occupancy weights."""
    if not mask.any():
        return np.full(samples.shape[:-2], np.nan, dtype=np.float64)
    if mask.dtype == np.bool_:
        return samples[..., mask].mean(axis=-1)
    return np.einsum('...hw,hw->...', samples, mask) / mask.sum()

def region_values(samples: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    values = {}
    for region, mask in masks.items():
        values[region] = region_mean(samples, mask)
    values["qoi"] = values["target"] / np.maximum(values["reference"], 1e-8)
    return values

def interval_columns(prefix: str, values: np.ndarray, truth: float) -> dict[str, float | int]:
    lower90, upper90 = np.quantile(values, [0.05, 0.95], axis=1)
    lower95, upper95 = np.quantile(values, [0.025, 0.975], axis=1)
    means = values.mean(axis=1)
    stds = values.std(axis=1, ddof=1) if values.shape[1] > 1 else np.zeros(values.shape[0])
    return {
        f"{prefix}_posterior_mean": float(means[0]),
        f"{prefix}_posterior_std": float(stds[0]),
        f"{prefix}_lower90": float(lower90[0]),
        f"{prefix}_upper90": float(upper90[0]),
        f"{prefix}_width90": float(upper90[0] - lower90[0]),
        f"{prefix}_coverage90": int(lower90[0] <= truth <= upper90[0]),
        f"{prefix}_lower95": float(lower95[0]),
        f"{prefix}_upper95": float(upper95[0]),
        f"{prefix}_width95": float(upper95[0] - lower95[0]),
        f"{prefix}_coverage95": int(lower95[0] <= truth <= upper95[0]),
        f"{prefix}_abs_error": float(abs(means[0] - truth)),
        f"{prefix}_signed_error": float(means[0] - truth),
    }

def image_metrics(truth: np.ndarray, estimate: np.ndarray,
                  brain_mask: np.ndarray) -> dict[str, float]:
    mask = brain_mask.astype(bool)
    true_values = truth[mask]
    pred_values = estimate[mask]
    mae = float(np.mean(np.abs(pred_values - true_values)))
    rmse = float(np.sqrt(np.mean((pred_values - true_values) ** 2)))
    data_range = max(float(true_values.max() - true_values.min()), 1e-8)
    nrmse = rmse / data_range
    psnr = 20.0 * math.log10(data_range / max(rmse, 1e-12))

    sigma = 1.5
    mu_true = ndimage.gaussian_filter(truth, sigma=sigma)
    mu_pred = ndimage.gaussian_filter(estimate, sigma=sigma)
    true_sq = ndimage.gaussian_filter(truth * truth, sigma=sigma)
    pred_sq = ndimage.gaussian_filter(estimate * estimate, sigma=sigma)
    cross = ndimage.gaussian_filter(truth * estimate, sigma=sigma)
    var_true = np.maximum(true_sq - mu_true * mu_true, 0.0)
    var_pred = np.maximum(pred_sq - mu_pred * mu_pred, 0.0)
    cov = cross - mu_true * mu_pred
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ssim_map = ((2 * mu_true * mu_pred + c1) * (2 * cov + c2)) / (
        (mu_true * mu_true + mu_pred * mu_pred + c1)
        * (var_true + var_pred + c2)
    )
    return {
        "mae": mae,
        "rmse": rmse,
        "nrmse": nrmse,
        "psnr_db": psnr,
        "ssim": float(np.mean(ssim_map[mask])),
    }

def scoped_image_metrics(truth: np.ndarray, estimate: np.ndarray,
                         brain_mask: np.ndarray) -> dict[str,float]:
    """Keep legacy brain fields; explicit full_* fields use ALL image pixels.

    Outside-brain includes partial-volume rims and need not equal GT=0.
    Full MAE contributions add exactly up to floating-point roundoff.
    """
    mask=np.asarray(brain_mask,dtype=bool)
    if mask.shape!=truth.shape or not mask.any():raise ValueError('A nonempty brain mask matching the image is required')
    legacy=image_metrics(truth,estimate,mask)
    full=image_metrics(truth,estimate,np.ones_like(mask))
    error=np.abs(np.asarray(estimate,dtype=np.float64)-np.asarray(truth,dtype=np.float64))
    outside=~mask;zero=np.asarray(truth)==0
    return {**legacy,**{'full_'+key:value for key,value in full.items()},
            'brain_fraction':float(mask.mean()),
            'outside_brain_mae':float(error[outside].mean()) if outside.any() else float('nan'),
            'zero_gt_mae':float(error[zero].mean()) if zero.any() else float('nan'),
            'brain_full_mae_contribution':float(error[mask].sum()/error.size),
            'outside_full_mae_contribution':float(error[outside].sum()/error.size)}

def aggregate_rows(
    rows: list[dict[str, object]],
    keys: tuple[str, ...],
    numeric_fields: Iterable[str],
) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    output: list[dict[str, object]] = []
    for key_values, group in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        result = {key: value for key, value in zip(keys, key_values)}
        result["n_rows"] = len(group)
        for field in numeric_fields:
            values = [float(row[field]) for row in group
                      if row.get(field) is not None and np.isfinite(float(row[field]))]
            output_field = field if field.startswith("mean_") else f"mean_{field}"
            result[output_field] = float(np.mean(values)) if values else float("nan")
        output.append(result)
    return output

def empirical_crps(samples,truth):
    """Empirical CDF CRPS and fair iid-ensemble CRPS for a 1D QoI."""
    s=np.asarray(samples,dtype=np.float64).reshape(-1)
    if not len(s) or not np.isfinite(s).all():raise ValueError('Finite QoI samples required')
    first=np.abs(s-truth).mean();pair=np.abs(s[:,None]-s[None,:]).sum();k=len(s)
    return float(first-pair/(2*k*k)),float(first-pair/(2*k*(k-1))) if k>1 else float('nan')
