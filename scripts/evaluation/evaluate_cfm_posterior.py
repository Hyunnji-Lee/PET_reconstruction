"""Evaluate linear OSEM-conditioned CFM on validation or held-out test."""
import argparse
import os
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
PROJECT_ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(PROJECT_ROOT))
from models.sampling import load_checkpoint,integrate_flow
from models.osem_condition import osem_condition
from models.activity_coordinates import decode_activity
from scripts.evaluation.metrics import (REGIONS,BASE_IMAGE_FIELDS,SCOPED_IMAGE_FIELDS,region_mean,region_values,interval_columns,image_metrics,scoped_image_metrics,aggregate_rows,empirical_crps)
from scripts.evaluation.posterior_visualization import save_posterior_comparison
BASELINE=json.loads((PROJECT_ROOT/'configs/baseline.json').read_text())
COUNT_LEVELS=('count20',)

def resolve_workspace_path(path: str | Path) -> Path:
    path = Path(path)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()

def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path,
                        default=Path(BASELINE['data_root']))
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--repeat-root", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--max-repeats", type=int, default=BASELINE['evaluation_settings']['max_repeats'],
                        help="Use this many evenly spaced noise repeats per case/count condition")
    parser.add_argument("--image-repeats", type=int, default=1,
                        help="Compute image metrics/save means for this many selected repeats")
    parser.add_argument("--samples-per-observation", type=int, default=BASELINE['evaluation_settings']['samples_per_observation'])
    parser.add_argument("--ode-steps", type=int, default=BASELINE['evaluation_settings']['ode_steps'])
    parser.add_argument('--readout',choices=('checkpoint','pixel'),default='checkpoint')
    parser.add_argument("--inference-batch-size", type=int, default=32,
                        help="Posterior image trajectories in one GPU batch")
    parser.add_argument("--max-cases", type=int, default=None,
                        help="Optional case limit for a quick pipeline check")
    parser.add_argument("--seed", type=int, default=7813)
    parser.add_argument("--save-images", action="store_true",
                        help="Save selected posterior maps as NPZ and GT-comparison PNG files")
    args = parser.parse_args()
    if min(args.max_repeats, args.samples_per_observation, args.ode_steps,
           args.inference_batch_size) < 1 or args.image_repeats < 0:
        parser.error("repeat, sample, step, and batch counts must be positive")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")

    if os.environ.get('CUDA_VISIBLE_DEVICES','0') not in ['0','3']:
        raise RuntimeError('Use one authorized physical GPU0 or3 per worker')
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA GPU 0 is required; CPU fallback is disabled")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed)

    data_root = resolve_workspace_path(args.data_root)
    split_manifest_path = resolve_workspace_path(
        args.split_manifest if args.split_manifest is not None
        else data_root / "model_split_manifest.json"
    )
    dataset_manifest_path = data_root / "dataset_manifest.json"
    split_manifest = json.loads(split_manifest_path.read_text())
    dataset_manifest = json.loads(dataset_manifest_path.read_text())
    count_levels = tuple(split_manifest.get("count_levels", dataset_manifest.get("count_levels", COUNT_LEVELS)))
    if args.split not in split_manifest["split_summary"]:
        raise ValueError(f"Split {args.split!r} not found in {split_manifest_path}")

    repeat_root_text = args.repeat_root
    if repeat_root_text is None:
        key = "validation_repeats" if args.split == "validation" else "test_repeats"
        repeat_root_text = Path(split_manifest["noise_sampling"][key])
    repeat_root = resolve_workspace_path(repeat_root_text)
    checkpoint_path = resolve_workspace_path(args.checkpoint)
    out_dir = (resolve_workspace_path(args.out_dir) if args.out_dir is not None
               else checkpoint_path.parent / f"evaluation_{args.split}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}; choose another --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    model, activity_scale, checkpoint = load_checkpoint(checkpoint_path, device)
    if model.conditioning=='global-osem' and split_manifest.get('image_grid',{}).get('projector_backend')!='torchradon_sparse_matched':
        raise ValueError('OSEM checkpoint requires matched TorchRadon measurements')
    selected_paths = split_manifest["split_summary"][args.split]["activity_case_paths"]
    samples_by_rel = {}
    for sample in dataset_manifest["samples"]:
        folder = resolve_workspace_path(sample["folder"])
        samples_by_rel[folder.relative_to(data_root).as_posix()] = sample
    if args.max_cases is not None:
        selected_paths = selected_paths[:args.max_cases]

    repeat_rows: list[dict[str, object]] = []
    image_rows: list[dict[str, object]] = []
    sample_image_rows: list[dict[str, object]] = []
    images_dir = out_dir / "posterior_images"
    if args.save_images:
        images_dir.mkdir(parents=True, exist_ok=True)

    for case_number, folder_text in enumerate(selected_paths, start=1):
        case_dir = resolve_workspace_path(folder_text)
        relative_case = case_dir.relative_to(data_root)
        relative_text = relative_case.as_posix()
        sample_meta = samples_by_rel.get(relative_text, {})
        subject_id = str(sample_meta.get("subject_id", relative_case.parts[0]))
        group = str(sample_meta.get("group", relative_case.parts[-1]))
        z_value = int(sample_meta.get("z", next(
            (part[1:] for part in relative_case.parts if part.startswith("z") and part[1:].isdigit()),
            "-1",
        )))
        case_name = str(sample_meta.get("case", relative_case.name))
        pattern_id = int(sample_meta.get("pattern_id", -1))
        phantom_path = case_dir.parent / f"{case_dir.name}_phantom.npz"
        with np.load(phantom_path) as phantom:
            truth = np.asarray(phantom["activity"], dtype=np.float32)
            # Preserve fractional area weights in resampled image grids.
            target_roi = np.asarray(phantom["target_roi"])
            reference_roi = np.asarray(phantom["reference_roi"])
            labels = np.asarray(phantom["tissue_labels"], dtype=np.uint8)
        masks = {
            "target": target_roi,
            "reference": reference_roi,
            "gm": labels == 2,
            "wm": labels == 3,
        }
        brain_mask = np.isin(labels, [1, 2, 3])
        if not brain_mask.any():
            brain_mask = truth > 0
        true_regions = {
            region: float(region_mean(truth, mask))
            for region, mask in masks.items()
        }
        true_qoi = true_regions["target"] / max(true_regions["reference"], 1e-8)
        native_qoi = float(sample_meta.get("native_ground_truth_roi_ratio", true_qoi))

        for level in count_levels:
            physics=None
            if model.conditioning=='global-osem':
                with np.load(case_dir/f'{level}_counts.npz') as f:
                    physics=(torch.tensor(f['attenuation_factors'],device=device)[None,None],
                             float(f['acquisition_scale']))
            repeat_path = repeat_root / relative_case.parent / relative_case.name / f"{level}_repeats.npz"
            if not repeat_path.exists():
                raise FileNotFoundError(repeat_path)
            with np.load(repeat_path) as repeated:
                observed_all = np.asarray(repeated["observed_sinograms"])
                total_counts = int(repeated["target_counts"])
            repeat_count = min(args.max_repeats, observed_all.shape[0])
            if repeat_count == observed_all.shape[0]:
                repeat_indices = np.arange(repeat_count)
            else:
                repeat_indices = np.linspace(0, observed_all.shape[0] - 1,
                                             repeat_count).round().astype(int)
            image_repeat_set = set(repeat_indices[:min(args.image_repeats, repeat_count)].tolist())
            samples_in_batch = min(args.samples_per_observation, args.inference_batch_size)
            observation_batch = max(1, args.inference_batch_size // samples_in_batch)

            for start in range(0, repeat_count, observation_batch):
                end = min(start + observation_batch, repeat_count)
                source_indices = repeat_indices[start:end]
                observed = observed_all[source_indices].astype(np.float32)
                obs_tensor = torch.from_numpy(observed).to(device).unsqueeze(1)
                sino = torch.log1p(obs_tensor) / math.log1p(total_counts)
                dose = torch.full(
                    (len(source_indices),), math.log10(total_counts / 1_000_000.0),
                    device=device, dtype=torch.float32,
                )
                spatial,source_activity=osem_condition(model,obs_tensor,physics[0].expand(len(source_indices),-1,-1,-1),
                    physics[1],activity_scale,return_activity=True)
                generated = integrate_flow(
                    model, sino, None, None, dose,
                    args.samples_per_observation, args.inference_batch_size,
                    args.ode_steps,
                    activity_scale, generator,spatial_condition=spatial,readout=args.readout,source_activity=source_activity,
                )
                generated_regions = region_values(generated, masks)

                for batch_index, repeat_index in enumerate(source_indices):
                    qoi_samples = generated_regions["qoi"][batch_index:batch_index + 1]
                    row: dict[str, object] = {
                        "subject_id": subject_id,
                        "group": group,
                        "case": case_name,
                        "z": z_value,
                        "pattern_id": pattern_id,
                        "case_path": relative_text,
                        "count_level": level,
                        "repeat_index": int(repeat_index),
                        "qoi_true": true_qoi,
                    }
                    row.update(interval_columns("qoi", qoi_samples, true_qoi))
                    row['qoi_crps'],row['qoi_fair_crps']=empirical_crps(qoi_samples,true_qoi)
                    row['qoi_sample_abs_error_mean']=float(np.mean(np.abs(qoi_samples-true_qoi)))
                    if spatial is not None:
                        osem_map=decode_activity(spatial[batch_index,0],'linear',activity_scale).cpu().numpy()
                        osem_q=float(region_mean(osem_map,target_roi)/max(float(region_mean(osem_map,reference_roi)),1e-8))
                        row.update(osem_qoi=osem_q,osem_qoi_abs_error=abs(osem_q-true_qoi))
                    if "native_ground_truth_roi_ratio" in sample_meta:
                        row["qoi_native_true"] = native_qoi
                        row.update(interval_columns("qoi_native", qoi_samples, native_qoi))
                    for region in REGIONS:
                        row.update(interval_columns(region, generated_regions[region][batch_index:batch_index + 1],
                                                    true_regions[region]))
                    repeat_rows.append(row)

                    if int(repeat_index) in image_repeat_set:
                        posterior_samples = generated[batch_index]
                        posterior_mean = posterior_samples.mean(axis=0)
                        posterior_std = posterior_samples.std(axis=0, ddof=1) if len(posterior_samples) > 1 else np.zeros_like(posterior_mean)
                        image_row = {
                            "subject_id": subject_id,
                            "group": group,
                            "case": case_name,
                            "z": z_value,
                            "pattern_id": pattern_id,
                            "case_path": relative_text,
                            "count_level": level,
                            "repeat_index": int(repeat_index),
                        }
                        image_metadata=image_row.copy()
                        image_row.update(scoped_image_metrics(truth, posterior_mean, brain_mask))
                        for draw_index,draw in enumerate(posterior_samples):
                            sample_image_rows.append(dict(**image_metadata,
                                draw_index=draw_index,**scoped_image_metrics(truth,draw,brain_mask)))
                        osem_activity=None
                        if spatial is not None:
                            osem_activity=decode_activity(spatial[batch_index,0],'linear',activity_scale).cpu().numpy()
                            image_row.update({'osem_'+k:v for k,v in scoped_image_metrics(truth,osem_activity,brain_mask).items()})
                            image_row['osem_qoi']=float(region_mean(osem_activity,target_roi)/max(float(region_mean(osem_activity,reference_roi)),1e-8))
                            image_row['osem_qoi_abs_error']=abs(image_row['osem_qoi']-true_qoi)
                        image_rows.append(image_row)
                        if args.save_images:
                            image_path = images_dir / relative_case.parent / relative_case.name
                            image_path.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(
                                image_path / f"{level}_repeat_{int(repeat_index):03d}.npz",
                                posterior_mean=posterior_mean.astype(np.float32),
                                posterior_std=posterior_std.astype(np.float32),
                                estimate_type=np.asarray('conditional_flow_samples'),
                                ground_truth=truth,
                                target_roi=target_roi,
                                reference_roi=reference_roi,
                                qoi_samples=qoi_samples.reshape(-1).astype(np.float32),
                                qoi_true=np.float32(true_qoi),
                                qoi_native_true=np.float32(native_qoi),
                                brain_mask=brain_mask,
                                posterior_samples_preview=posterior_samples[:4],
                                **({'osem_activity':osem_activity} if osem_activity is not None else {}),
                            )
                            save_posterior_comparison(
                                image_path / f"{level}_repeat_{int(repeat_index):03d}.png",
                                truth, posterior_mean, posterior_std, target_roi, reference_roi,
                                qoi_samples, true_qoi,
                                f"{relative_text} | {level} | repeat {int(repeat_index)}",
                                image_row,
                            )
        print(f"[{case_number}/{len(selected_paths)}] {relative_text}", flush=True)

    write_csv(out_dir / "repeat_metrics.csv", repeat_rows)
    write_csv(out_dir / "image_metrics.csv", image_rows)
    write_csv(out_dir / "sample_image_metrics.csv", sample_image_rows)
    summary_fields = ["qoi_posterior_mean", "qoi_abs_error", "qoi_signed_error",
                      "qoi_crps", "qoi_fair_crps", "qoi_sample_abs_error_mean",
                      "qoi_posterior_std", "qoi_width90", "qoi_width95",
                      "qoi_coverage90", "qoi_coverage95"]
    if repeat_rows and "qoi_native_abs_error" in repeat_rows[0]:
        summary_fields.extend(["qoi_native_abs_error", "qoi_native_signed_error",
                               "qoi_native_coverage90", "qoi_native_coverage95"])
    for region in REGIONS:
        summary_fields.extend([
            f"{region}_posterior_mean", f"{region}_abs_error",
            f"{region}_width90", f"{region}_coverage90",
        ])
    case_summary = aggregate_rows(
        repeat_rows, ("subject_id", "group", "case_path", "count_level"), summary_fields
    )
    subject_summary = aggregate_rows(
        case_summary, ("subject_id", "group", "count_level"),
        [f"mean_{field}" for field in summary_fields],
    )
    group_summary = aggregate_rows(
        subject_summary, ("group", "count_level"),
        [f"mean_{field}" for field in summary_fields],
    )
    write_csv(out_dir / "case_summary.csv", case_summary)
    write_csv(out_dir / "subject_summary.csv", subject_summary)
    write_csv(out_dir / "summary_by_group_count.csv", group_summary)
    image_fields = SCOPED_IMAGE_FIELDS
    image_summary = aggregate_rows(
        image_rows, ("subject_id", "group", "case_path", "count_level"),
        image_fields,
    )
    image_subject_summary = aggregate_rows(
        image_summary, ("subject_id", "group", "count_level"),
        tuple('mean_'+field for field in image_fields),
    )
    image_group_summary = aggregate_rows(
        image_subject_summary, ("group", "count_level"),
        tuple('mean_'+field for field in image_fields),
    )
    write_csv(out_dir / "image_summary_by_group_count.csv", image_group_summary)
    if model.conditioning=='global-osem' and image_rows:
        comparison=[]
        for label,prefix in [(f'OSEM{model.osem_iterations}','osem_'),('CFM_posterior_mean','')]:
            comparison.append(dict(method=label,image_observations=len(image_rows),
                **{field:float(np.mean([r[prefix+field] for r in image_rows])) for field in image_fields}))
        write_csv(out_dir/'osem_vs_cfm_image_summary.csv',comparison)

    run_metadata = {
        "checkpoint": checkpoint_path.as_posix(),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "data_root": data_root.as_posix(),
        "image_grid": split_manifest.get("image_grid"),
        "split": args.split,
        "repeat_root": repeat_root.as_posix(),
        "max_repeats_per_case_count": args.max_repeats,
        "samples_per_observation": args.samples_per_observation,
        "objective":'cfm',
        "image_transform":'linear',
        "source_space":'activity',
        "source_noise_std_units":'physical activity' if 'activity'=='activity' else 'model coordinates',
        "representation":'image',
        "training_qoi_metric_mode":checkpoint.get('training_args',{}).get('qoi_metric_mode') if checkpoint.get('training_args',{}).get('qoi_metric_dir') else None,
        "qoi_metric_used_for_inference":False,
        "readout":'pixel',
        "estimate_type":'conditional_flow_samples',
        "intervals_applicable":True,
        "ode_solver": 'Euler',
        "ode_steps": args.ode_steps,
        "activity_scale": activity_scale,
        "source_distribution": model.source_distribution,
        "source_noise_std": model.source_noise_std,
        "conditioning":model.conditioning,
        "roi_used_for_inference":model.conditioning!='global-osem',
        "osem_iterations":model.osem_iterations if model.conditioning=='global-osem' else None,
        "osem_subsets":model.osem_subsets if model.conditioning=='global-osem' else None,
        "source_reference_activity_prior": model.reference_activity,
        "device": str(device),
        "seed": args.seed,
        "qoi_definition": "ROI-weighted mean target activity / ROI-weighted mean reference activity; binary masks or fractional pixel-area weights as saved; relative simulator units, not calibrated SUVr",
        "image_metric_mask": "discrete CSF/GM/WM tissue labels (1,2,3)",
        "image_primary_metric":"full_mae",
        "image_metric_scopes":{
            "legacy_unprefixed":"Brain mask; historical column definitions are unchanged",
            "full_prefix":"All pixels of the reconstruction grid, including zero background and corners",
            "outside_brain":"Complement of brain mask; can include nonzero partial-volume activity",
            "zero_gt":"Exactly GT=0 pixels; diagnostic evaluation only",
            "range_metrics":"NRMSE/PSNR/SSIM use max(GT)-min(GT) within the corresponding scope"
        },
        "region_definitions": {
            "target": "saved target ROI; synthetic lesion ROI or matched-normal pseudo-ROI",
            "reference": "saved high-confidence reference WM ROI",
            "gm": "downsampled discrete tissue label 2",
            "wm": "downsampled discrete tissue label 3",
        },
        "aggregation": "repeat rows -> activity case -> subject -> group/count level, giving equal subject weight in the final group summaries",
        "metrics": {
            "image": ["MAE", "RMSE", "normalized RMSE", "PSNR", "SSIM"],
            "regional": ["posterior mean absolute error", "90/95 interval width and coverage"],
            "qoi": ["posterior mean absolute/signed error", "posterior SD", "90/95 interval width and empirical coverage"],
        },
    }
    (out_dir / "evaluation_config.json").write_text(json.dumps(run_metadata, indent=2) + "\n")
    print(f"Saved evaluation outputs to {out_dir}", flush=True)

if __name__=='__main__':main()
