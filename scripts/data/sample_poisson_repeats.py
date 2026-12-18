"""Generate repeated Poisson measurements from the prepared PET expectations.

Each repetition reuses a fixed phantom and its expected sinogram, changing
only the random counting noise. This is intended for noise sensitivity and
posterior calibration pilots, not as independent anatomical training data.
"""
from __future__ import annotations

import argparse
import csv
import json
import zlib
from pathlib import Path

import numpy as np


DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm'
LEVELS = ("low", "medium", "high")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path,
                        help="Output directory; defaults to ROOT/repeated_poisson")
    parser.add_argument("--split-manifest", type=Path,
                        help="Optional split manifest to select validation or test cases")
    parser.add_argument("--split", choices=("validation", "test"),
                        help="Split to repeat; requires --split-manifest")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--z-slices", type=int, nargs="+",
                        help="Optional axial slice indices to repeat; defaults to every prepared slice")
    args = parser.parse_args()
    levels = LEVELS
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    root = args.root.resolve()
    if bool(args.split_manifest) != bool(args.split):
        parser.error("--split-manifest and --split must be provided together")
    if args.out is not None:
        output_root = args.out
    elif args.split == "validation":
        output_root = root / "repeated_poisson_validation"
    else:
        output_root = root / "repeated_poisson"
    output_root.mkdir(parents=True, exist_ok=True)

    if args.split_manifest is not None:
        split_manifest = json.loads(args.split_manifest.read_text())
        levels = tuple(split_manifest.get("count_levels", LEVELS))
        if args.split not in split_manifest["split_summary"]:
            raise ValueError(f"Split {args.split!r} not found in {args.split_manifest}")
        folders = split_manifest["split_summary"][args.split]["activity_case_paths"]
        case_dirs = [Path(path) if Path(path).is_absolute() else Path.cwd() / path
                     for path in folders]
    else:
        dataset_manifest_path = root / "dataset_manifest.json"
        if dataset_manifest_path.exists():
            dataset_manifest = json.loads(dataset_manifest_path.read_text())
            levels = tuple(dataset_manifest.get("count_levels", LEVELS))
            folders = [sample["folder"] for sample in dataset_manifest.get("samples", [])]
            case_dirs = [Path(path) if Path(path).is_absolute() else Path.cwd() / path
                         for path in folders]
        else:
            case_dirs = [p.parent for p in root.glob("normal/z*/**/*_phantom.npz")]
            case_dirs += [p.parent for p in root.glob("ms_moderate/z*/**/*_phantom.npz")]
    if args.z_slices:
        selected_z = set(args.z_slices)
        case_dirs = [case_dir for case_dir in case_dirs
                     if any(part.startswith("z") and part[1:].isdigit()
                            and int(part[1:]) in selected_z
                            for part in case_dir.relative_to(root).parts)]
    case_dirs = sorted(set(case_dir.resolve() for case_dir in case_dirs))
    phantom_paths = [case_dir.parent / f"{case_dir.name}_phantom.npz" for case_dir in case_dirs]
    if not phantom_paths:
        raise FileNotFoundError(f"No phantom files found under {root}")

    records: list[dict[str, object]] = []
    for phantom_path in phantom_paths:
        case_dir = phantom_path.parent / phantom_path.name.removesuffix("_phantom.npz")
        rel = case_dir.relative_to(root)
        with np.load(phantom_path) as phantom:
            activity = phantom["activity"]
            target, reference = phantom["target_roi"], phantom["reference_roi"]
            qoi = float(((activity * target).sum() / target.sum())
                        / ((activity * reference).sum() / reference.sum()))

        for level in levels:
            source_path = case_dir / f"{level}_counts.npz"
            if not source_path.exists():
                raise FileNotFoundError(source_path)
            with np.load(source_path) as source:
                expected = source["expected_sinogram"].astype(np.float32, copy=False)
                target_counts = int(source["target_counts"])
                angles = source["angles_deg"].astype(np.float32, copy=False)

            # CRC32 makes each condition's stream independent of file ordering.
            condition_key = zlib.crc32(f"{rel.as_posix()}:{level}".encode("utf-8"))
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, condition_key]))
            seeds = rng.integers(0, np.iinfo(np.uint64).max, size=args.repeats,
                                 dtype=np.uint64)
            observations = np.empty((args.repeats, *expected.shape), dtype=np.uint32)
            totals = np.empty(args.repeats, dtype=np.uint64)
            for index, replicate_seed in enumerate(seeds):
                observed = np.random.default_rng(int(replicate_seed)).poisson(expected)
                observations[index] = observed.astype(np.uint32, copy=False)
                totals[index] = observed.sum(dtype=np.uint64)
            if int(observations.max(initial=0)) <= np.iinfo(np.uint16).max:
                observations = observations.astype(np.uint16)

            out_dir = output_root / rel.parent / rel.name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{level}_repeats.npz"
            np.savez_compressed(
                out_path,
                observed_sinograms=observations,
                replicate_seeds=seeds,
                expected_sinogram=expected,
                angles_deg=angles,
                target_counts=np.int64(target_counts),
                ground_truth_roi_ratio=np.float32(qoi),
            )

            records.append({
                "group": rel.parts[0],
                "slice": next((part for part in rel.parts if part.startswith("z")), ""),
                "case": rel.parts[-1],
                "count_level": level,
                "target_counts": target_counts,
                "repeats": args.repeats,
                "ground_truth_roi_ratio": qoi,
                "expected_total_counts": float(expected.sum(dtype=np.float64)),
                "empirical_total_counts_mean": float(totals.mean()),
                "empirical_total_counts_std": float(totals.std(ddof=1)) if args.repeats > 1 else 0.0,
                "empirical_total_counts_min": int(totals.min()),
                "empirical_total_counts_max": int(totals.max()),
                "measurement_file": out_path.as_posix(),
                "file_size_bytes": out_path.stat().st_size,
            })
            print(f"{rel} {level}: "
                  f"{args.repeats} repeats, total-count mean={totals.mean():.1f}, "
                  f"std={totals.std(ddof=1) if args.repeats > 1 else 0.0:.1f}")

    manifest = {
        "description": "Independent Poisson realizations from each fixed expected sinogram",
        "seed": args.seed,
        "seed_scheme": "SeedSequence([master_seed, CRC32(relative phantom path + count level)]) then one uint64 seed per replicate",
        "repeats_per_phantom_count_condition": args.repeats,
        "selected_split": args.split if args.split else "all prepared cases",
        "selected_axial_slices": args.z_slices if args.z_slices else "all selected slices",
        "conditions": len(records),
        "total_measurements": len(records) * args.repeats,
        "records": records,
    }
    (output_root / "repeat_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (output_root / "count_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved {manifest['total_measurements']} measurements across "
          f"{len(records)} conditions to {output_root}")


if __name__ == "__main__":
    main()
