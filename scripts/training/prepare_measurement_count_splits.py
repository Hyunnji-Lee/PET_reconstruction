"""Create independent train/validation Poisson count splits for the pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.data.brainweb_dataset import resolve_path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=ROOT / 'data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm')
    p.add_argument('--split-manifest', type=Path)
    p.add_argument('--out', type=Path, default=ROOT / 'runs/experiments/measurement_adjoint_pilot/count_splits')
    p.add_argument('--input-fraction', type=float, default=.8)
    p.add_argument('--heldout-fraction', type=float, default=.2)
    p.add_argument('--seed', type=int, default=62419)
    p.add_argument('--splits', nargs='+', choices=('train', 'validation'), default=('train', 'validation'))
    p.add_argument('--validation-repeats', type=int, default=5)
    a = p.parse_args()
    if a.input_fraction <= 0 or a.heldout_fraction <= 0 or a.input_fraction + a.heldout_fraction > 1. + 1e-8:
        p.error('Fractions must be positive and sum to at most one')
    data_root = resolve_path(a.data_root)
    manifest_path = resolve_path(a.split_manifest) if a.split_manifest else data_root / 'model_split_manifest.json'
    split_manifest = json.loads(manifest_path.read_text())
    if split_manifest.get('image_grid', {}).get('projector_backend') != 'torchradon_sparse_matched':
        p.error('Matched TorchRadon data are required')
    out = resolve_path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty count-split root: {out}')
    out.mkdir(parents=True, exist_ok=True)
    count_levels = split_manifest.get('count_levels', ['count20'])
    if len(count_levels) != 1:
        p.error('Pilot currently expects exactly one count level')

    if a.validation_repeats < 1:
        p.error('--validation-repeats must be positive')
    manifest = dict(status='complete', kind='independent_poisson_input_heldout_splits',
                    data_root=str(data_root), source_split_manifest=str(manifest_path),
                    source_split_manifest_sha256=sha256(manifest_path),
                    input_fraction=a.input_fraction, heldout_fraction=a.heldout_fraction,
                    seed=a.seed, validation_repeats=a.validation_repeats,
                    generated_splits=list(a.splits), cases={})
    level = count_levels[0]
    for split in a.splits:
        case_paths = split_manifest['split_summary'][split]['activity_case_paths']
        split_out = out / split
        split_out.mkdir(parents=True, exist_ok=True)
        records = []
        for index, case_text in enumerate(case_paths):
            case_dir = resolve_path(case_text)
            count_path = case_dir / f'{level}_counts.npz'
            with np.load(count_path) as z:
                expected = np.asarray(z['expected_sinogram'], dtype=np.float64)
                budget = float(z['target_counts'])
            # Each case has its own deterministic stream, independent of case order in other splits.
            repeat_count = 1 if split == 'train' else a.validation_repeats
            y_input = np.empty((repeat_count, *expected.shape), dtype=np.float32)
            y_heldout = np.empty_like(y_input)
            for repeat in range(repeat_count):
                case_seed = int(np.random.SeedSequence([a.seed, 0 if split == 'train' else 1, index, repeat]).generate_state(1)[0])
                rng = np.random.default_rng(case_seed)
                y_input[repeat] = rng.poisson(expected * a.input_fraction).astype(np.float32)
                y_heldout[repeat] = rng.poisson(expected * a.heldout_fraction).astype(np.float32)
            out_file = split_out / f'case_{index:06d}.npz'
            np.savez_compressed(out_file, input_counts=y_input, heldout_counts=y_heldout,
                                input_budget=np.float32(budget * a.input_fraction),
                                heldout_budget=np.float32(budget * a.heldout_fraction),
                                input_fraction=np.float32(a.input_fraction),
                                heldout_fraction=np.float32(a.heldout_fraction),
                                repeat_count=np.int32(repeat_count))
            records.append(dict(index=index, case_path=str(case_dir), count_level=level,
                                source_counts_sha256=sha256(count_path), split_file=str(out_file),
                                split_file_sha256=sha256(out_file)))
        manifest['cases'][split] = records
        print(f'{split}: wrote {len(records)} independent input/held-out count pairs', flush=True)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Wrote count-split manifest: {out / "manifest.json"}', flush=True)


if __name__ == '__main__':
    main()
