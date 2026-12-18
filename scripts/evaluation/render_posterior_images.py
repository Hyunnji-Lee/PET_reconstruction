"""Create comparison PNGs from an existing evaluation without GPU inference."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.evaluation.posterior_visualization import save_posterior_comparison


def render(task):
    source,destination,title,metrics=task
    with np.load(source) as data:
        save_posterior_comparison(destination,data['ground_truth'],data['posterior_mean'],
                                  data['posterior_std'],data['target_roi'],data['reference_roi'],
                                  data['qoi_samples'],float(data['qoi_true']),title,metrics,
                                  deterministic='estimate_type' in data and str(data['estimate_type'])=='deterministic_point')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-dir',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.workers<1: parser.error('--workers must be positive')
    root=args.evaluation_dir/'posterior_images'
    files=sorted(root.rglob('*.npz'))
    if not files: raise FileNotFoundError(f'No posterior NPZ files under {root}')
    metrics={}
    csv_path=args.evaluation_dir/'image_metrics_full_fov.csv'
    if not csv_path.exists():csv_path=args.evaluation_dir/'image_metrics.csv'
    if csv_path.exists():
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                metrics[(row['case_path'],row['count_level'],int(row['repeat_index']))]=row
    tasks=[]
    for source in files:
        relative=source.relative_to(root)
        level,repeat=source.stem.rsplit('_repeat_',1)
        tasks.append((source,source.with_suffix('.png'),str(relative),
                      metrics.get((relative.parent.as_posix(),level,int(repeat)))))
    import multiprocessing
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for i,_ in enumerate(pool.map(render,tasks),1):
            if i%24==0: print(f'PNG {i}/{len(tasks)}',flush=True)
    print(f'Saved {len(tasks)} PNGs alongside NPZ files in {root}',flush=True)


if __name__=='__main__': main()
