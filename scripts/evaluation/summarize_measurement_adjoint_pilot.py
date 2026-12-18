"""Summarize paired mask-free measurement-pilot validation results."""
import argparse
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'runs/experiments/measurement_adjoint_pilot')
    a=p.parse_args();root=a.root.resolve()
    metrics=['qoi_ratio_mae','qoi_ratio_bias','qoi_ratio_crps','qoi_coverage90',
        'target_activity_mae','target_activity_bias','reference_activity_mae','reference_activity_bias',
        'lesion_voxel_mae','full_image_mae','brain_mae','brain_ssim',
        'heldout_observed_deviance','heldout_expected_deviance']
    rows=[]
    condition_frames=[]
    for seed in (2027,2028):
        for arm in 'ABCD':
            path=root/f'{arm}_seed{seed}'/'evaluation_validation'/'observations.csv'
            if not path.exists():raise FileNotFoundError(path)
            frame=pd.read_csv(path)
            frame['seed']=seed;frame['arm']=arm
            condition_frames.append(frame.groupby(['seed','arm','condition'],as_index=False)[metrics].mean())
            row=dict(seed=seed,arm=arm,observations=len(frame))
            row.update(frame[metrics].mean(numeric_only=True).to_dict());rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(root/'summary_by_seed.csv',index=False)
    summary.groupby('arm')[metrics].mean().to_csv(root/'summary.csv')
    pd.concat(condition_frames,ignore_index=True).to_csv(root/'summary_by_condition.csv',index=False)
    paired=[]
    for seed in (2027,2028):
        by=summary[summary.seed==seed].set_index('arm')
        for new,base in [('B','A'),('C','A'),('D','A'),('D','C')]:
            delta=by.loc[new,metrics]-by.loc[base,metrics]
            paired.append(dict(seed=seed,contrast=f'{new}-{base}',**delta.to_dict()))
    pd.DataFrame(paired).to_csv(root/'paired_changes.csv',index=False)
    print(summary.to_string(index=False,float_format=lambda x:f'{x:.6g}'))
    print('\nPaired changes (negative is better for absolute-error/deviance metrics; bias is signed):')
    print(pd.DataFrame(paired).to_string(index=False,float_format=lambda x:f'{x:.6g}'))


if __name__=='__main__':main()
