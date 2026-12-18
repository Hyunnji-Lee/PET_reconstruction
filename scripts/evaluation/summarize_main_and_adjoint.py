"""Assemble separate main/adjoint result tables and figures from cached evaluations.

CPU only: does not run inference, alter checkpoints, or combine study populations.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.diagnostics.analyze_tissue_boundaries import assess, boundary_pairs, paired_contrast
from scripts.evaluation.comparison_figures import save_reconstruction_comparison
MAIN = ROOT / 'runs/experiments/qoi_boundary_contrast'
ADJOINT = ROOT / 'runs/experiments/qoi_directional_factorial_v2'
LABELS = {'OSEM': 'OSEM', 'A': 'A', 'B': 'B', 'C': 'C', 'D': 'D'}
SUBJECT_LABELS = {'subject18': 'Subject A', 'subject51': 'Subject B'}
COLORS = dict(zip(LABELS, ['gray', '#377eb8', '#ff7f00', '#4daf4a', '#984ea3']))


def main_tables(out):
    seeds = pd.read_csv(MAIN / 'comparison/summary_by_seed.csv')
    assert len(seeds) == 8
    pooled = pd.read_csv(MAIN / 'comparison/summary.csv')
    source = MAIN / 'evaluation_A_seed2027'
    q = pd.read_csv(source / 'repeat_metrics.csv')
    im = pd.read_csv(source / 'image_metrics.csv')
    assert len(q) == 4800 and len(im) == 960
    osem = dict(method='OSEM', qoi_abs_error=q.osem_qoi_abs_error.mean(),
                full_mae=im.osem_full_mae.mean(), brain_mae=im.osem_mae.mean(),
                brain_ssim=im.osem_ssim.mean(), full_ssim=im.osem_full_ssim.mean())
    # Complete missing OSEM lesion/boundary comparisons on the exact repeat0 cohort.
    cfg = json.loads((MAIN / 'protocol.json').read_text())
    data_root = Path(cfg['validation_data_root'])
    osem_structure = []
    for item in im.itertuples(index=False):
        case = Path(item.case_path)
        with np.load(source / 'posterior_images' / case / 'count20_repeat_000.npz') as f:
            gt, image = f['ground_truth'].astype(float), f['osem_activity'].astype(float)
            mask, brain = f['target_roi'].astype(float), f['brain_mask'].astype(bool)
        with np.load(data_root / case.parent / (case.name+'_phantom.npz')) as f:
            labels = f['tissue_labels']
        pairs = boundary_pairs(labels)
        stats = assess(image, gt, labels, brain, pairs, paired_contrast(gt, pairs))
        stats.update(case_path=str(case), condition=case.name,
                     target_voxel_mae=float((np.abs(image-gt)*mask).sum()/mask.sum()))
        osem_structure.append(stats)
    os = pd.DataFrame(osem_structure)
    assert len(os) == 960 and (os.condition != 'normal_matched').sum() == 720
    os.to_csv(out / 'main_osem_structure_observations.csv', index=False)
    for field in ['boundary_mae', 'boundary_gradient_mae', 'adjacent_contrast_ratio', 'adjacent_contrast_mae']:
        osem[field] = os[field].mean()
    osem['lesion_voxel_mae'] = os.loc[os.condition != 'normal_matched', 'target_voxel_mae'].mean()
    table = pd.concat([pd.DataFrame([osem]), pooled], ignore_index=True)
    table.to_csv(out / 'main_summary.csv', index=False)
    seeds.to_csv(out / 'main_by_seed.csv', index=False)
    regional = pd.read_csv(MAIN / 'comparison/regional_by_subject_condition.csv')
    for dims, name in [(['method', 'condition'], 'main_by_condition.csv'),
                       (['method', 'subject'], 'main_by_subject.csv')]:
        fields = ['qoi_abs_error', 'qoi_crps', 'target_abs_error', 'reference_abs_error']
        regional.groupby(dims)[fields].mean().to_csv(out / name)
    # Paired by the same cached observation; no independent-patient claims.
    oq = q.groupby(['subject_id', 'case']).osem_qoi_abs_error.mean().reset_index()
    oq = oq.rename(columns={'subject_id': 'subject', 'case': 'condition', 'osem_qoi_abs_error': 'qoi_abs_error'})
    oq['method'] = 'OSEM'
    strata = pd.concat([regional.groupby(['method', 'subject', 'condition']).qoi_abs_error.mean().reset_index(), oq])
    strata.to_csv(out / 'main_qoi_strata.csv', index=False)
    adj = pd.read_csv(ADJOINT / 'factorial_overall_summary.csv')
    adj.to_csv(out / 'adjoint_summary.csv', index=False)
    adj_seed = pd.read_csv(ADJOINT / 'factorial_summary.csv')
    assert len(adj_seed) == 10
    adj_seed.to_csv(out / 'adjoint_by_seed.csv', index=False)
    return table, seeds, strata, adj, adj_seed


def plot_main(table, seeds, strata, out):
    fields = [('qoi_abs_error', 'Activity ratio MAE'), ('full_mae', 'Full-image MAE'),
              ('brain_ssim', 'Brain SSIM (higher is better)'), ('boundary_mae', 'GM/WM boundary MAE'),
              ('lesion_voxel_mae', 'Lesion voxel MAE'), ('expected_deviance', 'Expected sinogram deviance')]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout='constrained')
    table = table.set_index('method').reindex(LABELS)
    for ax, (field, title) in zip(axes.flat, fields):
        ax.bar(range(5), table[field], color=[COLORS[k] for k in LABELS], alpha=.75)
        for k, method in enumerate(LABELS):
            if method != 'OSEM':
                for marker, seed in zip(['o', 's'], [2027, 2028]):
                    value = seeds[(seeds.method == method) & (seeds.seed == seed)][field].iloc[0]
                    ax.scatter(k, value, marker=marker, s=26, color='black', zorder=3)
        ax.set(xticks=range(5), xticklabels=LABELS.values(), title=title)
        ax.tick_params(axis='x', labelsize=8, rotation=15)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('MAIN: validation 960 cases / two subjects; dots = training seeds\nImage/physics: mean16, repeat0; ratio: 5 observations x 16 draws. Missing OSEM bars = not summarized.')
    fig.savefig(out / 'main_overview.png', dpi=160)
    plt.close(fig)
    conditions = ['normal_matched', 'lesion_0.5x_wm', 'lesion_1x_wm', 'lesion_1.5x_wm']
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout='constrained', sharey=True)
    for ax, subject in zip(axes, sorted(strata.subject.unique())):
        for method in LABELS:
            frame = strata[(strata.method == method) & (strata.subject == subject)].set_index('condition')
            ax.plot(range(4), frame.reindex(conditions).qoi_abs_error, marker='o', label=LABELS[method], color=COLORS[method],linewidth=2,markersize=6)
        ax.set(xticks=range(4), xticklabels=['Normal', '+0.5 WM', '+1.0 WM', '+1.5 WM'],
               title=subject, ylabel='Activity ratio MAE')
        ax.set_title(SUBJECT_LABELS.get(subject,subject),fontsize=19,fontweight='normal')
        ax.set_ylabel('Activity ratio MAE',fontsize=16)
        ax.tick_params(axis='both',labelsize=14)
        ax.grid(alpha=.2)
    axes[1].legend(fontsize=14)
    fig.suptitle('MAIN: mean ratio error by subject and lesion increment; 5 observations; two-seed means')
    fig.savefig(out / 'main_qoi_by_condition_subject.png', dpi=160)
    plt.close(fig)


def plot_adjoint(summary, by_seed, out):
    order = ['baseline', 'static', 'gt_adjoint', 'teacher_static', 'adjoint']
    labels = ['CFM', 'GT static', 'GT adjoint', 'Teacher static', 'Teacher adjoint']
    fields = [('mean_qoi_abs_error', 'Activity ratio MAE'), ('mean_qoi_crps', 'Activity ratio CRPS'),
              ('mean_image_full_mae', 'Full-image MAE'), ('expected_deviance', 'Expected sinogram deviance')]
    physics = pd.read_csv(ADJOINT / 'factorial_physics_summary.csv')
    by_seed = by_seed.merge(physics[['method', 'seed', 'expected_deviance']], on=['method', 'seed'], validate='one_to_one')
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout='constrained')
    for ax, (field, title) in zip(axes.flat, fields):
        values = summary.set_index('method').reindex(order)[field]
        ax.bar(range(5), values, color=['#377eb8', '#4daf4a', '#984ea3', '#a6d854', '#e78ac3'], alpha=.75)
        for seed, marker in zip([2027, 2028], ['o', 's']):
            frame = by_seed[by_seed.seed == seed].set_index('method').reindex(order)
            ax.scatter(range(5), frame[field], color='black', marker=marker, s=25, label=str(seed))
        ax.set(xticks=range(5), xticklabels=labels, title=title)
        ax.tick_params(axis='x', labelsize=8, rotation=10)
        ax.grid(axis='y', alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('ADJOINT factorial: validation 48 cases / two subjects / 30 epochs\nSeparate protocol from MAIN; image/physics = repeat0 mean16')
    fig.savefig(out / 'adjoint_overview.png', dpi=160)
    plt.close(fig)


def make_montages(out):
    selections = []
    for seed in [2027, 2028]:
        folder = MAIN / f'evaluation_A_seed{seed}/posterior_images'
        for subject in ['subject18', 'subject51']:
            # Resolve by anatomical z coordinate, without looking at model scores.
            available = sorted({p.parent.parent.parent.name for p in folder.glob(f'{subject}/z*/pattern00/normal_matched/*repeat_000.npz')})
            assert len(available) == 60
            chosen = [min(available, key=lambda z: abs(int(z[1:]) - desired)) for desired in [25, 84, 131]]
            arrays = []
            for z in chosen:
                for condition in ['normal_matched', 'lesion_1.5x_wm']:
                    case = Path(subject) / z / 'pattern00' / condition
                    data = []
                    for method in 'ABCD':
                        with np.load(MAIN / f'evaluation_{method}_seed{seed}/posterior_images' / case / 'count20_repeat_000.npz') as f:
                            data.append({k: f[k].copy() for k in ['ground_truth', 'osem_activity', 'posterior_mean', 'posterior_samples_preview', 'target_roi']})
                    assert all(np.array_equal(data[0]['ground_truth'], a['ground_truth']) for a in data)
                    arrays.append((case, data))
                    selections.append(dict(seed=seed, subject=subject, case=str(case), rule='Nearest available z to 25/84/131, pattern00, normal and +1.5WM; no score selection'))
            for kind in ['mean16', 'draw0']:
                fig, axes = plt.subplots(6, 6, figsize=(13, 13.5), layout='constrained')
                for row, (case, data) in enumerate(arrays):
                    gt, mask = data[0]['ground_truth'], data[0]['target_roi']
                    images = [gt, data[0]['osem_activity']] + [a['posterior_mean'] if kind == 'mean16' else a['posterior_samples_preview'][0] for a in data]
                    for col, (name, image) in enumerate(zip(['GT', 'OSEM', 'A', 'B', 'C', 'D'], images)):
                        ax = axes[row, col]
                        ax.imshow(image, cmap='gray', vmin=0, vmax=4, interpolation='nearest')
                        ax.contour(mask, levels=[.5], colors='cyan', linewidths=.45)
                        if row == 0:
                            ax.set_title(name, fontsize=18)
                        ax.set_xticks([]);ax.set_yticks([])
                        for spine in ax.spines.values():spine.set_visible(False)
                        if col == 0:ax.set_ylabel(f'{case.parts[1]}\n'+('Normal' if case.name == 'normal_matched' else '+1.5 WM'), fontsize=15,labelpad=14)
                fig.suptitle(f'MAIN {SUBJECT_LABELS[subject]} seed{seed}: {kind}; fixed activity scale 0-4\nRepeat0; cyan = GT target for display only; OSEM/GT are single images')
                fig.savefig(out / f'main_{subject}_seed{seed}_{kind}.png', dpi=140)
                plt.close(fig)
    pd.DataFrame(selections).to_csv(out / 'visualization_cases.csv', index=False)


def make_lesion_figures():
    """Redraw the existing fixed examples without recomputing any metrics."""
    case=Path('subject18/z084/pattern00/lesion_1.5x_wm/count20_repeat_000.npz')
    for seed in [2027,2028]:
        arrays=[]
        for method in 'ABCD':
            with np.load(MAIN/f'evaluation_{method}_seed{seed}/posterior_images'/case) as f:
                arrays.append({k:f[k].copy() for k in ['ground_truth','osem_activity','posterior_mean','target_roi']})
        images=[arrays[0]['ground_truth'],arrays[0]['osem_activity']]+[a['posterior_mean'] for a in arrays]
        save_reconstruction_comparison(images,['GT','OSEM','A','B','C','D'],arrays[0]['target_roi'],
            MAIN/f'comparison/lesion_seed{seed}.png',f'Validation: Subject A, z084, pattern00, +1.5 WM; seed{seed}; mean of 16 draws')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/comparisons/main_and_adjoint_summary')
    parser.add_argument('--figures-only',action='store_true',help='Read cached summary CSVs; do not recompute or write metrics')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        tables=(pd.read_csv(args.out/'main_summary.csv'),pd.read_csv(args.out/'main_by_seed.csv'),
                pd.read_csv(args.out/'main_qoi_strata.csv'),pd.read_csv(args.out/'adjoint_summary.csv'),
                pd.read_csv(args.out/'adjoint_by_seed.csv'))
    else:tables = main_tables(args.out)
    plot_main(*tables[:3], args.out)
    plot_adjoint(*tables[3:], args.out)
    make_montages(args.out)
    make_lesion_figures()
    (args.out / 'report.json').write_text(json.dumps(dict(status='complete', inference_run=False,
        main_source=str(MAIN), adjoint_source=str(ADJOINT), test_used=False,
        main_cases=960, adjoint_cases=48, subjects=2, seeds=[2027,2028],
        figure_rule='Shared scale, nearest fixed anatomical slices, fixed draw0, no candidate-score selection',
        warning='Do not pool main and adjoint protocols or interpret repeated conditions as independent subjects.'), indent=2)+'\n')
    print(f'Saved {len(list(args.out.glob("*.png")))} figures and summary tables to {args.out}')


if __name__ == '__main__':
    main()
