"""Build held-out test60 and evaluate frozen validation-selected checkpoints.

Runs one worker on each physical GPU0/3. Main and adjoint groups stay separate.
No training or model selection is performed. --launch detaches the controller.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.diagnostics.analyze_tissue_boundaries import assess, boundary_pairs, paired_contrast

DATA = ROOT / 'data/processed/brainweb_pet2d_test60_torchradon128_count20'
OUT = ROOT / 'runs/experiments/frozen_test60'
SOURCES = {'main': ROOT/'runs/experiments/qoi_boundary_contrast',
           'adjoint': ROOT/'runs/experiments/qoi_directional_factorial_v2'}
METHODS = {'main': ['A', 'C', 'B', 'D'],
           'adjoint': ['baseline', 'static', 'gt_adjoint', 'teacher_static', 'adjoint']}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj, indent=2, default=str)+'\n')
    temporary.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024*1024), b''): digest.update(chunk)
    return digest.hexdigest()


def prepare(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root/'protocol.json'
    if path.exists():
        cfg = json.loads(path.read_text())
        assert all(sha(p) == h for p, h in cfg['checkpoint_sha256'].items())
        return cfg
    split = json.loads((DATA.parent/'brainweb_pet2d_torchradon128_count20_split1622_lesion12mm/model_split_manifest.json').read_text())
    subjects = split['subject_ids_by_split']
    assert subjects['test'] == ['subject43', 'subject50']
    assert set(subjects['test']).isdisjoint(subjects['train']+subjects['validation'])
    checkpoints = {group: {f'{method}_seed{seed}': str(SOURCES[group]/f'{method}_seed{seed}/best.pt')
                           for seed in [2027, 2028] for method in METHODS[group]} for group in METHODS}
    hashes = {p: sha(p) for group in checkpoints.values() for p in group.values()}
    cfg = dict(status='frozen_before_test_evaluation', frozen_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               split='test', test_subjects=subjects['test'], data_root=str(DATA), cases=960,
               slices_per_subject=60, patterns=2, activity_conditions=4, count_fraction=.2,
               seeds=[2027,2028], max_repeats=5, samples_per_observation=16, image_repeats=1,
               ode_steps=16, readout='pixel', evaluation_seed=7813, inference_batch_size=32,
               physical_gpus=[0,3], max_concurrency=2, checkpoints=checkpoints, checkpoint_sha256=hashes,
               checkpoint_selection='Existing minimum unweighted validation FM MSE, no new selection',
               main_training_epochs=20, adjoint_training_epochs=30,
               limits=['Only two independent test subjects', 'Slice/lesion/noise/seed repetitions are not patients',
                       'Main/adjoint have different training budgets and validation selection sets',
                       'No parameter or evaluation-setting tuning based on test scores'])
    write(path, cfg)
    return cfg


def verify_data(root, cfg):
    split = json.loads((DATA/'model_split_manifest.json').read_text())
    manifest = json.loads((DATA/'dataset_manifest.json').read_text())
    assert set(split['subject_ids_by_split']) == {'test'}
    assert split['subject_ids_by_split']['test'] == cfg['test_subjects']
    records = manifest['samples']
    assert len(records) == 960
    assert set(r['subject_id'] for r in records) == set(cfg['test_subjects'])
    assert len({(r['subject_id'], r['z']) for r in records}) == 120
    assert sum(r['preserved_original'] for r in records) == 48
    assert set(cfg['test_subjects']).isdisjoint(split['reserved_train_subjects']+split['reserved_validation_subjects'])
    source = Path(manifest['source'])
    copied_files = 0
    for record in records:
        folder = Path(record['folder']); rel = folder.relative_to(DATA)
        phantom = folder.parent/(folder.name+'_phantom.npz')
        if record['preserved_original']:
            for target, original in [(phantom, source/rel.parent/phantom.name),
                                     (folder/'metadata.json', source/rel/'metadata.json'),
                                     (folder/'count20_counts.npz', source/rel/'count20_counts.npz'),
                                     (DATA/'repeated_poisson_test'/rel/'count20_repeats.npz', source/'repeated_poisson_test'/rel/'count20_repeats.npz')]:
                assert sha(target) == sha(original)
                assert not target.is_symlink() and target.stat().st_ino != original.stat().st_ino
                copied_files += 1
        else:
            with np.load(phantom) as f:
                assert f['activity'].shape == (128,128)
                assert np.isfinite(f['activity']).all()
                assert f['target_roi'].sum() > 0 and f['reference_roi'].sum() > 0
            with np.load(DATA/'repeated_poisson_test'/rel/'count20_repeats.npz') as f:
                assert f['observed_sinograms'].shape == (100,90,128)
    assert not any(p.is_symlink() for p in DATA.rglob('*'))
    assets = [DATA/'dataset_manifest.json', DATA/'model_split_manifest.json', DATA/'projection_matrix.pt', DATA/'count_calibration.json']
    write(root/'data_integrity.json', dict(status='passed', cases=960, independent_subjects=2,
          test_subjects=cfg['test_subjects'], original_cases_byte_identical=48, copied_files_verified=copied_files,
          all_new_phantom_shapes_and_repeat_shapes_checked=True, symlinks=False,
          source_asset_sha256={str(p):sha(p) for p in assets}))


def evaluation_complete(path, checkpoint):
    if not path.exists(): return False
    if not (path/'evaluation_config.json').exists():
        raise RuntimeError(f'Incomplete evaluation directory: {path}; preserve it and inspect its log before retrying')
    cfg = json.loads((path/'evaluation_config.json').read_text())
    assert cfg['split'] == 'test' and cfg['samples_per_observation'] == 16 and cfg['ode_steps'] == 16
    assert Path(cfg['checkpoint']).resolve() == Path(checkpoint).resolve()
    assert len(pd.read_csv(path/'repeat_metrics.csv')) == 4800
    assert len(pd.read_csv(path/'image_metrics.csv')) == 960
    assert len(pd.read_csv(path/'sample_image_metrics.csv')) == 15360
    return True


def evaluate_group(root, cfg, group):
    tasks = list(cfg['checkpoints'][group].items()); running = []
    dest = root/group; (dest/'logs').mkdir(parents=True, exist_ok=True)
    try:
        while tasks or running:
            free = [g for g in [0,3] if g not in {item[3] for item in running}]
            while tasks and free:
                key, checkpoint = tasks.pop(0); path = dest/('evaluation_'+key)
                if evaluation_complete(path, checkpoint): continue
                gpu = free.pop(0)
                log = (dest/'logs'/(key+'.log')).open('w')
                cmd = [sys.executable, str(ROOT/'scripts/evaluation/evaluate_cfm_posterior.py'),
                       '--checkpoint', checkpoint, '--data-root', str(DATA), '--split', 'test',
                       '--max-repeats', '5', '--samples-per-observation', '16', '--image-repeats', '1',
                       '--ode-steps', '16', '--inference-batch-size', '32', '--readout', 'pixel',
                       '--save-images', '--seed', '7813', '--out-dir', str(path)]
                process = subprocess.Popen(cmd, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=log, stderr=subprocess.STDOUT)
                running.append((process, log, key, gpu))
                print(f'Started TEST {group}/{key} on physical GPU{gpu}', flush=True)
            for process, log, key, gpu in running[:]:
                if process.poll() is not None:
                    log.close(); running.remove((process, log, key, gpu))
                    if process.returncode: raise RuntimeError(f'Test evaluation failed: {group}/{key}; see {dest}/logs')
                    print(f'Finished TEST {group}/{key}', flush=True)
            write(root/'status.json', dict(status='evaluating', group=group, remaining=len(tasks),
                  active=[dict(key=k, gpu=g, pid=p.pid) for p,_,k,g in running]))
            if running: time.sleep(5)
    finally:
        for process, log, _, _ in running:
            if process.poll() is None: process.terminate()
            log.close()
    subprocess.run([sys.executable, str(ROOT/'scripts/diagnostics/analyze_qoi_directional_factorial_physics.py'),
                    '--root', str(dest), '--split', 'test', '--methods', *METHODS[group]],
                   cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'), check=True)
    summarize_group(root, cfg, group)


def summarize_group(root, cfg, group):
    dest = root/group; out = dest/'comparison'; out.mkdir(exist_ok=True)
    reference = None; rows = []; strata = []; structure = []; osem_rows = []
    for seed in [2027,2028]:
        for method in METHODS[group]:
            path = dest/f'evaluation_{method}_seed{seed}'
            q = pd.read_csv(path/'repeat_metrics.csv'); im = pd.read_csv(path/'image_metrics.csv'); draw = pd.read_csv(path/'sample_image_metrics.csv')
            assert len(q)==4800 and len(im)==960 and len(draw)==15360
            keys=q[['case_path','count_level','repeat_index']]
            if reference is None: reference=keys
            else: assert reference.equals(keys), 'Evaluation cases/observations are not paired'
            columns=['qoi_abs_error','qoi_crps','target_abs_error','reference_abs_error','qoi_coverage90','qoi_width90']
            row=dict(seed=seed,method=method,**q[columns].mean().to_dict(),full_mae=im.full_mae.mean(),brain_mae=im.mae.mean(),
                     brain_ssim=im.ssim.mean(),full_ssim=im.full_ssim.mean(),draw_brain_mae=draw.mae.mean(),draw_full_mae=draw.full_mae.mean())
            for field in ['subject_id','case']:
                for value, part in q.groupby(field): strata.append(dict(seed=seed,method=method,scope=field,value=value,**part[columns].mean().to_dict()))
            current=[]
            for item in im.itertuples(index=False):
                rel=Path(item.case_path)
                with np.load(path/'posterior_images'/rel/'count20_repeat_000.npz') as f:
                    gt=f['ground_truth'].astype(float); image=f['posterior_mean'].astype(float)
                    brain=f['brain_mask'].astype(bool); target=f['target_roi'].astype(float); osem=f['osem_activity'].astype(float)
                with np.load(DATA/rel.parent/(rel.name+'_phantom.npz')) as f: labels=f['tissue_labels']
                pairs=boundary_pairs(labels); tc=paired_contrast(gt,pairs)
                stats=assess(image,gt,labels,brain,pairs,tc)
                stats.update(seed=seed,method=method,case_path=str(rel),condition=rel.name,
                             target_voxel_mae=float((np.abs(image-gt)*target).sum()/target.sum()))
                current.append(stats); structure.append(stats)
                if seed==2027 and method==METHODS[group][0]:
                    oscore=assess(osem,gt,labels,brain,pairs,tc)
                    oscore.update(case_path=str(rel),condition=rel.name,target_voxel_mae=float((np.abs(osem-gt)*target).sum()/target.sum()))
                    osem_rows.append(oscore)
            st=pd.DataFrame(current)
            for field in ['boundary_mae','boundary_gradient_mae','adjacent_contrast_ratio','adjacent_contrast_mae']:row[field]=st[field].mean()
            row['lesion_voxel_mae']=st.loc[st.condition!='normal_matched','target_voxel_mae'].mean()
            rows.append(row)
    summary=pd.DataFrame(rows).merge(pd.read_csv(dest/'factorial_physics_summary.csv')[['seed','method','far_background_activity','expected_deviance','observed_deviance']],on=['seed','method'],validate='one_to_one')
    summary.to_csv(out/'summary_by_seed.csv',index=False)
    mean=summary.groupby('method').mean(numeric_only=True).drop(columns='seed').reset_index()
    pd.DataFrame(strata).to_csv(out/'stratified_metrics.csv',index=False)
    pd.DataFrame(structure).to_csv(out/'structure_observations.csv',index=False)
    oscore=pd.DataFrame(osem_rows);oscore.to_csv(out/'osem_structure_observations.csv',index=False)
    first=dest/f'evaluation_{METHODS[group][0]}_seed2027'
    oq=pd.read_csv(first/'repeat_metrics.csv'); oi=pd.read_csv(first/'image_metrics.csv')
    orow=dict(method='OSEM10',qoi_abs_error=oq.osem_qoi_abs_error.mean(),full_mae=oi.osem_full_mae.mean(),
              brain_mae=oi.osem_mae.mean(),brain_ssim=oi.osem_ssim.mean(),full_ssim=oi.osem_full_ssim.mean(),
              boundary_mae=oscore.boundary_mae.mean(),adjacent_contrast_ratio=oscore.adjacent_contrast_ratio.mean(),
              lesion_voxel_mae=oscore.loc[oscore.condition!='normal_matched','target_voxel_mae'].mean())
    mean=pd.concat([pd.DataFrame([orow]),mean],ignore_index=True)
    mean.to_csv(out/'summary.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained')
    for ax,field in zip(axes.flat,['qoi_abs_error','qoi_crps','full_mae','brain_ssim','lesion_voxel_mae','expected_deviance']):
        ax.bar(mean.method,mean[field],alpha=.7)
        for seed,marker in zip([2027,2028],['o','s']):
            part=summary[summary.seed==seed].set_index('method').reindex(mean.method)
            ax.scatter(range(len(mean)),part[field],color='black',marker=marker,s=22)
        ax.set_title(field);ax.tick_params(axis='x',rotation=30,labelsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle(f'HELD-OUT TEST: {group}; two subjects / 960 cases / frozen validation-selected checkpoints\nRatio: 5 observations x 16 draws; image/physics: repeat0 mean16; missing OSEM bars = not computed')
    fig.savefig(out/'method_comparison.png',dpi=160);plt.close(fig)
    # Fixed middle slice closest to native z84; no score-based selection.
    base=dest/f'evaluation_{METHODS[group][0]}_seed2027/posterior_images'
    for subject in cfg['test_subjects']:
        available=sorted(base.glob(f'{subject}/z*/pattern00/lesion_1.5x_wm/*repeat_000.npz'))
        selected=min(available,key=lambda p:abs(int(p.parent.parent.parent.name[1:])-84))
        rel=selected.relative_to(base); arrays=[]
        for method in METHODS[group]:
            with np.load(dest/f'evaluation_{method}_seed2027/posterior_images'/rel) as f:arrays.append({k:f[k].copy() for k in ['ground_truth','osem_activity','posterior_mean','posterior_samples_preview','target_roi']})
        gt=arrays[0]['ground_truth']; mask=arrays[0]['target_roi']; ys,xs=np.where(mask>0)
        crop=np.s_[max(0,ys.min()-10):min(128,ys.max()+11),max(0,xs.min()-10):min(128,xs.max()+11)]
        for kind in ['mean16','draw0']:
            images=[gt,arrays[0]['osem_activity']]+[a['posterior_mean'] if kind=='mean16' else a['posterior_samples_preview'][0] for a in arrays]
            fig,axes=plt.subplots(3,len(images),figsize=(3*len(images),8),layout='constrained')
            for j,(label,image) in enumerate(zip(['GT','OSEM10']+METHODS[group],images)):
                axes[0,j].imshow(image,vmin=0,vmax=4,cmap='gray',interpolation='nearest');axes[0,j].set_title(label)
                axes[1,j].imshow(image[crop],vmin=0,vmax=4,cmap='gray',interpolation='nearest');axes[1,j].contour(mask[crop],levels=[.5],colors='cyan',linewidths=.7)
                axes[2,j].imshow((image-gt)[crop],vmin=-1.5,vmax=1.5,cmap='coolwarm',interpolation='nearest')
            for ax in axes.flat:ax.axis('off')
            fig.suptitle(f'HELD-OUT TEST {group}: {subject}; {rel.parent}; seed2027; {kind}; shared scales')
            fig.savefig(out/f'{subject}_{kind}.png',dpi=145);plt.close(fig)
    write(dest/'result_analysis.json',dict(status='complete',split='test',cases=960,subjects=cfg['test_subjects'],
          methods=METHODS[group],seeds=[2027,2028],checkpoints_frozen=True,training_run=False,
          evaluation_settings_unchanged=True,mean_image_draws=16,noise_repeats=5,test_tuning=False))
    print(f'TEST {group} summary:\n'+mean.to_string(index=False),flush=True)


def write_report(root, cfg):
    lines=['# Held-out test 결과\n', '기존 validation 기준 best와 평가 설정을 고정한 평가다. Test를 이용한 재학습·선택은 하지 않았다. 독립 피험자는 subject43/50 두 명이다.\n',
           '각 모델960case×5관측×16draw, Euler16. 영상/physics는repeat0의mean16이며 개별draw 지표는16개 전체다. Main20epoch와 adjoint30epoch를 별도 표로 유지한다.\n']
    fields=['qoi_abs_error','qoi_crps','full_mae','brain_mae','brain_ssim','lesion_voxel_mae','boundary_mae','expected_deviance','qoi_coverage90']
    for group in METHODS:
        lines.extend([f'## {group}\n','|Method|'+'|'.join(fields)+'|','|---|'+'|'.join(['---:']*len(fields))+'|'])
        for row in pd.read_csv(root/group/'comparison/summary.csv').to_dict('records'):
            lines.append('|'+str(row['method'])+'|'+'|'.join('—' if pd.isna(row.get(k,np.nan)) else f'{row[k]:.5f}' for k in fields)+'|')
        rel=(root/group/'comparison').relative_to(ROOT)
        lines.extend(['',f'- [지표 그림](../{rel}/method_comparison.png)',f'- [전체 CSV](../{rel}/summary.csv)',f'- [Seed별 CSV](../{rel}/summary_by_seed.csv)',
                      f'- [subject43 평균/확대/오차](../{rel}/subject43_mean16.png)',f'- [subject50 평균/확대/오차](../{rel}/subject50_mean16.png)',
                      f'- [subject43 개별draw0](../{rel}/subject43_draw0.png)',f'- [subject50 개별draw0](../{rel}/subject50_draw0.png)',''])
    lines.extend(['## 범위','동일 test 집합으로 평가했지만 두 모델군의 학습 예산과 validation 선택 집합은 다르다. 반복 slice·병변·관측·seed는 독립 환자가 아니다. 낮은 coverage에서는 정확한 posterior를 주장하지 않는다.',
                  '',f'- [사전 고정 protocol](../{root.relative_to(ROOT)}/protocol.json)',f'- [데이터 무결성](../{root.relative_to(ROOT)}/data_integrity.json)'])
    (ROOT/'docs/test_results.md').write_text('\n'.join(lines)+'\n')


def run(root):
    cfg=prepare(root)
    try:
        state=DATA/'build_status.json'
        if not state.exists() or json.loads(state.read_text()).get('status')!='complete':
            write(root/'status.json',dict(status='building_test_data',pid=os.getpid()))
            subprocess.run([sys.executable,str(ROOT/'scripts/data/expand_brainweb_validation.py'),'--split','test','--out',str(DATA)],
                           cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),check=True)
        verify_data(root,cfg)
        for group in METHODS:
            evaluate_group(root,cfg,group)
        assert all(sha(p)==h for p,h in cfg['checkpoint_sha256'].items())
        integrity=json.loads((root/'data_integrity.json').read_text())
        assert all(sha(p)==h for p,h in integrity['source_asset_sha256'].items())
        write_report(root,cfg)
        write(root/'status.json',dict(status='complete',test_used=True,checkpoints_unchanged=True,data_assets_unchanged=True,
              report=str(ROOT/'docs/test_results.md'),models=18))
    except BaseException as exc:
        write(root/'status.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc()))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=OUT)
    p.add_argument('--launch',action='store_true');p.add_argument('--prepare-only',action='store_true');args=p.parse_args()
    root=args.root.resolve()
    if args.prepare_only:prepare(root);print(root/'protocol.json');return
    if args.launch:
        prepare(root)
        pidfile=root/'controller.json'
        if pidfile.exists():
            pid=json.loads(pidfile.read_text())['pid']
            if Path(f'/proc/{pid}').exists():raise RuntimeError(f'Test controller already exists: {pid}')
        logpath=ROOT/'runs/logs/frozen_test60.log';logpath.parent.mkdir(exist_ok=True)
        with logpath.open('a') as log:
            process=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--root',str(root)],cwd=ROOT,
                  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1'),
                  stdout=log,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
        write(pidfile,dict(pid=process.pid,log=str(logpath)));print(f'Launched test controller PID{process.pid}; {logpath}')
    else:run(root)


if __name__=='__main__':main()
