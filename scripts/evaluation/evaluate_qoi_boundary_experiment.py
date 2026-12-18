"""Evaluate the main A-D quantitative/boundary study on validation, GPU0/3."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.diagnostics.analyze_tissue_boundaries import boundary_pairs,paired_contrast,assess
from scripts.evaluation.comparison_figures import save_reconstruction_comparison


def summarize(root):
    cfg=json.loads((root/'protocol.json').read_text());data=Path(cfg.get('validation_data_root',cfg['data_root']));out=root/'comparison';out.mkdir(exist_ok=True)
    boundary_family=cfg.get('metric_family')=='qoi_boundary'
    count=cfg.get('validation_cases',48)
    rows=[];regional=[];structure=[];keys=None
    for seed in cfg['seeds']:
        for mode in ['A','B','C','D']:
            path=root/f'evaluation_{mode}_seed{seed}'
            q=pd.read_csv(path/'repeat_metrics.csv');im=pd.read_csv(path/'image_metrics.csv');draw=pd.read_csv(path/'sample_image_metrics.csv')
            actual=q[['case_path','count_level','repeat_index']]
            if keys is None:keys=actual
            else:assert keys.equals(actual),'Evaluation observations are not paired'
            assert len(q)==count*5 and len(im)==count and len(draw)==count*16
            meta=dict(seed=seed,method=mode)
            row=dict(**meta,**q[['qoi_abs_error','qoi_crps','target_abs_error','reference_abs_error','qoi_coverage90','qoi_width90']].mean().to_dict(),
                     full_mae=im.full_mae.mean(),brain_mae=im.mae.mean(),full_ssim=im.full_ssim.mean(),brain_ssim=im.ssim.mean(),
                     draw_full_mae=draw.full_mae.mean(),draw_brain_mae=draw.mae.mean())
            for (subject,condition),f in q.groupby(['subject_id','case']):
                regional.append(dict(**meta,subject=subject,condition=condition,**f[['qoi_abs_error','qoi_crps','target_abs_error','reference_abs_error']].mean().to_dict()))
            for f in sorted((path/'posterior_images').rglob('*repeat_000.npz')):
                case=f.relative_to(path/'posterior_images').parent
                with np.load(f) as a:truth=a['ground_truth'].astype(float);x=a['posterior_mean'].astype(float);mask=a['target_roi'];brain=a['brain_mask'].astype(bool);samples=a['posterior_samples_preview'].astype(float)
                with np.load(data/case.parent/(case.name+'_phantom.npz')) as a:labels=a['tissue_labels']
                pairs=boundary_pairs(labels);tc=paired_contrast(truth,pairs)
                stats=assess(x,truth,labels,brain,pairs,tc)
                if boundary_family and case.name=='normal_matched':
                    from scripts.diagnostics.diagnose_static_structure import make_probes,sample_profiles,profile_metrics
                    centers,normals=make_probes(truth,labels,binary_dilation(mask>0,iterations=4))
                    pm=profile_metrics(sample_profiles(truth,centers,normals),sample_profiles(x,centers,normals))
                    stats['normal_peak_offset']=pm.get('peak_offset_mae_pixels',float('nan'))
                    stats['normal_profile_contrast_recovery']=pm.get('profile_contrast_recovery',float('nan'))
                region_mae=lambda image:float((np.abs(image-truth)*mask).sum()/mask.sum())
                gm=labels==2;wm=labels==3
                stats['gm_wm_contrast_recovery']=(x[gm].mean()-x[wm].mean())/(truth[gm].mean()-truth[wm].mean())
                for kind,image in [('mean16',x)]+[(f'preview_draw{k}',z) for k,z in enumerate(samples)]:
                    item=stats if kind=='mean16' else assess(image,truth,labels,brain,pairs,tc)
                    structure.append(dict(**meta,case=str(case),subject=case.parts[0],condition=case.name,kind=kind,
                                          target_voxel_mae=region_mae(image),**item))
            st=pd.DataFrame(structure);st=st[(st.seed==seed)&(st.method==mode)&(st.kind=='mean16')]
            for col in ['boundary_mae','boundary_gradient_mae','adjacent_contrast_mae','adjacent_contrast_ratio','gm_wm_contrast_recovery']:
                row[col]=st[col].mean()
            row['lesion_voxel_mae']=st[st.condition!='normal_matched'].target_voxel_mae.mean()
            if boundary_family:
                for field in ['normal_peak_offset','normal_profile_contrast_recovery']:row[field]=st[field].mean()
            checkpoint=__import__('torch').load(root/f'{mode}_seed{seed}/best.pt',map_location='cpu',weights_only=False)
            row['best_epoch']=checkpoint['epoch'];rows.append(row)
    summary=pd.DataFrame(rows)
    physics=root/'factorial_physics_summary.csv'
    if physics.exists():
        pf=pd.read_csv(physics)
        summary=summary.merge(pf[['seed','method','far_background_activity','expected_deviance','observed_deviance']],on=['seed','method'],validate='one_to_one')
    summary.to_csv(out/'summary_by_seed.csv',index=False)
    summary.groupby('method').mean(numeric_only=True).drop(columns='seed').to_csv(out/'summary.csv')
    pd.DataFrame(regional).to_csv(out/'regional_by_subject_condition.csv',index=False)
    pd.DataFrame(structure).to_csv(out/'structure_observations.csv',index=False)
    contrasts=[]
    for base,new in [('A','B'),('C','D'),('A','C'),('B','D')]:
        a=summary[summary.method==base].set_index('seed').drop(columns='method');b=summary[summary.method==new].set_index('seed').drop(columns='method')
        delta=b-a
        for seed,r in delta.iterrows():contrasts.append(dict(seed=seed,contrast=f'{new}-{base}',**r.to_dict()))
    pd.DataFrame(contrasts).to_csv(out/'paired_changes.csv',index=False)
    gates=[]
    for seed in cfg['seeds']:
        s=summary[summary.seed==seed].set_index('method');c=s.loc['C'];d=s.loc['D']
        checks=dict(qoi_mae_guard=bool(d.qoi_abs_error<=1.02*c.qoi_abs_error),qoi_crps_guard=bool(d.qoi_crps<=1.02*c.qoi_crps),
                    boundary_improvement=bool(d.boundary_mae<c.boundary_mae),lesion_shape_guard=bool(d.lesion_voxel_mae<=c.lesion_voxel_mae),
                    full_image_guard=bool(d.full_mae<=1.02*c.full_mae))
        if boundary_family:
            checks.update(physics_guard=bool(d.expected_deviance<=1.05*c.expected_deviance),
                          draw_quality_guard=bool(d.draw_brain_mae<=1.02*c.draw_brain_mae),
                          profile_position_guard=bool(d.normal_peak_offset<=1.02*c.normal_peak_offset))
        gates.append(dict(seed=seed,passed=all(checks.values()),checks=checks))
    # Fixed central lesion examples, same display range and target crop.
    import matplotlib.pyplot as plt
    fields=[('qoi_abs_error','Ratio MAE (lower)'),('qoi_crps','Ratio CRPS (lower)'),('lesion_voxel_mae','Lesion voxel MAE (lower)'),
            ('boundary_mae','GM/WM boundary MAE (lower)'),('brain_ssim','Brain SSIM (higher)'),('full_mae','Full-image MAE (lower)')]
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for ax,(field,label) in zip(axes.flat,fields):
        for seed,marker in zip(cfg['seeds'],['o','s']):
            f=summary[summary.seed==seed].set_index('method').reindex(['A','B','C','D'])
            ax.plot(range(4),f[field],marker=marker,label=f'Seed{seed}',alpha=.8)
        mean=summary.groupby('method')[field].mean().reindex(['A','B','C','D'])
        ax.scatter(range(4),mean,color='black',marker='_',s=180,label='Two-seed mean')
        arm_labels=cfg.get('arm_labels',dict(A='baseline',B='boundary',C='qoi',D='joint'))
        ax.set(xticks=range(4),xticklabels=[m+': '+arm_labels[m] for m in ['A','B','C','D']],title=label)
        ax.tick_params(axis='x',labelsize=8);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Validation only: paired A-D comparison, two training seeds / two subjects')
    fig.savefig(out/'method_comparison.png',dpi=160);plt.close(fig)
    for seed in cfg['seeds']:
        case=Path('subject18/z084/pattern00/lesion_1.5x_wm/count20_repeat_000.npz')
        arrays=[]
        for m in ['A','B','C','D']:
            with np.load(root/f'evaluation_{m}_seed{seed}'/'posterior_images'/case) as a:arrays.append({k:a[k].copy() for k in ['ground_truth','posterior_mean','target_roi','osem_activity']})
        gt=arrays[0]['ground_truth'];mask=arrays[0]['target_roi'];ys,xs=np.where(mask>0)
        crop=np.s_[max(0,ys.min()-10):min(128,ys.max()+11),max(0,xs.min()-10):min(128,xs.max()+11)]
        save_reconstruction_comparison([gt,arrays[0]['osem_activity']]+[a['posterior_mean'] for a in arrays],
            ['GT','OSEM','A','B','C','D'],mask,out/f'lesion_seed{seed}.png',
            f'Validation: Subject A, z084, pattern00, +1.5 WM; seed{seed}; mean of 16 draws')
    original=json.loads((root/'source_assets.json').read_text())
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in original.items())
    report=dict(status='complete',test_used=False,physical_gpus=cfg.get('physical_gpus',[0]),inputs_unchanged=True,D_vs_C_prespecified_gate=gates,
                limits=['Only two validation subjects','Mean/structure image scores use repeat0; QoI5repeats',
                        'Boundary draw diagnostics only four saved previews; all16draw image metrics retained',
                        'GT-dependent metric is not a posterior preservation guarantee'],
                interpretation='Promote only if both seeds pass; otherwise inspect paired changes without claiming robust joint improvement')
    (root/'result_analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    print(summary.to_string(index=False),flush=True);print(json.dumps(report),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT/'runs/experiments/qoi_boundary_contrast')
    p.add_argument('--wait-for-training-pid',type=int);p.add_argument('--jobs',type=int,default=2);p.add_argument('--summarize-only',action='store_true')
    p.add_argument('--gpus',nargs='+',type=int,default=[0,3])
    a=p.parse_args();root=a.root
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('GPU0 only')
    if not a.gpus or not set(a.gpus)<=set([0,3]):raise ValueError('Only GPU0/3 are authorized')
    if a.summarize_only:summarize(root);return
    while not (root/'training_report.json').exists():
        if a.wait_for_training_pid and not Path(f'/proc/{a.wait_for_training_pid}').exists():raise RuntimeError('Training exited without a completion report')
        time.sleep(5)
    cfg=json.loads((root/'protocol.json').read_text());tasks=[(s,m) for s in cfg['seeds'] for m in ['A','B','C','D']];running=[]
    while tasks or running:
        free=[gpu for gpu in a.gpus if gpu not in {item[4] for item in running}]
        while tasks and len(running)<a.jobs and free:
            gpu=free.pop(0)
            seed,m=tasks.pop(0);out=root/f'evaluation_{m}_seed{seed}'
            if out.exists():raise FileExistsError(out)
            log=(root/'logs'/f'evaluation_{m}_seed{seed}.log').open('w')
            cmd=[sys.executable,str(ROOT/'scripts/evaluation/evaluate_cfm_posterior.py'),'--checkpoint',str(root/f'{m}_seed{seed}/best.pt'),
                 '--data-root',cfg.get('validation_data_root',cfg['data_root']),'--split','validation','--max-repeats','5','--samples-per-observation','16','--ode-steps','16',
                 '--readout','pixel','--save-images','--seed','7813','--out-dir',str(out)]
            child=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT)
            running.append((child,log,m,seed,gpu));print(f'Evaluation started {m} seed{seed} on physical GPU{gpu}',flush=True)
        for child,log,m,seed,gpu in running[:]:
            code=child.poll()
            if code is not None:
                log.close();running.remove((child,log,m,seed,gpu))
                if code:
                    for c,_,_,_,_ in running:c.terminate()
                    raise RuntimeError(f'Evaluation failed: {m} seed{seed}')
                print(f'Evaluation finished {m} seed{seed}',flush=True)
        if running:time.sleep(5)
    # Existing physics diagnostic already supports arbitrary method names.
    subprocess.run([sys.executable,str(ROOT/'scripts/diagnostics/analyze_qoi_directional_factorial_physics.py'),
                    '--root',str(root),'--methods','A','B','C','D'],cwd=ROOT,check=True)
    summarize(root)


if __name__=='__main__':main()
