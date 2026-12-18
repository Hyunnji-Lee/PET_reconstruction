"""Recompute explicit full-grid image scores from cached NPZ, without sampling.

Historical mean images retain their original ensemble size. Individual scores
use only actually cached draws; partial 4-of-8 caches are labeled as such.
Original CSV/NPZ/checkpoints are preserved; new sidecar CSVs are written.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import distance_transform_edt

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts.evaluation.evaluate_cfm_posterior import scoped_image_metrics,BASE_IMAGE_FIELDS

METADATA=('subject_id','group','case','z','pattern_id','case_path','count_level','repeat_index')


def process_folder(folder):
    folder=Path(folder);config=json.loads((folder/'evaluation_config.json').read_text())
    if config['split']!='validation':raise ValueError('Only existing validation evaluations are included')
    original=pd.read_csv(folder/'image_metrics.csv');images=[];samples=[];max_difference=0.
    for record in original.to_dict('records'):
        relative=Path(record['case_path']);name=f"{record['count_level']}_repeat_{int(record['repeat_index']):03d}.npz"
        with np.load(folder/'posterior_images'/relative/name) as a:
            truth=a['ground_truth'];mean=a['posterior_mean'];mask=a['brain_mask'].astype(bool);draws=a['posterior_samples_preview'];osem=a['osem_activity'] if 'osem_activity' in a else None
        row=dict(record);m=scoped_image_metrics(truth,mean,mask)
        for key,value in m.items():
            if key in BASE_IMAGE_FIELDS and key in record:
                delta=abs(value-record[key]);max_difference=max(max_difference,delta)
                np.testing.assert_allclose(value,record[key],rtol=2e-5,atol=2e-6)
            else:row[key]=value
        row.update(posterior_mean_draw_count=int(config['samples_per_observation']),cached_draw_count=len(draws),cached_draws_complete=len(draws)==config['samples_per_observation'])
        if osem is not None:
            for key,value in scoped_image_metrics(truth,osem,mask).items():
                name='osem_'+key
                if name in record and key in BASE_IMAGE_FIELDS:np.testing.assert_allclose(value,record[name],rtol=2e-5,atol=2e-6)
                else:row[name]=value
        images.append(row)
        for index,draw in enumerate(draws):samples.append(dict(**{key:record[key] for key in METADATA if key in record},draw_index=index,original_draw_count=int(config['samples_per_observation']),cached_draw_count=len(draws),cached_draws_complete=len(draws)==config['samples_per_observation'],**scoped_image_metrics(truth,draw,mask)))
    im=pd.DataFrame(images);dr=pd.DataFrame(samples)
    np.testing.assert_allclose(im.full_mae,im.brain_full_mae_contribution+im.outside_full_mae_contribution,atol=2e-7,rtol=2e-6)
    im.to_csv(folder/'image_metrics_full_fov.csv',index=False);dr.to_csv(folder/'sample_image_metrics_cached_full_fov.csv',index=False)
    parent=folder.relative_to(ROOT/'runs/experiments');fields=['mae','full_mae','rmse','full_rmse','ssim','full_ssim','psnr_db','full_psnr_db','nrmse','full_nrmse','outside_brain_mae','zero_gt_mae','brain_fraction','brain_full_mae_contribution','outside_full_mae_contribution']
    summary=dict(evaluation_dir=str(folder),experiment=parent.parts[0],variant='/'.join(parent.parts[1:]),checkpoint_epoch=config['checkpoint_epoch'],image_transform=config.get('image_transform','log1p'),source_space=config.get('source_space','coordinate'),objective=config.get('objective','cfm'),image_observations=len(im),posterior_mean_draws=int(config['samples_per_observation']),cached_draws_per_image=int(im.cached_draw_count.min()),cached_draws_complete=bool(im.cached_draws_complete.all()),**{field:float(im[field].mean()) for field in fields},cached_draw_brain_mae=float(dr.mae.mean()),cached_draw_full_mae=float(dr.full_mae.mean()),max_legacy_metric_difference=max_difference)
    if 'osem_full_mae' in im:
        summary.update({'osem_'+field:float(im['osem_'+field].mean()) for field in fields})
        summary['osem_brain_mae']=float(im.osem_mae.mean())
    return summary


def cached(folder,relative,level='count20',repeat=0):
    with np.load(folder/'posterior_images'/relative/f'{level}_repeat_{repeat:03d}.npz') as a:return {key:a[key].copy() for key in ['ground_truth','posterior_mean','brain_mask','target_roi','reference_roi','osem_activity']}


def crop_center(mask,side=32,interior=False):
    if not mask.any():return slice(0,side),slice(0,side)
    if interior:
        y,x=np.unravel_index(distance_transform_edt(mask>.5).argmax(),mask.shape)
    else:
        yy,xx=np.where(mask>0);y=int(round((yy.min()+yy.max())/2));x=int(round((xx.min()+xx.max())/2))
    y=max(0,min(int(y)-side//2,mask.shape[0]-side));x=max(0,min(int(x)-side//2,mask.shape[1]-side))
    return slice(y,y+side),slice(x,x+side)


def compare_recent(out,summary):
    old=ROOT/'runs/experiments/activity_state_feedback';new=ROOT/'runs/experiments/qoi_directional'
    paths={'baseline':old/'evaluation_baseline_last','auxiliary':old/'evaluation_auxiliary_last','coupled':old/'evaluation_coupled_last','recomputed':old/'evaluation_recomputed_last','static':new/'evaluation_static_last','adjoint':new/'evaluation_adjoint_last','adjoint_time':new/'evaluation_adjoint_time_last'}
    paths={key:path for key,path in paths.items() if (path/'image_metrics_full_fov.csv').exists()}
    table=[];pairs=[];representatives=[]
    for method,path in paths.items():
        r=summary[summary.evaluation_dir==str(path)].iloc[0].to_dict();r['method']=method;table.append(r)
    if not table:return
    current=pd.DataFrame(table)
    first=current.iloc[0].to_dict()
    for key in list(first):
        if not key.startswith('osem_') and 'osem_'+key in first:first[key]=first['osem_'+key]
    first.update(method='OSEM10',objective='osem_point',checkpoint_epoch=None,image_transform='physical_activity',source_space='none',experiment='osem_reference',variant='OSEM10')
    # OSEM is a deterministic point image; do not carry CFM draw metadata into it.
    first.update(posterior_mean_draws=1,cached_draws_per_image=1,cached_draws_complete=True,cached_draw_brain_mae=first['osem_brain_mae'],cached_draw_full_mae=first['osem_full_mae'])
    pd.DataFrame([first]+table).to_csv(out/'summary_linear_epoch10.csv',index=False)
    base_table=pd.read_csv(paths['baseline']/'image_metrics_full_fov.csv')
    for record in base_table.to_dict('records'):
        rel=Path(record['case_path']);a=cached(paths['baseline'],rel,record['count_level'],int(record['repeat_index']));truth=a['ground_truth'].astype(np.float64);baseline=a['posterior_mean'].astype(np.float64);mask=a['brain_mask'].astype(bool);e0=baseline-truth
        arrays={method:cached(path,rel,record['count_level'],int(record['repeat_index'])) for method,path in paths.items()}
        for method,b in arrays.items():
            estimate=b['posterior_mean'].astype(np.float64);e=estimate-truth
            np.testing.assert_array_equal(truth,b['ground_truth'])
            denom=np.linalg.norm(e0[mask])*np.linalg.norm(e[mask]);corr=float(np.corrcoef(baseline[mask],estimate[mask])[0,1])
            pairs.append(dict(method=method,case_path=str(rel),subject=rel.parts[0],mean_abs_change_full=float(np.abs(estimate-baseline).mean()),mean_abs_change_brain=float(np.abs(estimate-baseline)[mask].mean()),brain_image_pearson=corr,brain_error_cosine=float(np.dot(e0[mask],e[mask])/max(denom,1e-15))))
        if rel.parts[1] in ['z084','z085'] and rel.parts[2]=='pattern00' and rel.name in ['normal_matched','lesion_1.5x_wm']:representatives.append((rel,a,arrays))
    pair=pd.DataFrame(pairs);pair.to_csv(out/'paired_visual_similarity.csv',index=False);pair.groupby('method').mean(numeric_only=True).to_csv(out/'paired_visual_similarity_summary.csv')
    (out/'visual_comparisons').mkdir(exist_ok=True)
    for relative,a,arrays in representatives:
        gt=a['ground_truth'];target=a['target_roi'];ref=a['reference_roi'];tcrop=crop_center(target);rcrop=crop_center(ref,interior=True);base=a['posterior_mean']
        shown=[('GT',gt),('OSEM',a['osem_activity'])]+[(m,b['posterior_mean']) for m,b in arrays.items()]
        fig,axes=plt.subplots(5,len(shown),figsize=(2.8*len(shown),12),squeeze=False,layout='constrained')
        for col,(name,image) in enumerate(shown):
            mt=float((image*target).sum()/target.sum());mr=float((image*ref).sum()/ref.sum())
            for row,view in [(0,(slice(None),slice(None))),(1,tcrop),(2,rcrop)]:
                axes[row,col].imshow(image[view],cmap='gray',vmin=0,vmax=4,interpolation='nearest')
                region=(target if row==1 else ref)[view]
                if row in [1,2] and region.any() and not region.all():axes[row,col].contour(region,levels=[.5],colors=['cyan' if row==1 else 'lime'],linewidths=.5)
            axes[0,col].set_title(f'{name}\nT={mt:.3f}, R={mr:.3f}\nQ(mean image)={mt/mr:.3f}',fontsize=8)
            difference=axes[3,col].imshow((image-base)[tcrop],cmap='RdBu_r',vmin=-.3,vmax=.3,interpolation='nearest')
            error=axes[4,col].imshow(np.abs(image-gt)[tcrop],cmap='magma',vmin=0,vmax=1.5,interpolation='nearest')
            for ax in axes[:,col]:ax.set_xticks([]);ax.set_yticks([])
        for row,label in enumerate(['Full image\n0..4','Target zoom\n0..4','Reference interior\n0..4','Target change\nfrom baseline ±0.3','Target absolute\nerror 0..1.5']):axes[row,0].set_ylabel(label,fontsize=8)
        fig.colorbar(difference,ax=axes[3,:],shrink=.6,label='Signed activity change from baseline; positive red, negative blue')
        fig.colorbar(error,ax=axes[4,:],shrink=.6,label='Absolute activity error versus GT')
        fig.suptitle(f'{relative}: repeat0, mean4, fixed shared scales; nearest-neighbor zoom, no new details interpolated\nReference crop is one geometry-selected interior example; R above uses the entire reference ROI. ROI/GT used only for evaluation.',fontsize=10)
        fig.savefig(out/'visual_comparisons'/('_'.join(relative.parts)+'.png'),dpi=120);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained');x=np.arange(len(current));axes[0].bar(x-.18,current.mae,.36,label='Brain mask');axes[0].bar(x+.18,current.full_mae,.36,label='All128x128 pixels');axes[0].set(xticks=x,xticklabels=current.method,ylabel='MAE in activity units');axes[0].tick_params(axis='x',rotation=25);axes[0].legend()
    axes[1].bar(x,current.brain_full_mae_contribution,label='Brain contribution');axes[1].bar(x,current.outside_full_mae_contribution,bottom=current.brain_full_mae_contribution,label='Outside-brain contribution');axes[1].set(xticks=x,xticklabels=current.method,ylabel='Contributions to full MAE');axes[1].tick_params(axis='x',rotation=25);axes[1].legend();fig.savefig(out/'mae_scopes.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiments-root',type=Path,default=ROOT/'runs/experiments');p.add_argument('--out',type=Path,default=ROOT/'runs/comparisons/full_fov_image_metrics');p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    if args.workers<1:p.error('workers must be positive')
    paths=sorted(path.parent for path in args.experiments_root.rglob('evaluation_config.json') if (path.parent/'image_metrics.csv').exists() and (path.parent/'posterior_images').exists())
    args.out.mkdir(parents=True,exist_ok=True);rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for i,result in enumerate(pool.map(process_folder,paths),1):rows.append(result);print(f'{i}/{len(paths)} {result["experiment"]}/{result["variant"]}: brain={result["mae"]:.5f}, full={result["full_mae"]:.5f}',flush=True)
    summary=pd.DataFrame(rows);summary.to_csv(args.out/'summary_all_evaluations.csv',index=False);compare_recent(args.out,summary)
    assets=json.loads((ROOT/'docs/baseline/assets.json').read_text());unchanged={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==entry['sha256'] for path,entry in assets.items()};assert all(unchanged.values())
    report=dict(status='complete',evaluations=len(rows),used_cached_images=True,new_sampling=False,test_used=False,original_evaluation_csv_npz_preserved=True,full_scope='All pixels in128x128 reconstruction grid; no mask',legacy_unprefixed_fields='Brain-mask metric meanings unchanged',cached_draw_limit='Historical8-draw means remain8-draw means; individual metrics are only for cached4draws and explicitly marked incomplete',aggregation='Equal image-observation mean; per-case weighted brain/outside contributions add to full MAE. Mean brain fraction times mean brain MAE is not generally this contribution.',baseline_assets_unchanged=unchanged,max_legacy_metric_difference=max(r['max_legacy_metric_difference'] for r in rows))
    (args.out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
