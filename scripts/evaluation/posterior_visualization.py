"""Shared CPU rendering for saved and newly evaluated posterior images."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save_posterior_comparison(path: Path, truth: np.ndarray, mean: np.ndarray,
                              std: np.ndarray, target: np.ndarray,
                              reference: np.ndarray, qoi_samples: np.ndarray,
                              qoi_true: float, title: str = '', metrics=None,
                              deterministic: bool = False):
    """Render full images and a target-ROI zoom with shared, labeled scales."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vmax = max(4.0, float(truth.max()))
    std_max = vmax / 4.0
    error = np.abs(mean-truth)
    y,x = np.where(target)
    if len(y):
        crop = (slice(max(0,int(y.min())-12),min(truth.shape[0],int(y.max())+13)),
                slice(max(0,int(x.min())-12),min(truth.shape[1],int(x.max())+13)))
    else:
        crop = (slice(None),slice(None))
    fig,axes = plt.subplots(2,4,figsize=(15,8),layout='constrained')
    arrays = (truth,mean,error,std)
    names = ('Ground truth','Posterior mean','Absolute error','Posterior standard deviation')
    if deterministic:names=('Ground truth','Point reconstruction','Absolute error','Uncertainty: N/A')
    for col,(array,name) in enumerate(zip(arrays,names)):
        if deterministic and col==3:
            for ax in axes[:,col]:
                ax.axis('off');ax.text(.5,.5,'Point estimate\nNo uncertainty estimate',ha='center',va='center',transform=ax.transAxes)
            continue
        for row,view in enumerate(((slice(None),slice(None)),crop)):
            ax=axes[row,col]
            im=ax.imshow(array[view],cmap='gray' if col<2 else 'magma',
                         vmin=0,vmax=std_max if col==3 else vmax,interpolation='nearest')
            for mask,color in ((target,'cyan'),(reference,'lime')):
                region=mask[view]
                if region.any() and not region.all():
                    ax.contour(region,levels=[0.5],colors=[color],linewidths=0.6)
            ax.set_title(name if row==0 else 'Target ROI zoom',fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im,ax=axes[:,col],shrink=0.65,label='Relative activity')
    subtitle=f"QoI true={qoi_true:.3f}; {'point estimate' if deterministic else 'posterior mean'}={float(np.mean(qoi_samples)):.3f}"
    if metrics:
        if 'full_mae' in metrics:subtitle+=f" | full MAE={float(metrics['full_mae']):.3f}"
        subtitle += f" | brain-mask MAE={float(metrics['mae']):.3f}, SSIM={float(metrics['ssim']):.3f}"
    footer='Cyan: target; green: reference. GT/estimate/error share limits.'
    if not deterministic:footer+=' SD has its own labeled scale.'
    fig.suptitle(title+'\n'+subtitle+'\n'+footer,fontsize=10)
    fig.savefig(path,dpi=110)
    plt.close(fig)
