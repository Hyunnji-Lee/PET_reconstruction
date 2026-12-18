"""Shared labeling/layout for cached reconstruction comparison figures."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def save_reconstruction_comparison(images, names, target, output, title):
    """Full image, lesion zoom and signed error; GT error panel is pure white."""
    if len(images) != len(names) or names[0] != 'GT':
        raise ValueError('First column must be GT and every image needs a label')
    truth = np.asarray(images[0])
    ys, xs = np.where(target > 0)
    if not len(ys):raise ValueError('Nonempty target ROI required')
    crop = np.s_[max(0,ys.min()-10):min(truth.shape[0],ys.max()+11),
                 max(0,xs.min()-10):min(truth.shape[1],xs.max()+11)]
    fig, axes = plt.subplots(3,len(images),figsize=(3.1*len(images),9.6))
    fig.subplots_adjust(left=.085,right=.995,bottom=.105,top=.88,wspace=.035,hspace=.035)
    for j,(name,image) in enumerate(zip(names,images)):
        axes[0,j].imshow(image,cmap='gray',vmin=0,vmax=4,interpolation='nearest')
        axes[0,j].set_title(name,fontsize=23,pad=12,fontweight='normal')
        axes[1,j].imshow(image[crop],cmap='gray',vmin=0,vmax=4,interpolation='nearest')
        axes[1,j].contour(target[crop],levels=[.5],colors='cyan',linewidths=.8)
        if j == 0:
            axes[2,j].imshow(np.ones((*truth[crop].shape,3)),interpolation='nearest')
        else:
            axes[2,j].imshow((np.asarray(image)-truth)[crop],cmap='coolwarm',vmin=-1.5,vmax=1.5,interpolation='nearest')
    for ax in axes.flat:
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
    for ax,label in zip(axes[:,0],['Full image','Lesion ROI','Signed error\n(prediction − GT)']):
        ax.set_ylabel(label,fontsize=21,labelpad=20)
    fig.suptitle(title,fontsize=15,y=.97)
    fig.text(.54,.045,'A: baseline CFM     B: boundary     C: quantitative     D: joint',ha='center',fontsize=15)
    fig.text(.54,.015,'Activity: 0–4; signed error: −1.5 to +1.5. Cyan: GT target ROI.',ha='center',fontsize=12)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=180,facecolor='white')
    plt.close(fig)
