"""Export individual, fixed-window scientific images from cached main results."""
import argparse
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/experiments/qoi_boundary_contrast'
DATA=ROOT/'data/processed/brainweb_pet2d_validation60_torchradon128_count20'
CASES={'Subject_A':'subject18/z084/pattern00/lesion_1.5x_wm',
       'Subject_B':'subject51/z085/pattern00/lesion_1.5x_wm'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'exports/representative_pet_images')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    collections=[]
    for alias,case in CASES.items():
        out=args.out/alias;out.mkdir(exist_ok=True)
        images={};target=None
        for method in 'ABCD':
            path=RUN/f'evaluation_{method}_seed2027/posterior_images'/case/'count20_repeat_000.npz'
            with np.load(path) as f:
                if method=='A':
                    images['GT']=f['ground_truth'].copy();images['OSEM']=f['osem_activity'].copy()
                    target=f['target_roi'].copy();reference=f['reference_roi'].copy()
                else:assert np.array_equal(images['GT'],f['ground_truth'])
                images[method]=f['posterior_mean'].copy()
        rel=Path(case)
        with np.load(DATA/rel.parent/(rel.name+'_phantom.npz')) as f:labels=f['tissue_labels'].copy()
        boundary=((labels==2)&binary_dilation(labels==3))|((labels==3)&binary_dilation(labels==2))
        for name,image in images.items():
            # Direct array export: nearest-neighbor enlargement preserves pixel blocks.
            gray=np.rint(np.clip(image/4,0,1)*255).astype(np.uint8)
            native=Image.fromarray(gray)
            native.save(out/f'{name}_native128.png')
            native.resize((1024,1024),resample=Image.Resampling.NEAREST).save(out/f'{name}.png')
            fig,ax=plt.subplots(figsize=(6,6));fig.subplots_adjust(0,0,1,1)
            ax.imshow(image,cmap='gray',vmin=0,vmax=4,interpolation='nearest')
            ax.contour(boundary.astype(float),levels=[.5],colors='#ffd43b',linewidths=.25)
            ax.contour(target,levels=[.5],colors='cyan',linewidths=1.)
            ax.axis('off')
            fig.savefig(out/f'{name}_annotated.png',dpi=180,pad_inches=0,facecolor='black');plt.close(fig)
        for name,array in [('target_roi',target),('reference_roi',reference),('gm_wm_boundary',boundary)]:
            Image.fromarray(np.rint(np.clip(array,0,1)*255).astype(np.uint8)).save(out/f'{name}.png')
        np.savez_compressed(out/'activity_and_masks.npz',**images,target_roi=target,reference_roi=reference,
                            gm_wm_boundary=boundary,tissue_labels=labels)
        (out/'metadata.json').write_text(json.dumps(dict(display_name=alias.replace('_',' '),source_case=case,
             split='validation',training_seed=2027,observation_repeat=0,reconstruction='posterior mean of16draws',
             activity_display_window=[0,4],native_size=[128,128],display_png_size=[1024,1024],
             enlargement='nearest; no smoothing',overlays=dict(cyan='GT target ROI at fractional occupancy0.5',
             yellow='GT label-derived GM/WM contact boundary; not model segmentation'),
             columns=dict(A='baseline CFM',B='boundary',C='quantitative static',D='joint'),
             selection='Fixed central examples already used in validation figures; not chosen by model scores'),indent=2)+'\n')
        collections.append((alias,images))
    fig,axes=plt.subplots(2,6,figsize=(15,5.8),layout='constrained')
    for row,(alias,images) in enumerate(collections):
        for col,(name,image) in enumerate(images.items()):
            ax=axes[row,col];ax.imshow(image,cmap='gray',vmin=0,vmax=4,interpolation='nearest')
            if row==0:ax.set_title(name,fontsize=18,fontweight='normal')
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
            if col==0:ax.set_ylabel(alias.replace('_',' '),fontsize=17)
    fig.savefig(args.out/'overview.png',dpi=180,facecolor='white');plt.close(fig)
    (args.out/'README.md').write_text('''# Figure용 개별 영상

- Subject A: validation subject18/z084/pattern00/lesion_1.5x_wm.
- Subject B: validation subject51/z085/pattern00/lesion_1.5x_wm.
- Seed2027, repeat0. A/B/C/D는16개 생성 샘플의 평균 영상이다.
- GT.png, OSEM.png, A.png, B.png, C.png, D.png: 주석 없는1024×1024 PNG.
- *_native128.png: 같은 영상의 원래128×128 격자.
- *_annotated.png: 같은 영상에 GT target ROI(청록)와 GT GM/WM 경계(노랑)를 표시.
- target_roi.png, reference_roi.png, gm_wm_boundary.png: 원래 격자의 별도 마스크.
- activity_and_masks.npz: 표시창 적용 전 실제 float 활동도와 mask/조직label.

모든 영상에 표시창0–4를 공유한다. 큰 PNG는nearest 확대이며 디테일을 생성하지 않는다.
표시창 밖의 값은PNG에서 포화될 수 있으므로 수치 분석은NPZ를 사용한다.
ROI와 조직 경계는GT에서 얻은 설명용 정보이며 추론 입력이나 모델 segmentation 결과가 아니다.
A: 기본CFM, B: 경계, C: 정량static, D: 결합.
''')
    archive=args.out.parent/'representative_pet_images.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(args.out.rglob('*')):
            if path.is_file():z.write(path,Path(args.out.name)/path.relative_to(args.out))
    print(f'Exported individual images and masks: {args.out}\nZIP: {archive}')


if __name__=='__main__':main()
