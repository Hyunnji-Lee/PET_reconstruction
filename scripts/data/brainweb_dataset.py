"""BrainWeb processed phantoms/counts for subject-disjoint CFM splits."""
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset
from models.activity_coordinates import encode_numpy
COUNT_LEVELS=('count20',)

def resolve_path(path):
    path=Path(path)
    return path if path.is_absolute() else (Path.cwd()/path).resolve()

# 초기화 때 CPU 메모리에 읽어 두는 dataset이다. OSEM 계산과 새 Poisson 표본은 학습 함수에서 만든다.
class BrainWebCFMDataset(Dataset):
    """Load activity targets, masks, and sinograms for one manifest split."""

    def __init__(self, split_manifest_path: Path, split: str, activity_scale: float, image_transform: str='linear'):
        manifest = json.loads(split_manifest_path.read_text())
        if split not in manifest['split_summary']:
            raise ValueError(f'Unknown split {split!r}')
        # 이미 피험자 단위로 분리된 manifest를 따른다. 여기서 split을 다시 무작위로 나누지 않는다.
        case_paths = manifest['split_summary'][split]['activity_case_paths']
        self.count_levels = tuple(manifest.get('count_levels', COUNT_LEVELS))
        self.items: list[dict[str, Any]] = []
        for folder_text in case_paths:
            case_dir = resolve_path(folder_text)
            phantom_path = case_dir.parent / f'{case_dir.name}_phantom.npz'
            if not phantom_path.exists():
                raise FileNotFoundError(phantom_path)
            with np.load(phantom_path) as phantom:
                activity = np.asarray(phantom['activity'], dtype=np.float32)
                target_roi = np.asarray(phantom['target_roi'], dtype=np.float32)
                reference_roi = np.asarray(phantom['reference_roi'], dtype=np.float32)
            # target=z1=GT/scale. ROI는 fractional 면적 가중치이며 모델 입력 채널로 넣지 않는다.
            target = encode_numpy(activity, image_transform, activity_scale)
            for level in self.count_levels:
                count_path = case_dir / f'{level}_counts.npz'
                if not count_path.exists():
                    raise FileNotFoundError(count_path)
                with np.load(count_path) as measurement:
                    expected = np.asarray(measurement['expected_sinogram'], dtype=np.float32)
                    observed = np.asarray(measurement['observed_sinogram'], dtype=np.float32)
                    # total_counts는 저장된 기대 count budget이다. 관측 sinogram의 실제 합과는 다르다.
                    total_counts = np.float32(measurement['target_counts'])
                    physics = {}
                    if manifest.get('image_grid', {}).get('projector_backend') == 'torchradon_sparse_matched':
                        physics = dict(attenuation_factors=np.asarray(measurement['attenuation_factors'], dtype=np.float32)[None], acquisition_scale=np.asarray(measurement['acquisition_scale'], dtype=np.float32).reshape(1, 1, 1))
                # 영상:[1,H,W], sinogram:[1,90,128], transmission:[1,90,128], exposure:[1,1,1].
                self.items.append({'target': target[None, ...], 'target_roi': target_roi[None, ...], 'reference_roi': reference_roi[None, ...], 'expected_sinogram': expected[None, ...], 'observed_sinogram': observed[None, ...], 'total_counts': total_counts, 'case_path': str(case_dir), 'count_level': level, **physics})
        if not self.items:
            raise ValueError(f'Split {split!r} has no activity cases')

    def __len__(self) -> int:
        return len(self.items)

    # case_index는 shuffle 전 dataset 인덱스다. 미리 만든 방향 bank의 올바른 사례를 찾는 데 쓴다.
    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = self.items[index]
        result = {'case_index': torch.tensor(index, dtype=torch.long), 'target': torch.from_numpy(item['target']), 'target_roi': torch.from_numpy(item['target_roi']), 'reference_roi': torch.from_numpy(item['reference_roi']), 'expected_sinogram': torch.from_numpy(item['expected_sinogram']), 'observed_sinogram': torch.from_numpy(item['observed_sinogram']), 'total_counts': torch.tensor(item['total_counts'], dtype=torch.float32)}
        for key in ['attenuation_factors', 'acquisition_scale']:
            if key in item:
                result[key] = torch.from_numpy(item[key])
        return result
