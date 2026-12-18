"""Mask-free dataset and conditioning helpers for measurement pilot runs."""
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from scripts.data.brainweb_dataset import resolve_path
from models.activity_coordinates import encode_numpy, physical_source
from models.osem_condition import osem_condition


class MeasurementSplitDataset(Dataset):
    """Wrap phantom CFM data while exposing no ROI/tissue masks to the trainer."""
    def __init__(self, data_root, split_manifest, count_split_root, split, activity_scale=6., repeat_index=0,
                 include_expected=False):
        data_root=Path(data_root);split_manifest=Path(split_manifest)
        split_cfg=json.loads(split_manifest.read_text())
        if split not in split_cfg['split_summary']:
            raise ValueError(f'Unknown split {split!r}')
        case_paths=[resolve_path(p) for p in split_cfg['split_summary'][split]['activity_case_paths']]
        count_levels=split_cfg.get('count_levels',['count20'])
        if len(count_levels)!=1:
            raise ValueError('Measurement pilot expects one count level')
        level=count_levels[0]
        self.include_expected=bool(include_expected)
        # Load only activity GT and physics/count arrays. ROI and tissue masks are never read.
        self.items=[]
        for case_text in case_paths:
            case_dir=Path(case_text)
            with np.load(case_dir.parent/f'{case_dir.name}_phantom.npz') as z:
                target=encode_numpy(np.asarray(z['activity'],dtype=np.float32),'linear',activity_scale)
            with np.load(case_dir/f'{level}_counts.npz') as z:
                expected=None
                if self.include_expected:
                    expected=np.asarray(z['expected_sinogram'],dtype=np.float32)
                    if expected.ndim == 2:
                        expected=expected[None]
                budget=np.float32(z['target_counts'])
                transmission=np.asarray(z['attenuation_factors'],dtype=np.float32)[None]
                exposure=np.asarray(z['acquisition_scale'],dtype=np.float32).reshape(1,1,1)
            self.items.append(dict(case_dir=case_dir,target=target[None],expected=expected,
                total_counts=budget,attenuation_factors=transmission,acquisition_scale=exposure))
        count_root = Path(count_split_root)
        manifest = json.loads((count_root / 'manifest.json').read_text())
        if manifest.get('status') != 'complete' or manifest.get('kind') != 'independent_poisson_input_heldout_splits':
            raise ValueError('Invalid count-split manifest')
        if split not in manifest.get('cases', {}):
            raise ValueError(f'Count split {split!r} missing from manifest')
        if Path(manifest['data_root']).resolve() != data_root.resolve():
            raise ValueError('Count-split manifest data root differs')
        source_manifest=Path(manifest['source_split_manifest']).resolve()
        if source_manifest != split_manifest.resolve():
            raise ValueError('Count-split source manifest differs from dataset manifest')
        if hashlib.sha256(split_manifest.read_bytes()).hexdigest() != manifest['source_split_manifest_sha256']:
            raise ValueError('Source split manifest hash changed after count split preparation')
        self.input_fraction = float(manifest['input_fraction'])
        self.heldout_fraction = float(manifest['heldout_fraction'])
        self.repeat_index = int(repeat_index)
        records = manifest['cases'][split]
        if len(records) != len(self.items):
            raise ValueError('Count split case count does not match dataset')
        if any(Path(r['case_path']) != item['case_dir'] for r,item in zip(records,self.items)):
            raise ValueError('Count split case ordering differs from split manifest')
        self.records = records
        self.data_root = Path(data_root)
        self.split_manifest = Path(split_manifest)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        record = self.records[index]
        with np.load(record['split_file']) as z:
            y_input_all = np.asarray(z['input_counts'], dtype=np.float32)
            y_heldout_all = np.asarray(z['heldout_counts'], dtype=np.float32)
            if not 0 <= self.repeat_index < len(y_input_all):
                raise IndexError(f'Count repeat {self.repeat_index} out of range for {record["split_file"]}')
            y_input = y_input_all[self.repeat_index]
            y_heldout = y_heldout_all[self.repeat_index]
            if y_input.ndim == 2:
                y_input=y_input[None]
                y_heldout=y_heldout[None]
            input_budget = np.float32(z['input_budget'])
            heldout_budget = np.float32(z['heldout_budget'])
        # Intentionally do not return target_roi, reference_roi, or tissue labels.
        result=dict(case_index=torch.tensor(index,dtype=torch.long), target=torch.from_numpy(item['target']),
                    input_counts=torch.from_numpy(y_input),
                    heldout_counts=torch.from_numpy(y_heldout),
                    input_budget=torch.tensor(input_budget),
                    heldout_budget=torch.tensor(heldout_budget),
                    attenuation_factors=torch.from_numpy(item['attenuation_factors']),
                    acquisition_scale=torch.from_numpy(item['acquisition_scale']))
        if item['expected'] is not None:
            result['expected_sinogram']=torch.from_numpy(item['expected'])
        return result


def prepare_measurement_batch(model, batch, device, activity_scale, input_fraction,
                              heldout_fraction, source_noise_std=1., generator=None):
    """Build same-observation sinogram/OSEM/source condition from input split only."""
    target = batch['target'].to(device, non_blocking=True)
    y_input = batch['input_counts'].to(device, non_blocking=True)
    y_heldout = batch['heldout_counts'].to(device, non_blocking=True)
    input_budget = batch['input_budget'].to(device, non_blocking=True).reshape(-1)
    heldout_budget = batch['heldout_budget'].to(device, non_blocking=True).reshape(-1)
    transmission = batch['attenuation_factors'].to(device, non_blocking=True)
    full_exposure = batch['acquisition_scale'].to(device, non_blocking=True)
    input_exposure = full_exposure * input_fraction
    heldout_exposure = full_exposure * heldout_fraction
    sino = torch.log1p(y_input) / torch.log1p(input_budget)[:, None, None, None]
    dose = torch.log10(input_budget / 1_000_000.)
    spatial, activity = osem_condition(model, y_input, transmission, input_exposure,
                                       activity_scale, return_activity=True)
    noise = torch.randn(target.shape, device=device, dtype=target.dtype, generator=generator)
    source = physical_source(activity, noise, source_noise_std, 'linear', activity_scale)
    return dict(target=target, source=source, sinogram=sino, dose=dose,
                spatial=spatial, y_input=y_input, y_heldout=y_heldout,
                input_budget=input_budget, heldout_budget=heldout_budget,
                transmission=transmission, input_exposure=input_exposure,
                heldout_exposure=heldout_exposure)
