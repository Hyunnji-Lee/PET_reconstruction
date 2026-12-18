# BrainWeb PET data: source and preprocessing

## Source data

The anatomical source is the [BrainWeb 20 normal anatomical models](https://brainweb.bic.mni.mcgill.ca/brainweb/anatomic_normal_20.html) collection. For each subject used by this project, obtain the fuzzy grey-matter volume, fuzzy white-matter volume, and discrete tissue-label volume. The files used by the scripts are named:

```text
subjectXX_gry.mnc.gz
subjectXX_wht.mnc.gz
subjectXX_crisp.mnc.gz
```

Place them in `data/raw/brainweb/normal_20/subjectXX/`. The exact 20 subject IDs are recorded in the processed dataset's `dataset_manifest.json` under `source_subject_ids`. The checked-in code does not download BrainWeb automatically; use the official download page and follow its citation guidance. Do not commit the downloaded files.

The source files are gzipped MINC volumes. The files present in the development dataset have native array shape `362 × 434 × 362` at 0.5 mm spacing. MINC intensity scaling must be applied using `image-min`, `image-max`, and the variable's valid range; reading the raw integer values directly gives incorrect fuzzy memberships. `scripts/data/expand_brainweb_validation.py::read_minc` implements this decoding.

## Anatomy and activity preparation

The 0.5 mm fuzzy GM and WM memberships are averaged over each `2 × 2 × 2` block to obtain 1 mm voxels. The crisp labels use the majority label in each block; ties go to the smallest label. The resulting volume is 181 slices with an in-plane shape of `217 × 181`; 18 zero columns are padded on each side to make `217 × 217`.

The simulated activity is `4 × GM + WM`. Two target locations are selected on each included slice. A target is a 12 mm diameter circle contained in high-confidence white matter. The matched normal case has no added uptake; the three lesion cases add `contrast × WM × target`, with contrast values `0.5`, `1.0`, and `1.5`. The target and reference regions are stored as fractional pixel-occupancy weights after resampling. The reference is high-confidence WM outside the target, with GM membership at most 0.05.

Activity, fuzzy memberships, attenuation, and ROI masks are mapped to the `128 × 128` reconstruction grid over a 217 mm field of view by exact pixel-area averaging. This preserves activity concentration and fractional ROI area. The stored ground truth is the unblurred activity on that grid.

## PET measurement simulation

The current dataset uses the checked-in sparse TorchRadon projection matrix (`projection_matrix.pt`): 90 views at 2 degree intervals, 128 detector bins, and 1.6953125 mm detector spacing. A 4 mm FWHM Gaussian PSF is applied before projection. Attenuation is computed from tissue labels and the known simulation exposure. The 20% count budget is allocated in proportion to each case's native activity integral, relative to a 500 million count full-volume normal reference. A Poisson realization is then sampled from the expected sinogram. Scatter, random coincidences, time-of-flight, and scanner-specific detector normalization are not simulated.

Counts and phantom arrays are saved separately per case. The dataset manifests record subject IDs, split membership, file paths, geometry, count protocol, and measurement assumptions. `scripts/data/sample_poisson_repeats.py` can create independent Poisson realizations from a stored expected sinogram; its seed is 3407 by default and can be set explicitly with `--seed`.

## Subject split and case counts

The split is by subject, with seed 2027: 16 training subjects, 2 validation subjects, and 2 test subjects. Slices, lesion locations, and lesion contrasts from one subject stay in the same split. The training set contains 60 slices per subject, 2 target patterns per slice, and 4 activity conditions, for 7,680 cases. The original validation and test sets contain 3 slices per subject (48 cases each). The expanded validation and test builders can produce 60 slices per held-out subject, or 960 cases per split.

To build an expanded validation set from the raw MINC volumes and an existing source processed dataset, use:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 conda run --no-capture-output -n pytorch python scripts/data/expand_brainweb_validation.py --split validation
```

The builder first checks that the original held-out cases are reconstructed from the downloaded anatomy, then preserves those cases and creates the additional slices. It does not overwrite a populated output directory. The same script accepts `--split test`; keep test data sealed until the evaluation protocol is fixed.

The TorchRadon conversion script is:

```bash
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n pytorch python scripts/data/build_torchradon128_dataset.py --source PATH_TO_SOURCE_DATASET --out PATH_TO_NEW_DATASET
```

It regenerates measurements on the 128-grid operator from an already prepared source dataset; it is not the initial raw-to-phantom builder.

## Reproduction limitation

The repository documents the data schema and includes the MINC decoder, held-out split expansion, repeat sampler, and 128-grid measurement conversion. It does **not** currently contain the original end-to-end builder that created the initial 20-subject phantom/case staging tree from raw BrainWeb, nor the original training/held-out initial slice-selection script. The processed manifests preserve the resulting subject IDs, selected slices, lesion placements, split, and measurement configuration, but they do not replace that missing builder. Therefore the main experiment is reproducible from the published code only when the prepared datasets and required checkpoint/bank assets are supplied. A fully raw-to-training-data reproduction still needs that initial builder to be recovered and added.

The BrainWeb volumes are anatomical MRI phantoms used here to define a simulated PET experiment; this project does not claim that the resulting count model represents a clinical scanner or dose protocol.
