# 메인·adjoint 실행 코드 구성

## Required external assets

The source repository intentionally does not contain datasets, checkpoints, or cached banks. The following files are needed for the corresponding workflows:

See [data preparation and provenance](data_preparation.md) for the BrainWeb source files, preprocessing assumptions, supported regeneration commands, and the missing initial raw-to-case builder.

| Workflow | Required assets |
|---|---|
| Main A/B/C/D comparison | Training dataset `data/processed/brainweb_pet2d_torchradon128_count20_split1622_lesion12mm/` including `model_split_manifest.json` and `projection_matrix.pt`; expanded validation dataset `data/processed/brainweb_pet2d_validation60_torchradon128_count20/`; calibration teacher `runs/experiments/qoi_time_structure/A_seed2027/best.pt`. The `--prepare` step creates the boundary bank and a run-specific `protocol.json`. |
| Directional/adjoint factorial | Training and validation datasets; the teacher checkpoint and source metric bank referenced by that experiment's run protocol. The exact hashes and paths must be recorded with the run outputs. |
| Frozen test evaluation | Test dataset `data/processed/brainweb_pet2d_test60_torchradon128_count20/` and the selected trained checkpoint(s). |
| Dataset creation | Original BrainWeb inputs and the acquisition/projection setup used by `scripts/data/`. |

The manifests refer to per-case phantom and count files. Keep the manifests and their referenced files together, and do not commit licensed or private data. Public users need a separately documented way to obtain the data. A clone alone is not sufficient to reproduce reported numerical results until these assets are made available.

The historical `configs/` JSON files describe the experiment settings and results; the run-generated `protocol.json`, checkpoint(s), and input hashes are the authoritative record for a particular execution. Paths in the checked-in main config are repository-relative. Older run records can contain machine-specific absolute paths.

2026-11-30 두 번째 정리에서는 파일 이름만 분류하지 않고, 실제 모델·학습·샘플링 내부의 과거 분기를 제거했다.

## 현재 실행 흐름

```
brainweb_dataset.py → train_conditional_fm.py → ConditionalFMUNet
                              ├─ qoi_boundary_metric.py (메인 A/B/C/D)
                              └─ qoi_directional.py (static/adjoint)

sampling.py → evaluate_cfm_posterior.py → metrics.py → CSV/NPZ/그림
```

| 역할 | 경로 |
|---|---|
| 데이터 로더 | `scripts/data/brainweb_dataset.py` |
| 공통 손실·학습·checkpoint | `scripts/training/train_conditional_fm.py` |
| 메인 bank·보정 | `scripts/training/run_qoi_boundary_contrast.py` |
| 메인 두 seed/GPU 학습 | `scripts/training/train_qoi_comparison.py` |
| Adjoint bank | `scripts/training/build_qoi_directional_bank.py`, `build_qoi_directional_factorial_bank.py` |
| Adjoint 실험 실행 | `scripts/training/run_qoi_directional_factorial.sh` |
| 2채널 U-Net | `models/conditional_fm.py` |
| 정규화·source | `models/activity_coordinates.py` |
| OSEM·forward | `models/osem_condition.py`, `pet_torch_radon.py` |
| 정량·경계 방향 | `models/qoi_directional.py`, `qoi_boundary_metric.py` |
| 기존 checkpoint 로딩·Euler | `models/sampling.py` |
| 영상·영역·분포 지표 | `scripts/evaluation/metrics.py` |
| 평가·저장 | `scripts/evaluation/evaluate_cfm_posterior.py` |

## 제거한 실행 경로

- 회귀 objective, 로그 영상 좌표, FBP 조건·초기화.
- ROI를 모델 입력으로 받는 경로, 순수 Gaussian/좌표 공간 source.
- 보조 활동도 상태와 feedback, block representation/simplex readout.
- 표본 스칼라·시간 가중, 고정 covariance metric, regional endpoint 보조 손실, 일반 공간차분 손실.
- 과거 중단 worker adopt/pause 전환과 관련한 launcher 분기.

`activity_state.py`, `block_activity.py`, `sinogram_condition.py`, `fm_weighting.py`는 더 이상 필요하지 않아 제거했다. 공통 CRPS는 `metrics.py`로 이동했다. 과거 baseline 전용 shell도 메인A/공통 trainer와 중복되어 제거했다. 순수 bridge 수학 진단은 남기고 보조 상태 실험 launcher는 제거했다.

기존 checkpoint의 고정 metadata key는 로딩 시 검증해 수용한다. 이것은 과거 실험의 계산 분기를 지원하는 것이 아니다. 활성 보조 상태·로그 좌표 등의 checkpoint는 명시적으로 거절한다. 활동도 상태를 쓰지 않는 checkpoint에 남아 있던 비활성 `activity_state_weight` 값은 계산에 사용하지 않는다.

## 유지한 동작

- 메인/adjoint의128격자, 선형x/6, OSEM source와2채널 U-Net.
- 관측/source/time 난수 순서, FM 보간, 방향 정규화와detach, 손실 조합.
- 모델 state_dict key와2,536,737개 파라미터.
- 관측별16draw와Euler16, 기존 CSV 지표 정의·행·출력 영상/preview 저장.
- 온라인 Poisson, 같은 관측의 OSEM, 비가중 validation best 선택.

메인 학생 초기화는 고정된 동일 U-Net을 직접 생성한다. 다른 실험의 baseline checkpoint에서 구조를 읽는 의존성을 제거했다. 정량rho는 보고된 train 보정값0.0007315915465096912로 고정했으며, 경계lambda는 기존 teacher의 train 보정 절차를 유지한다.

## 백업·결과·중단 상태

- 직전 소스: `archive/before_minimal_20261130`.
- 이번 변경 목록: [minimal refactor manifest](../archive/minimal_refactor_20261130.json).
- 처음 수행한 파일 분류 내역: [이전 cleanup manifest](../archive/code_cleanup_20261130.json).
- 시간 실험 복원용 백업: [안내](../archive/time_weighting_20261130/BACKUP_GUIDE.md).

기존 data/runs/checkpoint/그림은 삭제하지 않았다. 사용자가 만든 `code/` 복사본은 직접 편집하지 않았다. 현재 코드와 복사 묶음은 [README](../README.md)를 기준으로 한다.

사용자 요청으로 test controller와 worker를 중단했다.18개 중16개 완료,2개 부분 결과를 보존했으며 자동으로 재시작하지 않았다. 부분 평가 폴더는 runner가 덮어쓰지 않으므로 재개할 때 별도 보존 후 다시 평가해야 한다.

## 검증

- 34개 unit test 통과.
- 정리 전후 CPU 비교163개 tensor: 모델 초기화, 실제 checkpoint의 출력/입력·모든 파라미터 gradient, A/B/C/D 손실·gradient·RNG, sampler·RNG, 데이터 tensor가 정확히 일치.
- 메인/adjoint18개 및 teacher2개의 state_dict strict loading 성공.
- GPU0에서 실제1case×5관측×16draw×Euler16 평가와 저장을 실행했다. CSV 열·행 구성이 같았다. 정리 전 코드를 다시 실행한 대조군에서도 GPU 수치 변동이 발생했으며, 정리 코드와 원본 재실행의 최대 차이는 평균 영상약1.2e-4, 비율sample약2.8e-5였다. GPU bitwise 일치를 주장하지 않는다.
- 비교 자료: `archive/before_minimal_20261130/{golden.pt,verify_equivalence.py,gpu_parity.json,checkpoint_compatibility.json}`.
