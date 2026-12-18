"""Export current main/adjoint source as ZIP, readable text and one-file restorer.

Contains no binary data, model weights, cached banks or experiment results.
Does not modify source files or start training/evaluation.
"""
import argparse
import ast
import base64
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.setup.core_code_excerpt import build_core_excerpt
CORE = [
    'scripts/data/brainweb_dataset.py',
    'models/activity_coordinates.py',
    'models/conditional_fm.py',
    'models/qoi_directional.py',
    'models/qoi_boundary_metric.py',
    'scripts/training/train_conditional_fm.py',
    'scripts/training/train_qoi_comparison.py',
    'scripts/training/run_qoi_boundary_contrast.py',
    'scripts/training/build_qoi_directional_bank.py',
    'scripts/training/build_qoi_directional_factorial_bank.py',
]
RUNTIME_ENTRYPOINTS = [
    'scripts/training/run_qoi_boundary_contrast.py',
    'scripts/training/build_qoi_directional_bank.py',
    'scripts/training/build_qoi_directional_factorial_bank.py',
    'scripts/training/run_qoi_directional_factorial.sh',
    'scripts/evaluation/evaluate_qoi_boundary_experiment.py',
    'scripts/evaluation/evaluate_frozen_test.py',
    'scripts/evaluation/summarize_main_and_adjoint.py',
    'scripts/diagnostics/analyze_qoi_directional_factorial_physics.py',
    'scripts/diagnostics/summarize_qoi_directional_factorial.py',
    'scripts/diagnostics/visualize_lesion_comparisons.py',
    'scripts/data/expand_brainweb_validation.py',
    'configs/baseline.json', 'configs/qoi_boundary_contrast.json',
    'configs/qoi_directional_factorial.json',
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def guide():
    return '''# 메인·adjoint 결과 코드 복사 안내

이 묶음은 현재 사용한 소스를 그대로 복사한 코드 스냅샷이다. 학습이나 평가를 새로 실행하지 않는다.

## 복사 방법

1. 가장 간단한 방법: RESTORE_CODE.py 전체를 복사하여 같은 이름의 Python 파일로 저장한다.
2. `python RESTORE_CODE.py --out /복사할/빈폴더`를 실행한다. 외부 라이브러리 없이 원래 경로별 파일을 생성한다.
3. 또는 main_adjoint_code.zip을 빈 폴더에 풀어도 같은 소스가 생성된다.
4. ESSENTIAL_CODE.txt는 주요 실행 경로와 의존성, ALL_CODE.txt는 추가 진단/테스트까지 포함한 전체 소스다. 파일 경계별로 복사하며 전체를 하나의 학습 Python 파일로 실행하면 안 된다.
5. CORE_METHODS.txt는 핵심 함수와 현재 CFM 분기만 추린 짧은 설명용 발췌다. 핵심 파일 전체는 CORE_METHODS_FULL.txt에 보존한다. 발췌본은 독립 실행 프로그램이 아니다.

기존 파일과 내용이 다르면 RESTORE_CODE.py는 덮어쓰지 않고 중단한다. 새 빈 폴더를 사용한다.

## 코드 읽는 순서

| 단계 | 파일 | 역할 |
|---|---|---|
| 1 | models/activity_coordinates.py | 선형 정규화, 역변환, 활동도 source |
| 2 | models/conditional_fm.py | 조건부 U-Net과 영상/시간/sinogram 조건 |
| 3 | models/qoi_directional.py | 정량 static 방향, 이산 adjoint와 방향 metric |
| 4 | models/qoi_boundary_metric.py | GM/WM 대비와 정량 항의 결합 |
| 5 | scripts/data/brainweb_dataset.py | processed phantom/count 데이터 로딩 |
| 6 | scripts/training/train_conditional_fm.py | 관측, 보간, FM loss, checkpoint, adjoint 학습 |
| 6 | scripts/training/train_qoi_comparison.py | 메인 paired-seed 학습/검증과 GPU launcher |
| 7 | scripts/training/run_qoi_boundary_contrast.py | 메인 경계 bank, 계수 보정, A/B/C/D 진입점 |
| 8 | scripts/training/build_qoi_directional_bank.py | teacher 방향 bank와 train 보정 |
| 9 | scripts/training/build_qoi_directional_factorial_bank.py | GT/teacher 끝점×운반 대조 bank |
| 10 | scripts/training/run_qoi_directional_factorial.sh | adjoint 대조 학습·평가 순서 |
| 11 | scripts/evaluation/evaluate_cfm_posterior.py | 생성 샘플링과 영상/정량/분포 평가 |
| 12 | scripts/evaluation/evaluate_qoi_boundary_experiment.py | 메인 validation 집계·그림 |
| 13 | scripts/evaluation/evaluate_frozen_test.py | 고정 best의 test 평가 |
| 14 | scripts/diagnostics/analyze_qoi_directional_factorial_physics.py | 동일 forward를 통한 측정 적합도 |
| 15 | scripts/evaluation/summarize_main_and_adjoint.py | validation 메인·adjoint 종합 표/그림 |

## 공통 의존성

`models/osem_condition.py`, `pet_torch_radon.py`, `sampling.py`와
`scripts/data/brainweb_dataset.py`, `scripts/evaluation/metrics.py`를 함께 사용한다.
FBP·로그 좌표·회귀·블록 표현·보조 상태·시간 가중 실행 경로는 제거했다.
평가에는 `posterior_visualization.py`, 경계 진단에는 `analyze_tissue_boundaries.py`와
`diagnose_static_structure.py`가 필요하다. 모두 전체 소스에 포함했다.

`configs/`에는 baseline/qoi_boundary_contrast/qoi_directional_factorial 세 설정을 포함했다.
각 실험의 실제 설정은 저장된 run/protocol.json과 checkpoint에 있으므로 설정 JSON만으로
과거 학습을 완전히 복원할 수 있다고 간주하지 않는다.

## 별도로 필요한 파일

코드만 복사해 과거 결과를 즉시 생성할 수는 없다. `ASSETS_REQUIRED.json`에 다음 자산을 구분했다.

- 학습7680/validation960/test960 데이터와 각 manifest, counts/repeats, projection_matrix.pt.
- 이미 학습한 모델을 평가하려면 validation에서 선택한 best.pt18개.
- 메인 bank/계수 재준비에는 기존 calibration teacher. 정량 rho는 보고된 train 보정값으로 고정한다.
- Adjoint bank 재준비에는 teacher와 원래 directional bank. 원래 bank는 제공 코드로 다시 만들 수도 있다.
- 기존 그림만 다시 만들려면 해당 평가의 CSV/NPZ.

활성 코드의 절대 경로와 기록된 manifest/checkpoint 경로는 `/workspace/FM` 환경을 기준으로 한다.
다른 위치로 옮길 때는 shell의 `cd`, 설정·manifest·checkpoint의 데이터 경로와 필요한 자산 경로를
함께 맞춰야 한다. Restorer가 이런 경로를 자동으로 바꾸지는 않는다.

기본 dataset 변환기는 기존 processed phantom/operator를 입력으로 받는다. 이 코드 묶음은
BrainWeb 원본 다운로드부터 모든 과거 데이터/teacher를 새로 만드는 무자산 파이프라인이 아니다.

## 실행 순서 (원래 workspace와 자산이 준비된 경우)

메인 재학습은 새 출력 폴더에서 실행한다. 기존 결과를 덮어쓰지 않는다.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 conda run --no-capture-output -n pytorch python scripts/training/run_qoi_boundary_contrast.py --root runs/experiments/qoi_boundary_reproduction --prepare
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 conda run --no-capture-output -n pytorch python scripts/training/run_qoi_boundary_contrast.py --root runs/experiments/qoi_boundary_reproduction --launch
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 conda run --no-capture-output -n pytorch python scripts/evaluation/evaluate_qoi_boundary_experiment.py --root runs/experiments/qoi_boundary_reproduction --jobs 2 --gpus 0 3
```

Adjoint는 먼저 원래 teacher/directional bank를 준비한 뒤 새 출력 폴더를 사용한다.

```bash
EXPERIMENT_ROOT=runs/experiments/qoi_adjoint_reproduction conda run --no-capture-output -n pytorch bash scripts/training/run_qoi_directional_factorial.sh
```

기존 best 하나만 test 평가하는 예시:

```bash
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n pytorch python scripts/evaluation/evaluate_cfm_posterior.py --checkpoint runs/experiments/qoi_boundary_contrast/C_seed2027/best.pt --data-root data/processed/brainweb_pet2d_test60_torchradon128_count20 --split test --max-repeats 5 --samples-per-observation 16 --ode-steps 16 --readout pixel --save-images --out-dir runs/experiments/test_copy_example
```

현재 workspace에서 진행 중인 test controller와 중복 평가를 실행하지 않는다. 물리GPU0/3만
사용하고 GPU마다 한 작업씩 유지한다. Adjoint shell은 순차 실행이며 메인/test launcher는
두 GPU를 사용한다. Runtime 버전은 environment_versions.json을 참고한다.

TorchRadon 설치 스크립트는 기존 A6000/CUDA11.8 환경에 맞춘 빌드 명령이므로 새 환경에서는
GPU/CUDA/PyTorch 호환성을 확인해야 한다. 현재 conda pytorch 환경에는 이미 설치돼 있다.
'''


def asset_manifest():
    frozen = ROOT/'runs/experiments/frozen_test60/protocol.json'
    checkpoints = json.loads(frozen.read_text())['checkpoints'] if frozen.exists() else {}
    return dict(included_in_code_bundle=False, workspace=str(ROOT),
        datasets=[str(ROOT/'data/processed'/name) for name in [
            'brainweb_pet2d_torchradon128_count20_split1622_lesion12mm',
            'brainweb_pet2d_validation60_torchradon128_count20',
            'brainweb_pet2d_test60_torchradon128_count20']],
        frozen_evaluation_checkpoints=checkpoints,
        main_calibration_teacher='runs/experiments/qoi_time_structure/A_seed2027/best.pt',
        main_rho=0.0007315915465096912,
        adjoint_teacher='runs/experiments/activity_state_feedback/baseline/last.pt',
        adjoint_source_bank='runs/experiments/qoi_directional/metric',
        retained_banks=['runs/experiments/qoi_boundary_contrast/boundary_bank.pt',
                        'runs/experiments/qoi_directional_factorial_v2/metric'],
        cached_plot_sources=['runs/experiments/qoi_boundary_contrast/evaluation_*',
                             'runs/experiments/qoi_directional_factorial_v2/evaluation_*'],
        note='All paths above identify external binary assets or cached results; they are NOT embedded in source/text/restorer/zip.')


def make_restorer(files):
    encoded = base64.b64encode(zlib.compress(json.dumps(files, ensure_ascii=False).encode(), 9)).decode()
    return '''#!/usr/bin/env python3
"""Restore the exported main/adjoint source files; stdlib only; no training."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

PAYLOAD = """'''+encoded+'''"""

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();root=args.out.resolve()
    files=json.loads(zlib.decompress(base64.b64decode(PAYLOAD)))
    # Preflight the complete bundle before writing any files.
    for name,content in files.items():
        path=root/name
        if not path.resolve().is_relative_to(root):raise ValueError('Invalid output path')
        if path.exists() and (not path.is_file() or path.read_bytes()!=content.encode('utf-8')):
            raise FileExistsError(f'Refusing to overwrite a different file: {path}')
    for name,content in files.items():
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content.encode('utf-8'))
    print(f'Restored {len(files)} files to {root}; datasets/weights/banks are not included.')

if __name__=='__main__':main()
'''


def export(out):
    out.mkdir(parents=True, exist_ok=True)
    paths=[]
    for directory in ['models','scripts','configs','tests']:
        paths += [p for p in (ROOT/directory).rglob('*') if p.is_file() and p.suffix in ['.py','.sh','.json'] and '__pycache__' not in p.parts]
    paths=sorted(paths)
    files={str(p.relative_to(ROOT)):p.read_text() for p in paths}
    # Verify static project-local imports are all supplied, including lazy imports.
    for name, content in files.items():
        if not name.endswith('.py'):continue
        tree=ast.parse(content, filename=name)
        for node in ast.walk(tree):
            modules=[node.module] if isinstance(node,ast.ImportFrom) and node.module else [x.name for x in node.names] if isinstance(node,ast.Import) else []
            for module in modules:
                if module.startswith(('models.','scripts.')):
                    rel=module.replace('.','/')
                    assert rel+'.py' in files or rel+'/__init__.py' in files, (name,module)
    versions={'python':sys.version.split()[0]}
    for package in ['torch','numpy','scipy','pandas','matplotlib','netCDF4','torch-radon']:
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]='not installed in exporter environment'
    files['README_COPY.md']=guide()
    files['ASSETS_REQUIRED.json']=json.dumps(asset_manifest(),indent=2,ensure_ascii=False)+'\n'
    files['environment_versions.json']=json.dumps(versions,indent=2)+'\n'
    metadata={name:dict(sha256=sha(content.encode()),bytes=len(content.encode()),lines=len(content.splitlines())) for name,content in files.items()}
    files['SOURCE_MANIFEST.json']=json.dumps(metadata,indent=2)+'\n'
    restorer=make_restorer(files)
    (out/'RESTORE_CODE.py').write_text(restorer)
    (out/'README_COPY.md').write_text(files['README_COPY.md'])
    (out/'ASSETS_REQUIRED.json').write_text(files['ASSETS_REQUIRED.json'])
    (out/'environment_versions.json').write_text(files['environment_versions.json'])
    (out/'SOURCE_MANIFEST.json').write_text(files['SOURCE_MANIFEST.json'])
    def concatenate(names):
        return '\n'.join('\n'+'='*88+'\nFILE: '+name+'\n'+'='*88+'\n'+files[name] for name in names)
    code_names=[name for name in files if name.endswith(('.py','.sh','.json')) and name not in ['ASSETS_REQUIRED.json','environment_versions.json','SOURCE_MANIFEST.json']]
    essential=set(RUNTIME_ENTRYPOINTS);queue=list(essential)
    while queue:
        name=queue.pop()
        if not name.endswith('.py'):continue
        for node in ast.walk(ast.parse(files[name])):
            modules=[node.module] if isinstance(node,ast.ImportFrom) and node.module else [x.name for x in node.names] if isinstance(node,ast.Import) else []
            for module in modules:
                if module.startswith(('models.','scripts.')):
                    dep=module.replace('.','/')+'.py'
                    if dep in files and dep not in essential:essential.add(dep);queue.append(dep)
    (out/'ALL_CODE.txt').write_text('READ-ONLY SOURCE LISTING: save each FILE section at its stated path. Do not execute this concatenation.\n'+concatenate(code_names))
    (out/'ESSENTIAL_CODE.txt').write_text('MAIN + ADJOINT RUNTIME SOURCE AND DEPENDENCIES: save each FILE section separately. Binary assets are NOT included.\n'+concatenate(sorted(essential)))
    (out/'CORE_METHODS_FULL.txt').write_text('FULL ORIGINAL CORE FILES: dependencies and binary assets are required to run.\n'+concatenate(CORE))
    compact=build_core_excerpt(ROOT)
    (out/'CORE_METHODS.txt').write_text(compact)
    index=['# 복사할 파일 목록','',f'- 실행 경로·의존성: {len(essential)}개. 전체 소스 파일: {len(code_names)}개. 핵심 발췌: {len(CORE)}개.',
           '- 코드 설명·실행 순서: README_COPY.md', '- 한 파일 복사 후 원래 구조로 복원: RESTORE_CODE.py',
           '- 주요 실행 소스 텍스트: ESSENTIAL_CODE.txt', '- 전체 소스 텍스트: ALL_CODE.txt', '- 짧은 핵심 발췌: CORE_METHODS.txt', '- 원본 핵심 파일 전체: CORE_METHODS_FULL.txt',
           '- 데이터/체크포인트 등 별도 자산: ASSETS_REQUIRED.json','', '|경로|구분|줄 수|','|---|---|---:|']
    index += [f'|{name}|'+('실행 경로/의존성' if name in essential else '추가 진단/검증/도구')+f'|{len(files[name].splitlines())}|' for name in code_names]
    (out/'FILE_INDEX.md').write_text('\n'.join(index)+'\n')
    zip_path=out.parent/'main_adjoint_code.zip'
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():z.writestr(name,content.encode())
    # Check that one-file copy/paste and ZIP unpack to byte-identical source.
    with tempfile.TemporaryDirectory(prefix='fm-code-export-') as tmp:
        import subprocess
        subprocess.run([sys.executable,str(out/'RESTORE_CODE.py'),'--out',tmp],check=True)
        for name,content in files.items():assert (Path(tmp)/name).read_bytes()==content.encode(),name
    with zipfile.ZipFile(zip_path) as z:
        for name,content in files.items():assert z.read(name)==content.encode(),name
    report=dict(status='verified',source_files=len(code_names),runtime_source_files=len(essential),core_files=len(CORE),compact_excerpt_lines=len(compact.splitlines()),payload_files=len(files),
                zip_bytes=zip_path.stat().st_size,restorer_bytes=(out/'RESTORE_CODE.py').stat().st_size,
                source_and_zip_and_restorer_identical=True,binaries_included=False)
    (out/'export_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'exports/main_adjoint_code')
    export(p.parse_args().out)


if __name__=='__main__':main()
