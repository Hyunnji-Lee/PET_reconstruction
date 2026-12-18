"""Generate a compact reading excerpt without changing experiment code."""
import ast
import textwrap


def build_core_excerpt(root):
    sections=[]

    def excerpt(path,names):
        source=(root/path).read_text();tree=ast.parse(source)
        nodes={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        code='\n\n'.join(ast.get_source_segment(source,nodes[name]) for name in names)
        sections.append((path+' :: '+', '.join(names),code))

    # Only source construction and condition preprocessing; the active transform is linear.
    excerpt('models/activity_coordinates.py',['encode_activity','decode_activity','physical_source'])
    excerpt('scripts/training/train_conditional_fm.py',['prepare_condition'])

    excerpt('scripts/training/train_conditional_fm.py',['flow_matching_loss'])
    excerpt('models/qoi_directional.py',['static_basis','metric_terms'])
    excerpt('models/qoi_boundary_metric.py',['boundary_terms','BoundaryMetric'])
    excerpt('scripts/training/run_qoi_boundary_contrast.py',['patch_bank'])
    excerpt('models/qoi_directional.py',['relative_adjoint_basis'])

    # The GT-adjoint and teacher-static arms differ from the clamped teacher adjoint.
    path='scripts/training/build_qoi_directional_factorial_bank.py';source=(root/path).read_text()
    start=source.index('            gbasis=torch.stack')
    end=source.index('            with torch.no_grad():\n                residual=',start)
    sections.append((path+' :: GT-adjoint / teacher-static inner-loop excerpt',textwrap.dedent(source[start:end]).rstrip()))

    header='''메인·adjoint 핵심 로직 발췌 — 설명/검토/복붙용

이 파일은 실행용 전체 프로그램이 아니라 현재 실험의 핵심 부분을 읽기 위한 발췌다.
원본 소스의 함수/문장을 사용하며 실제 학습·평가 코드와 checkpoint를 변경하지 않는다.
전체 실행에는 데이터·모델·OSEM 의존성과 학습 진입점이 추가로 필요하다.
핵심 파일 전체: CORE_METHODS_FULL.txt
실행 의존성 포함 소스: ESSENTIAL_CODE.txt / main_adjoint_code.zip

현재 설정
- 선형 영상 좌표 x/6, OSEM 조건, source=max(OSEM+N(0,1),0)/6.
- z_t=(1-t)z0+t*z1, u=z1-z0, error=v_theta-u.
- 모델 입력은 [z_t,OSEM/6]와 sinogram/count/time. ROI는 추론 입력이 아니다.
- 동일 base32 U-Net; 전체 backbone은 models/conditional_fm.py에 있다.
- A: pixel MSE. B: pixel MSE+lambda*boundary.
- C: (1-rho)*pixel MSE+rho*qoi. D: C+lambda*boundary.
- rho=0.0007315915465, lambda=0.0011188722172.
- 경계 방향은 train GT로 만든 고정 bank에서 case/update마다8개 선택한다.
- Adjoint: frozen teacher, Euler8, 시간bin .125/.375/.625/.875; bank는미리계산후detach.
- GT-adjoint는 raw endpoint Jacobian, teacher-adjoint는 nonnegative endpoint Jacobian.
- 학습 중 bank는 case/time으로 조회하고 metric_terms로 투영한다. 시간 가중은 사용하지 않는다.
- 파일 I/O, calibration loop, launcher, optimizer/checkpoint 관리와 평가/그림은전체본에있다.

'''
    return header+'\n\n'.join('='*78+'\nSOURCE: '+name+'\n'+'='*78+'\n'+code for name,code in sections)+'\n'
