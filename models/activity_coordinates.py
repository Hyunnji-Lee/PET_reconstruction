"""Fixed linear activity coordinates and rectified OSEM source."""
import numpy as np

# 고정 scale(기본6)로만 나눈다. 영상별 min/max나 GT 통계로 정규화하지 않는다.
def encode_activity(x,kind='linear',scale=6.):
    if kind!='linear':raise ValueError('Only linear activity coordinates are supported')
    return x/scale

def encode_numpy(x,kind='linear',scale=6.):
    if kind!='linear':raise ValueError('Only linear activity coordinates are supported')
    return (x/np.float32(scale)).astype(np.float32)

# 모델 좌표 z를 물리 활동도 x=scale*z로 복원한다. 추론에서도 GT가 필요 없다.
def decode_activity(z,kind='linear',scale=6.,nonnegative=True):
    if kind!='linear':raise ValueError('Only linear activity coordinates are supported')
    x=z*scale
    return x.clamp_min(0) if nonnegative else x

# 활동도 단위에서 OSEM+sigma*noise를 비음수화한 뒤 정규화한다.
# 순수 Gaussian source가 아니라 관측에 의존하는 rectified source다.
def physical_source(activity,noise,std=1.,kind='linear',scale=6.):
    return encode_activity((activity+std*noise).clamp_min(0),kind,scale)
