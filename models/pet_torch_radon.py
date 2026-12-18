"""128-grid TorchRadon PET operator, with explicit physical units.

P is line integration in pixel units; A = exposure * transmission * spacing * P B.
The optional sparse realization is obtained from TorchRadon impulse responses.
Its transpose is an actual discrete transpose, unlike an assumed backprojector.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F


class TorchRadonPET:
    def __init__(self, device='cuda:0', size=128, views=90, fov_mm=217., fwhm_mm=4.):
        from torch_radon import Radon
        self.device=torch.device(device);self.size=size;self.views=views
        self.spacing=fov_mm/size
        # Radon negates the public angles internally. Use the existing simulator's
        # detector convention s=x*cos(angle)+y*sin(angle) in row-down coordinates.
        self.radon=Radon(size,-np.arange(views,dtype=np.float32)*np.pi/views,
                         det_count=size,det_spacing=1.,clip_to_circle=False)
        # FWHM(mm)을 pixel 단위 sigma로 바꿔 PSF kernel을 만든다. 활동도 GT 자체는 바꾸지 않는다.
        sigma=fwhm_mm/(math.sqrt(8*math.log(2))*self.spacing)
        radius=math.ceil(4*sigma)
        t=torch.arange(-radius,radius+1,device=self.device,dtype=torch.float32)
        kernel=torch.exp(-.5*(t/sigma)**2);kernel/=kernel.sum()
        self.kernel=(kernel[:,None]*kernel[None,:])[None,None]
        self.radius=radius;self.matrix=None;self.matrix_t=None;self.subsets={}

    # P:[views*detectors,H*W]. transpose를 실제 이산 전치로 저장해 forward/adjoint를 맞춘다.
    def load_matrix(self,path):
        self.matrix=torch.load(path,map_location=self.device,weights_only=False).coalesce()
        if tuple(self.matrix.shape)!=(self.views*self.size,self.size**2):raise ValueError('Projection matrix geometry mismatch')
        self.matrix_t=self.matrix.transpose(0,1).coalesce();self.subsets={}
        return self

    def blur(self,x):return F.conv2d(x,self.kernel,padding=self.radius)

    def project_native(self,x):return self.radon.forward(x)

    def backproject_native(self,y):return self.radon.backprojection(y)

    def project(self,x):
        if self.matrix is None:return self.project_native(x)
        return torch.sparse.mm(self.matrix,x.flatten(1).T).T.reshape(-1,1,self.views,self.size)

    def backproject(self,y):
        if self.matrix_t is None:return self.backproject_native(y)
        return torch.sparse.mm(self.matrix_t,y.flatten(1).T).T.reshape(-1,1,self.size,self.size)

    @torch.no_grad()
    def materialize(self,batch_size=128):
        """Extract a sparse P from the native CUDA forward; do not threshold values."""
        indices=[];values=[];pixels=self.size**2
        for start in range(0,pixels,batch_size):
            count=min(batch_size,pixels-start)
            x=torch.zeros(count,pixels,device=self.device)
            x[torch.arange(count,device=self.device),start+torch.arange(count,device=self.device)]=1
            y=self.project_native(x.reshape(count,1,self.size,self.size)).flatten(1)
            col,row=torch.where(y!=0)
            indices.append(torch.stack([row,col+start]));values.append(y[col,row])
        self.matrix=torch.sparse_coo_tensor(torch.cat(indices,1),torch.cat(values),
                    (self.views*self.size,pixels),device=self.device).coalesce()
        self.matrix_t=self.matrix.transpose(0,1).coalesce()
        return self.matrix

    # mu의 단위는 cm^-1이므로 ray 길이 spacing(mm)을10으로 나눠 감쇠를 계산한다.
    def transmission(self,mu):return torch.exp(-self.project(mu)*(self.spacing/10.))

    # A*x = exposure * transmission * spacing * P * PSF(x). 반환은 기대 측정 count다.
    def forward(self,x,transmission,exposure):
        return self.project(self.blur(x))*self.spacing*transmission*exposure

    # PET 선형 연산자의 A^T다. 정량 민감도를 운반하는 teacher ODE adjoint와는 구분한다.
    def adjoint(self,y,transmission,exposure):
        return self.blur(self.backproject(y*transmission*exposure))*self.spacing

    # 각도를 interleaved subset으로 나눈다. subset별 P와 P^T를 짝으로 보관한다.
    def subset_matrices(self,count):
        if self.matrix is None:raise ValueError('Exact OSEM requires sparse realization')
        if self.views%count:raise ValueError('Subset count must divide views')
        if count not in self.subsets:
            ij=self.matrix.indices();v=self.matrix.values();view=ij[0]//self.size
            result=[]
            for s in range(count):
                keep=view%count==s
                row=(view[keep]//count)*self.size+ij[0,keep]%self.size
                a=torch.sparse_coo_tensor(torch.stack([row,ij[1,keep]]),v[keep],
                    (self.views//count*self.size,self.size**2),device=self.device).coalesce()
                result.append((a,a.transpose(0,1).coalesce()))
            self.subsets[count]=result
        return self.subsets[count]

    @torch.no_grad()
    def osem(self,y,transmission,exposure,iterations=40,subsets=6,checkpoints=(1,2,5,10,20,40)):
        pairs=self.subset_matrices(subsets)
        def p(a,x):return torch.sparse.mm(a,x.flatten(1).T).T
        def pt(at,z):return self.blur(torch.sparse.mm(at,z.T).T.reshape(-1,1,self.size,self.size))
        scale=transmission*exposure*self.spacing
        weights=[scale[:,:,s::subsets].flatten(1) for s in range(subsets)]
        obs=[y[:,:,s::subsets].flatten(1) for s in range(subsets)]
        # subset별 A_s^T*1을 미리 계산하고 0분모를 막는다.
        sensitivity=[pt(at,w).clamp_min(1e-12) for (a,at),w in zip(pairs,weights)]
        # Fixed positive initialization; never use ROI or GT activity intensities.
        x=torch.ones(y.shape[0],1,self.size,self.size,device=y.device)
        saved={}
        for it in range(1,iterations+1):
            for (a,at),w,target,sens in zip(pairs,weights,obs,sensitivity):
                # Poisson OSEM 곱셈 갱신: x <- x * A_s^T[y_s/(A_s*x)] / (A_s^T*1).
                mean=p(a,self.blur(x))*w
                correction=pt(at,(target/mean.clamp_min(1e-8))*w)
                x*=correction/sens
            if it in checkpoints:saved[it]=x.clone()
        return saved
