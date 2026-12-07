import math
import torch
from torch import nn
import torch.nn.functional as F
from common import TRAIN_ARMS

def basis(n,k,device):
    # Fixed orthonormal DCT-II basis. CPU float64 construction avoids GPU cos
    # implementation differences; this is not learned and carries no labels.
    i=torch.arange(n,dtype=torch.float64)[:,None]
    j=torch.arange(k,dtype=torch.float64)[None,:]
    b=torch.cos(math.pi*(i+.5)*j/n)*math.sqrt(2/n);b[:,0]/=math.sqrt(2)
    return b.float().to(device)

def low_project(x):
    h,w=x.shape[-2:];ky=min(h,math.ceil(h/8));kx=min(w,math.ceil(w/8))
    by=basis(h,ky,x.device);bx=basis(w,kx,x.device)
    raw=x[:,0]
    return (by@(by.T@raw@bx)@bx.T)[:,None]

def lift_coarse(x,h,w):
    ky,kx=x.shape[-2:]
    by=basis(ky,ky,x.device);bx=basis(kx,kx,x.device)
    coefficient=(by.T@x[:,0]@bx)*math.sqrt(h*w/(ky*kx))
    return (basis(h,ky,x.device)@coefficient@basis(w,kx,x.device).T)[:,None]

class Correction(nn.Module):
    def __init__(self,arm,statistics):
        super().__init__()
        if arm not in TRAIN_ARMS:raise ValueError(arm)
        self.arm=arm
        mean=list(statistics['mean']);std=list(statistics['std'])
        if arm=='climate_coarse':mean[:2]=statistics['climate_mean'];std[:2]=statistics['climate_std']
        self.register_buffer('mean',torch.tensor(mean)[None,:,None,None].float())
        self.register_buffer('std',torch.tensor(std)[None,:,None,None].float())
        self.body=nn.Sequential(nn.Conv2d(10,16,3,padding=1),nn.GroupNorm(1,16),nn.GELU(),
                                nn.Conv2d(16,16,3,padding=1),nn.GroupNorm(1,16),nn.GELU())
        self.head=nn.Conv2d(16,1,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def delta(self,features,climate_pair):
        if self.arm=='climate_coarse':features=torch.cat((climate_pair,features[:,2:]),1)
        f=(features-self.mean)/self.std
        if self.arm=='satellite_coarse':f=torch.cat((torch.zeros_like(f[:,:2]),f[:,2:]),1)
        h,w=f.shape[-2:]
        if self.arm!='cams_fine':f=F.adaptive_avg_pool2d(f,(math.ceil(h/8),math.ceil(w/8)))
        d=self.head(self.body(f))
        if self.arm!='cams_fine':
            d=lift_coarse(d,h,w)
        return d

    def forward(self,features,climate_pair,p0,keep,observed):
        latent=p0+self.delta(features,climate_pair).to(p0.dtype)
        return torch.where(keep,observed.to(p0.dtype),latent)
