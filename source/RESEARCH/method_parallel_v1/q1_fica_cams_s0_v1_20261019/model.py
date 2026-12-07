import math
import torch
from torch import nn
import torch.nn.functional as F
from common import ARMS

def basis(n,k,device):
    i=torch.arange(n,dtype=torch.float64)[:,None];j=torch.arange(k,dtype=torch.float64)[None,:]
    b=torch.cos(math.pi*(i+.5)*j/n)*math.sqrt(2/n);b[:,0]/=math.sqrt(2)
    return b.float().to(device)

def lift(x,h,w):
    ky,kx=x.shape[-2:];a=basis(ky,ky,x.device);b=basis(kx,kx,x.device)
    coefficient=(a.T@x@b)*math.sqrt(h*w/(ky*kx))
    return basis(h,ky,x.device)@coefficient@basis(w,kx,x.device).T

class Fica(nn.Module):
    def __init__(self,arm,stats,latent_stats):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm
        self.register_buffer('mean',torch.tensor(stats['mean'])[None,:,None,None].float())
        self.register_buffer('std',torch.tensor(stats['std'])[None,:,None,None].float())
        self.register_buffer('latent_mean',torch.tensor(latent_stats['mean'])[None,:,None,None].float())
        self.register_buffer('latent_std',torch.tensor(latent_stats['std'])[None,:,None,None].float())
        self.body=nn.Sequential(nn.Conv2d(10,16,3,padding=1),nn.GroupNorm(1,16),nn.GELU(),
                               nn.Conv2d(16,16,3,padding=1),nn.GroupNorm(1,16),nn.GELU())
        self.head=nn.Conv2d(16,25,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def delta(self,features,latent):
        f=(features-self.mean)/self.std
        if self.arm=='satellite_fica':f=torch.cat((torch.zeros_like(f[:,:2]),f[:,2:]),1)
        h,w=f.shape[-2:];f=F.adaptive_avg_pool2d(f,(math.ceil(h/8),math.ceil(w/8)))
        coefficients=lift(self.head(self.body(f)),h,w);gamma=coefficients[:,:24];beta=coefficients[:,24:25]
        if self.arm=='cams_additive':return beta
        if self.arm=='cams_global':gamma=gamma.mean((-2,-1),keepdim=True)
        normalized=(latent-self.latent_mean)/self.latent_std
        return beta+(gamma*normalized).sum(1,keepdim=True)/math.sqrt(24)

    def forward(self,features,climate_pair,p0,keep,observed,latent):
        delta=self.delta(features,latent)
        return torch.where(keep,observed.to(p0.dtype),p0+delta.to(p0.dtype))
