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
    c=(a.T@x@b)*math.sqrt(h*w/(ky*kx))
    return basis(h,ky,x.device)@c@basis(w,kx,x.device).T

def pool_matrix(n,k,device):
    a=torch.zeros(k,n,dtype=torch.float32)
    for i in range(k):
        start=i*n//k;stop=math.ceil((i+1)*n/k);a[i,start:stop]=1/(stop-start)
    return a.to(device)

def deterministic_pool(x,shape):
    # Exact adaptive-average windows, expressed as linear matrix products so
    # gradients through the learned calibration layer are deterministic on CUDA.
    return pool_matrix(x.shape[-2],shape[0],x.device)@x@pool_matrix(x.shape[-1],shape[1],x.device).T

def block_masks(h,w,device):
    yy=torch.arange(h,device=device)*4//h;xx=torch.arange(w,device=device)*4//w
    index=(yy[:,None]*4+xx[None,:]).reshape(-1)
    return (torch.arange(16,device=device)[:,None]==index[None,:]).float()

class Calibrated(nn.Module):
    def __init__(self,arm,stats,latent_stats):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm=arm;mean=list(stats['mean']);std=list(stats['std'])
        if arm=='calibrated_climate':mean[:2]=stats['climate_mean'];std[:2]=stats['climate_std']
        for name,values in [('mean',mean),('std',std),('latent_mean',latent_stats['mean']),('latent_std',latent_stats['std'])]:
            self.register_buffer(name,torch.tensor(values)[None,:,None,None].float())
        self.kernel=nn.Sequential(nn.Conv2d(10,16,1),nn.GELU(),nn.Conv2d(16,8,1))
        self.log_ridge=nn.Parameter(torch.zeros(9))
        self.body=nn.Sequential(nn.Conv2d(12,16,3,padding=1),nn.GroupNorm(1,16),nn.GELU(),
                               nn.Conv2d(16,16,3,padding=1),nn.GroupNorm(1,16),nn.GELU())
        self.head=nn.Conv2d(16,25,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def analyse(self,kernel_base,prior,observed,keep):
        # kernel_base and prior are constructed WITHOUT current observed values.
        n,_,h,w=kernel_base.shape
        rawclimate=kernel_base[:,4:5]*.3
        x=torch.cat((kernel_base,(prior-rawclimate)/.1),1)
        phi=self.kernel(x).flatten(2).transpose(1,2)
        phi=torch.cat((torch.ones_like(phi[:,:,:1]),phi),2)
        r=(observed-prior).flatten(1);k=keep.flatten(1).float();den=k.sum(1).clamp_min(1)
        block=block_masks(h,w,x.device)
        weight=block[None]*k[:,None]/den[:,None,None]
        gb=phi[:,None].transpose(-2,-1)@(weight[:,:,:,None]*phi[:,None])
        bb=((weight*r[:,None])[:,:,:,None]*phi[:,None]).sum(2)
        g=gb.sum(1);b=bb.sum(1)
        ridge=torch.diag_embed((F.softplus(self.log_ridge)+.01).expand(n,-1))
        a=torch.linalg.solve((g+ridge).double(),b.double().unsqueeze(-1)).squeeze(-1).float()
        pred=prior+(phi@a[:,:,None]).transpose(1,2).reshape(n,1,h,w)
        leave=torch.linalg.solve((g[:,None]-gb+ridge[:,None]).double(),(b[:,None]-bb).double().unsqueeze(-1)).squeeze(-1).float()
        held=(phi[:,None]*leave[:,:,None]).sum(-1)
        score=((held-r[:,None]).abs()*weight).sum((1,2))
        return pred,score,leave

    def forward(self,features,climate_pair,p0,keep,observed,latent,kernel_base,prior_cams,prior_climate):
        prior=prior_climate if self.arm=='calibrated_climate' else prior_cams
        if self.arm=='cams_unconditioned':posterior=prior;score=torch.zeros(features.shape[0],device=features.device)
        else:
            posterior,score,_=self.analyse(kernel_base,prior,observed,keep)
            if self.arm=='cams_no_cv':score=torch.zeros_like(score)
        if self.arm=='calibrated_climate':features=torch.cat((climate_pair,features[:,2:]),1)
        context=(features-self.mean)/self.std
        state=(posterior-p0.to(posterior.dtype))/.1
        reliability=(score[:,None,None,None]/.1).expand_as(state)
        h,w=context.shape[-2:];f=torch.cat((context,state,reliability),1)
        f=deterministic_pool(f,(math.ceil(h/8),math.ceil(w/8)))
        coefficient=lift(self.head(self.body(f)),h,w)
        latent=(latent-self.latent_mean)/self.latent_std
        delta=coefficient[:,24:25]+(coefficient[:,:24]*latent).sum(1,keepdim=True)/math.sqrt(24)
        return torch.where(keep,observed.to(p0.dtype),p0+delta.to(p0.dtype))
