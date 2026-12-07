import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from common import HERE,ARMS,write
from model import Calibrated,block_masks,deterministic_pool
from data import kernel_features

def main():
    torch.set_num_threads(2);torch.manual_seed(7);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    f=torch.randn(2,10,24,32,device='cuda');cp=torch.randn(2,2,24,32,device='cuda')
    keep=torch.rand(2,1,24,32,device='cuda')>.5;obs=torch.randn(2,1,24,32,device='cuda')
    p0=torch.where(keep,obs.double(),torch.randn(2,1,24,32,device='cuda',dtype=torch.float64))
    latent=torch.randn(2,24,24,32,device='cuda');kb=torch.randn(2,9,24,32,device='cuda')
    prior=torch.randn(2,1,24,32,device='cuda');pc=torch.randn_like(prior)
    stats={'mean':[0.]*10,'std':[1.]*10,'climate_mean':[0.,0.],'climate_std':[1.,1.]};ls={'mean':[0.]*24,'std':[1.]*24}
    states=[];counts=[];checks=[]
    a=torch.randn(2,3,23,31,requires_grad=True);b=a.detach().clone().requires_grad_()
    x=deterministic_pool(a,(3,4));y=torch.nn.functional.adaptive_avg_pool2d(b,(3,4))
    assert (x-y).abs().max()<1e-6
    x.square().sum().backward();y.square().sum().backward()
    assert (a.grad-b.grad).abs().max()<1e-6
    checks.append('deterministic pool matches adaptive average forward and backward')
    for arm in ARMS:
        torch.manual_seed(0);m=Calibrated(arm,stats,ls).cuda();states.append({k:v.detach().clone() for k,v in m.named_parameters()})
        counts.append(sum(v.numel() for v in m.parameters()))
        args=(f,cp,p0,keep,obs,latent,kb,prior,pc);out=m(*args);assert torch.equal(out,p0)
        out[~keep].square().mean().backward()
        assert all(v.grad is None or torch.isfinite(v.grad).all() for v in m.parameters())
        assert m.head.weight.grad.abs().sum()>0
        torch.optim.Adam(m.parameters(),lr=.001).step();out=m(*args)
        assert torch.equal(out[keep],obs.double()[keep])
        changed=obs.clone();changed[~keep]+=100
        assert torch.equal(out,m(f,cp,p0,keep,changed,latent,kb,prior,pc))
        if arm=='calibrated_climate':
            ff=f.clone();ff[:,:2]+=100
            assert torch.equal(out,m(ff,cp,p0,keep,obs,latent,kb,prior+100,pc))
        _,_,leave=m.analyse(kb,prior,obs,keep)
        changed=obs.clone();block=block_masks(24,32,'cuda')[0].reshape(1,1,24,32).bool()
        changed+=block*2
        _,_,leave2=m.analyse(kb,prior,changed,keep)
        assert (leave[:,0]-leave2[:,0]).abs().max()<2e-5
        a,b,_=m.analyse(kb,prior,obs,torch.zeros_like(keep));assert torch.isfinite(a).all() and torch.isfinite(b).all()
        checks.append(arm+': identity, learning, intervention, honest held-block coefficients, no-observation fallback')
    assert len(set(counts))==1
    assert all(all(torch.equal(states[0][key],s[key]) for key in states[0]) for s in states)
    rng=np.random.default_rng(0);xt=rng.normal(size=(26,24,32)).astype('float32');xt[19:26]=rng.random((7,24,32))>.5
    climate=np.zeros((24,32),dtype='float32');annual=np.zeros((2,24,32),dtype='float32')
    a=kernel_features(xt,climate,annual,np.linspace(27,28,24),np.linspace(101,102,32));modified=xt.copy()
    modified[12:19][xt[19:26]<.5]+=100
    b=kernel_features(modified,climate,annual,np.linspace(27,28,24),np.linspace(101,102,32))
    assert np.array_equal(a,b)
    checks.append('kernel ignores history fallbacks that can depend on current observed shift')
    write(HERE/'SELFTEST.json',{'pass':True,'checks':checks,'parameters':counts[0]})
    print({'pass':True,'checks':len(checks),'parameters':counts[0]},flush=True)

if __name__=='__main__':main()
