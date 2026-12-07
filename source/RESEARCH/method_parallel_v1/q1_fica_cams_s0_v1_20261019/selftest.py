import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from common import HERE,ARMS,write
from model import Fica

def main():
    torch.set_num_threads(2);torch.manual_seed(7);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    f=torch.randn(2,10,40,48,device='cuda');cp=torch.randn(2,2,40,48,device='cuda')
    keep=torch.rand(2,1,40,48,device='cuda')>.5;obs=torch.randn(2,1,40,48,device='cuda')
    p0=torch.where(keep,obs.double(),torch.randn(2,1,40,48,device='cuda',dtype=torch.float64))
    latent=torch.randn(2,24,40,48,device='cuda')
    stats={'mean':[0.]*10,'std':[1.]*10};ls={'mean':[0.]*24,'std':[1.]*24}
    states=[];counts=[];checks=[]
    for arm in ARMS:
        torch.manual_seed(0);m=Fica(arm,stats,ls).cuda();states.append({k:v.detach().clone() for k,v in m.named_parameters()})
        counts.append(sum(v.numel() for v in m.parameters()))
        args=(f,cp,p0,keep,obs,latent);out=m(*args);assert torch.equal(out,p0)
        out[~keep].square().mean().backward()
        assert all(v.grad is None or torch.isfinite(v.grad).all() for v in m.parameters())
        assert m.head.weight.grad.abs().sum()>0
        if arm=='cams_additive':assert m.head.weight.grad[:24].abs().sum()==0
        torch.optim.Adam(m.parameters(),lr=.001).step();out=m(*args)
        assert torch.equal(out[keep],obs.double()[keep])
        changed=obs.clone();changed[~keep]+=100
        assert torch.equal(out,m(f,cp,p0,keep,changed,latent))
        if arm=='satellite_fica':
            ff=f.clone();ff[:,:2]+=100
            assert torch.equal(out,m(ff,cp,p0,keep,obs,latent))
        if arm=='cams_additive':assert torch.equal(out,m(f,cp,p0,keep,obs,latent+100))
        checks.append(arm+': exact teacher, finite gradients, copy and intervention gates')
    assert len(set(counts))==1
    assert all(all(torch.equal(states[0][key],s[key]) for key in states[0]) for s in states)
    checks.append('identical registered initialization/count; effective ablation parameters disclosed')
    write(HERE/'SELFTEST.json',{'pass':True,'checks':checks,'parameters':counts[0]})
    print({'pass':True,'checks':len(checks),'parameters':counts[0]},flush=True)

if __name__=='__main__':main()
