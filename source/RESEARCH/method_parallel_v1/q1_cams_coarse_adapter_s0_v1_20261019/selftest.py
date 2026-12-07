import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import json
import numpy as np
import torch
from common import HERE,TRAIN_ARMS,write,frozen_teacher
from model import Correction,low_project
from data import features

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cuda',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2);rng=np.random.default_rng(0);checks=[]
    stats={'mean':[0.]*10,'std':[1.]*10,'climate_mean':[0.,0.],'climate_std':[1.,1.]}
    f=torch.randn(2,10,40,48);cp=torch.randn(2,2,40,48)
    keep=torch.rand(2,1,40,48)>.5;obs=torch.randn(2,1,40,48)
    p0=torch.where(keep,obs.double(),torch.randn(2,1,40,48,dtype=torch.float64))
    states=[];counts=[]
    for arm in TRAIN_ARMS:
        torch.manual_seed(0);m=Correction(arm,stats)
        states.append({k:v.detach().clone() for k,v in m.named_parameters()});counts.append(sum(p.numel() for p in m.parameters()))
        out=m(f,cp,p0,keep,obs);assert torch.equal(out,p0)
        opt=torch.optim.Adam(m.parameters(),lr=1e-3);loss=out[~keep].square().mean();loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters());opt.step()
        out=m(f,cp,p0,keep,obs)
        assert torch.equal(out[keep],obs.double()[keep]) and torch.isfinite(out).all()
        if arm!='cams_fine':
            d=m.delta(f,cp);err=float((d-low_project(d)).abs().max().detach())
            assert err<2e-5*float(d.abs().max().detach())+1e-8,(arm,err)
        if arm in ('satellite_coarse','climate_coarse'):
            modified=f.clone();modified[:,:2]+=100
            assert torch.equal(m.delta(f,cp),m.delta(modified,cp))
        checks.append(arm+': zero teacher identity, finite learning, observed copy, source/frequency gates')
    assert len(set(counts))==1
    assert all(all(torch.equal(states[0][k],s[k]) for k in states[0]) for s in states[1:])
    checks.append('all adapters identical trainable parameter count and initial tensors')
    teacher=frozen_teacher();assert all(not p.requires_grad for p in teacher.parameters())
    checks.append('teacher parameters frozen')
    xs=rng.normal(size=(8,40,48)).astype('float32');xs[1]=(rng.random((40,48))>.5)
    xt=rng.normal(size=(26,40,48)).astype('float32');xc=rng.normal(size=(9,40,48)).astype('float32')
    extra=rng.normal(size=(3,40,48)).astype('float32');ec=extra.copy()
    p=rng.normal(size=(40,48));raw=rng.normal(size=(40,48))
    ff,cc=features(xs,xt,xc,extra,ec,p,raw)
    changed=xs.copy();changed[0][xs[1]==0]+=100
    a,b=features(changed,xt,xc,extra,ec,p,raw)
    assert np.array_equal(ff,a) and np.array_equal(cc,b)
    checks.append('observation innovation ignores hidden values')
    assert not np.array_equal(ff[4][xs[1]>.5],np.zeros_like(ff[4][xs[1]>.5]))
    checks.append('pre-copy raw innovation is not forced to zero')
    if args.cuda:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
        model=Correction('cams_coarse',stats).cuda()
        output=model(f.cuda(),cp.cuda(),p0.cuda(),keep.cuda(),obs.cuda())
        output.square().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        checks.append('deterministic CUDA full correction forward/backward')
    write(HERE/('GPU_SMOKE.json' if args.cuda else 'SELFTEST.json'),{'pass':True,'checks':checks,'trainable_parameters_per_adapter':counts[0]})
    print(json.dumps({'pass':True,'n_checks':len(checks),'adapter_parameters':counts[0]}),flush=True)

if __name__=='__main__':main()
