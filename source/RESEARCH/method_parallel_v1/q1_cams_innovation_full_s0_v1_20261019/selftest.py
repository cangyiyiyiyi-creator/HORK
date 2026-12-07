import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from common import HERE, CACHE, ARMS, REGIONS, sha, write
import data as D
from model import Reconstruction
from stopping import EarlyStopping
from research_v3.q1_method import TEMPORAL_CHANNELS,SEASON_CHANNELS

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cache',action='store_true');args=parser.parse_args()
    torch.set_num_threads(2);checks=[];rng=np.random.default_rng(0)
    xs=rng.normal(size=(8,40,40)).astype('float32');xs[1]=(rng.random((40,40))>.5)
    prior=rng.normal(size=(40,40)).astype('float32');f=D.innovation_features(prior,xs)
    changed=xs.copy();changed[0][xs[1]==0]+=100
    assert np.array_equal(f,D.innovation_features(prior,changed));checks.append('innovation ignores unobserved values')
    zero=xs.copy();zero[1]=0;fz=D.innovation_features(prior,zero)
    assert np.array_equal(fz[0],fz[1]) and not fz[2].any();checks.append('zero-support prior fallback')
    inputs=[torch.from_numpy(xs[None]),torch.randn(1,TEMPORAL_CHANNELS,40,40),
            torch.randn(1,SEASON_CHANNELS,40,40),torch.from_numpy(f[None])]
    states=[];parameters=[]
    for arm in ARMS:
        torch.manual_seed(0);model=Reconstruction(arm);states.append(model.state_dict())
        parameters.append(sum(p.numel() for p in model.parameters()))
        pred=model(*inputs);mask=inputs[0][:,1:2]>.5
        assert torch.equal(pred[mask],inputs[0][:,:1][mask]);assert torch.isfinite(pred).all()
        pred[~mask].abs().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        checks.append(arm+' finite forward/backward and observed copy')
    assert len(set(parameters))==1
    assert all(all(torch.equal(states[0][k],s[k]) for k in states[0]) for s in states[1:])
    checks.append('all initialization tensors and parameter counts identical')
    # Exercise exact patience boundary including ties and reset.
    stop=EarlyStopping(4)
    for step,v in ((0,1.),(200,.9),(400,.9),(600,.91),(800,.91)):
        _,halt=stop.update(v,step);assert not halt
    assert stop.update(.92,1000)==(False,True) and stop.best_step==200
    reset=EarlyStopping(4)
    for step,v in ((0,1.),(200,1.),(400,.99),(600,.99)):
        reset.update(v,step)
    assert reset.bad==1 and reset.best_step==400
    checks.append('strict improvement, patience four, step0 and reset boundaries')
    try: D.bridge_fit(None,np.array(['2024-01-01'],dtype='datetime64[D]'),None,None,None,np.array([True]))
    except ValueError:pass
    else:raise AssertionError('dev bridge allowed')
    checks.append('bridge refuses dev fitting')
    from research_v2.multiyear_method import make_multiyear_case
    dates=np.arange(np.datetime64('2022-01-01'),np.datetime64('2022-02-15'))
    field=np.exp(rng.normal(0,.2,(len(dates),40,40))).astype('float32');field[21,::2,::2]=np.nan
    count=np.ones_like(field);qa=np.ones_like(field);cloud=np.zeros_like(field);clim=np.zeros_like(field)
    lat=np.linspace(30,32,40);lon=np.linspace(110,112,40)
    def make(a):return make_multiyear_case(a,count,qa,cloud,dates,lat,lon,clim,20,21,'train')
    original=make(field);mutated=field.copy();mutated[20][original['miss'][0].numpy()]*=3;mutated[22:]*=5;other=make(mutated)
    for k in ('xs','xt','xc'):assert torch.equal(original[k],other[k])
    assert not torch.equal(original['y'],other['y']);checks.append('upstream hidden and future input invariance')
    mapped,edge,_=D.read_cams('2022-01-01',np.array([27.025,33.975],dtype='float32'),np.array([115.025,122.975],dtype='float32'))
    assert np.isfinite(mapped).all() and edge>0;checks.append('float32 edge regression')
    # Loader must select only climate features even when stored CAMS is changed.
    with tempfile.TemporaryDirectory() as temp:
        previous=D.CACHE;D.CACHE=Path(temp)
        try:
            target=Path(temp)/'case.npz'
            arrays={k:original[k].numpy() for k in ('xs','xt','xc','y','miss')}
            arrays.update(extra=f,extra_climate=D.innovation_features(prior,arrays['xs']))
            np.savez(target,**arrays)
            row={'file':target.name,'sha256':sha(target)}
            before=D.Cases([row],climate_only=True)[0]
            arrays['extra']+=100;np.savez(target,**arrays);row['sha256']=sha(target)
            after=D.Cases([row],climate_only=True)[0]
            assert torch.equal(before['extra'],after['extra'])
            from research_v2.train_multiyear_fusion import sample_patch
            sample_patch(after,40,rng)
        finally:D.CACHE=previous
    checks.append('climate-only loader independent of stored CAMS and sampler-compatible')
    if args.cache:
        m=json.loads((CACHE/'manifest.json').read_text())
        for region in REGIONS:
            assert m['regions'][region]['real_hidden_intervention_pass']=={'train':True,'dev':True}
            for split in ('train','dev'):
                rows=[r for r in m['records'] if r['region']==region and r['split']==split]
                if not rows:raise AssertionError('empty group')
                sample=D.Cases(rows)[0];assert sample['base'].shape==sample['xs'].shape[-2:]
                from research_v2.train_multiyear_fusion import sample_patch
                sample_patch(sample,40,rng)
        assert all(r['date'][:4] in ('2022','2023') if r['split']=='train' else r['date'][:4]=='2024' for r in m['records'])
        checks.append('all real region/split leakage and cached sampler gates; no 2025')
    write(HERE/('SELFTEST_CACHE.json' if args.cache else 'SELFTEST.json'),
          {'pass':True,'checks':checks,'parameters_per_arm':parameters[0]})
    print(json.dumps({'pass':True,'cache':args.cache,'n_checks':len(checks),'parameters':parameters[0]}),flush=True)

if __name__=='__main__':main()
