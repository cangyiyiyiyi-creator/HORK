import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import collections
import datetime as dt
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

P = Path(__file__).resolve().parent
ROOT = next(x for x in P.parents if (x/'research_v3').is_dir())
OLD = ROOT/'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
sys.path.insert(0, str(OLD))
from models import HOKRHier
from model_swj import HOKRSWJ
import common as old

KEYS = ('features','climate_pair','p0','keep','observed','latent',
        'kernel_base','prior_cams','prior_climate')
ARMS = ('A0','A1','A2')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

def save(name,v):
    with (P/name).open('x') as f: json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)

def status(v):
    v['utc']=dt.datetime.now(dt.timezone.utc).isoformat()
    (P/'RUN_STATUS.json').write_text(json.dumps(v,ensure_ascii=False,indent=2))
    print(json.dumps(v),flush=True)

def verify():
    f=json.loads((P/'FREEZE.json').read_text())
    for r in f['files']:
        assert sha(r['path'])==r['sha256'],r['path']
    return f

class Store:
    def __init__(self):
        self.cache=collections.OrderedDict()
        self.kernel=json.loads((old.KERNEL/'KERNEL_FREEZE.json').read_text())['files']
    def get(self,r):
        name=r['file']
        if name not in self.cache:
            p=OLD/'cache_s0'/name
            assert sha(p)==r['sha256'],p
            with np.load(p,allow_pickle=False) as z: d={k:z[k].copy() for k in z.files}
            p=old.KERNEL_CACHE/name
            assert sha(p)==self.kernel[name],p
            with np.load(p,allow_pickle=False) as z: d.update({k:z[k].copy() for k in z.files})
            k=d['keep'].astype(bool);q=d['miss'].astype(bool)
            assert not (k&q).any() and q.any() and k.any()
            assert all(np.isfinite(d[x]).all() for x in KEYS)
            assert np.isfinite(d['y'][q]).all()
            self.cache[name]=d
        self.cache.move_to_end(name)
        while len(self.cache)>96: self.cache.popitem(last=False)
        return self.cache[name]

def batch(store,rows):
    vals=[store.get(r) for r in rows]
    return {k:torch.from_numpy(np.stack([v[k] for v in vals])).cuda() for k in KEYS+('y','miss')}

def make(arm,man):
    if arm=='A0': return HOKRHier('cams_hidden',man['statistics'],man['latent_statistics']).cuda()
    return HOKRSWJ('cams_hidden',man['statistics'],man['latent_statistics'],shuffled=arm=='A2').cuda()

def setup():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required, never CPU fallback')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(0);np.random.seed(0)

def preflight(store,train,man):
    setup()
    b=batch(store,[train[0]]*4)
    evidence={}
    init=None
    for arm in ARMS:
        torch.manual_seed(0);m=make(arm,man)
        if init is None: init={k:v.detach().clone() for k,v in m.state_dict().items()}
        m.load_state_dict(init)
        m.capture_diagnostics=True
        p=m(*(b[k] for k in KEYS))
        assert torch.isfinite(p).all() and torch.equal(p[b['keep'].bool()],b['observed'][b['keep'].bool()])
        loss=(p-b['y']).abs()[b['miss'].bool()].mean()
        loss.backward()
        head_grad=float(m.head.weight.grad.norm())
        assert head_grad>0
        m.zero_grad(set_to_none=True)
        post,_,_=m.analyse(b['kernel_base'],b['prior_cams'],b['observed'],b['keep'])
        probe=post.square().mean();probe.backward()
        grads={n:float(p.grad.norm()) for n,p in m.named_parameters()
               if n in ('kernel.0.weight','local_log_ridge','local_gain') and p.grad is not None}
        assert len(grads)==3 and min(grads.values())>0,grads
        diagnostic=getattr(m,'last_diagnostics',{})
        if arm!='A0':
            assert diagnostic['relative_solve_residual']<1e-4,diagnostic
            assert diagnostic['correction_abs_mean']>0,diagnostic
        m.capture_diagnostics=False
        times=[];torch.cuda.reset_peak_memory_stats()
        for i in range(60):
            m.zero_grad(set_to_none=True);torch.cuda.synchronize();t=time.monotonic()
            p=m(*(b[k] for k in KEYS));p.square().mean().backward();torch.cuda.synchronize()
            if i>=10:times.append(time.monotonic()-t)
        evidence[arm]={'step_mean':float(np.mean(times)),'step_p95':float(np.quantile(times,.95)),
                       'peak_bytes':torch.cuda.max_memory_allocated(),'head_gradient':head_grad,'analyse_gradients':grads,'solve':diagnostic}
        del m;torch.cuda.empty_cache()
    evidence['time_ratio_A1_A0']=evidence['A1']['step_mean']/evidence['A0']['step_mean']
    evidence['time_ratio_A2_A0']=evidence['A2']['step_mean']/evidence['A0']['step_mean']
    evidence['optimizer_updates']=0
    save('PREFLIGHT.json',evidence)
    if max(evidence['time_ratio_A1_A0'],evidence['time_ratio_A2_A0'])>1.5:
        save('ENGINEERING_STOP.json',{'reason':'pre_registered_compute_ratio_exceeded','evidence':evidence})
        raise RuntimeError('pre-registered 1.5x compute gate failed')
    return evidence

def support(case):
    k=case['keep'].astype(bool);h,w=k.shape[-2:]
    with torch.no_grad():
        b=HOKRSWJ._windows(h,w,'cuda',torch.float32)
        mass=(b*torch.from_numpy(k.reshape(-1)).cuda()[None]).sum(1)
        return (b*mass[:,None]).sum(0).reshape(1,h,w).cpu().numpy()

def train_one(arm,store,train,man):
    setup();m=make(arm,man)
    opt=torch.optim.Adam(m.parameters(),lr=.001)
    rng=np.random.default_rng(0)
    groups=[[r for r in train if r['region']==region] for region in old.REGIONS]
    t=time.monotonic()
    for step in range(1,2401):
        group=groups[int(rng.integers(3))]
        rows=[group[int(rng.integers(len(group)))] for _ in range(4)]
        b=batch(store,rows);m.train()
        p=m(*(b[k] for k in KEYS));loss=(p-b['y']).abs()[b['miss'].bool()].mean()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step%200==0:
            status({'state':'training','arm':arm,'step':step,'steps':2400,'loss':float(loss.detach()),'seconds':time.monotonic()-t})
        assert time.monotonic()-t<14400,'four-hour arm budget'
    torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},P/(arm+'_last.pt'))
    return m,time.monotonic()-t

def evaluate(arm,m,store,dev,threshold):
    rows=[];m.eval();predictions={}
    with torch.no_grad():
        for i,r in enumerate(dev):
            c=store.get(r);b=batch(store,[r]);p=m(*(b[k] for k in KEYS))[0].cpu().numpy()
            assert np.isfinite(p).all()
            k=c['keep'].astype(bool);q=c['miss'].astype(bool);y=c['y']
            assert np.array_equal(p[k],c['observed'][k])
            hi=q&(y>threshold);sup=support(c);cut=float(np.quantile(sup[q],.25));lo=q&(sup<=cut)
            err=np.abs(p-y)
            rows.append({'region':r['region'],'date':r['date'],'donor':r['donor'],'file':r['file'],
                         'overall':float(err[q].mean()),'high':float(err[hi].mean()) if hi.any() else None,
                         'low_support':float(err[lo].mean()) if lo.any() else None,'n_query':int(q.sum()),'n_high':int(hi.sum())})
            predictions['p'+str(i)]=p[q].astype(np.float32)
    np.savez_compressed(P/(arm+'_predictions.npz'),**predictions)
    save(arm+'_metrics.json',rows)
    return rows

def summary(allrows):
    points={a:{e:float(np.mean([r[e] for r in rows if r[e] is not None])) for e in ('overall','high','low_support')}
            for a,rows in allrows.items()}
    dates=sorted({r['date'] for r in allrows['A0']});rng=np.random.default_rng(0)
    ci={};gain={}
    for ref in ('A0','A2'):
        ci[ref]={};gain[ref]={}
        for e in ('overall','high'):
            gain[ref][e]=100*(points[ref][e]-points['A1'][e])/points[ref][e]
            daily=[]
            for date in dates:
                ids=[i for i,r in enumerate(allrows['A0']) if r['date']==date and allrows['A1'][i][e] is not None]
                daily.append([sum(allrows[a][i][e] for i in ids) for a in ('A1',ref)])
            daily=np.array(daily);boot=[]
            for _ in range(2000):
                starts=rng.integers(max(1,len(dates)-6),size=math.ceil(len(dates)/7))
                ix=(starts[:,None]+np.arange(7)).ravel()[:len(dates)]
                totals=daily[ix].sum(0);boot.append(100*(totals[1]-totals[0])/totals[1])
            ci[ref][e]=np.quantile(boot,[.025,.975]).tolist()
    mechanism=any(ci['A2'][e][0]>0 for e in ('overall','high'))
    bad_high=ci['A0']['high'][1]<0
    useful=any(gain['A0'][e]>0 for e in ('overall','high'))
    return {'status':'DIRECTIONAL_SIGNAL_NEEDS_DEEP_REVIEW' if mechanism and not bad_high and useful else 'STOP_CURRENT_CONFIGURATION',
            'points':points,'relative_gain_percent':gain,'paired_date_block_ci95':ci,
            'scientific_success_increment':0,'scope':'single-seed exposed-2024 pilot, not final confirmation'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true');args=parser.parse_args()
    frozen=verify();setup()
    selection=json.loads((P/'SELECTION.json').read_text())['records']
    old.assert_no_2025(selection)
    train=[r for r in selection if r['split']=='train'];dev=[r for r in selection if r['split']=='dev']
    man=json.loads((OLD/'cache_s0/manifest.json').read_text());store=Store()
    lock=open(ROOT/'RESEARCH'/'_codex_neural_gpu.lock','a+')
    status({'state':'waiting_gpu_lock','pid':os.getpid()});fcntl.flock(lock,fcntl.LOCK_EX)
    if not (P/'PREFLIGHT.json').exists(): preflight(store,train,man)
    if (P/'ENGINEERING_STOP.json').exists(): raise RuntimeError('engineering stop cannot be bypassed')
    if args.preflight: status({'state':'preflight_passed','optimizer_updates':0});return
    if (P/'TRAINING_ATTEMPT.json').exists(): raise RuntimeError('no repeated optimizer launch')
    save('TRAINING_ATTEMPT.json',{'pid':os.getpid(),'seed':0,'arms':ARMS,'steps_per_arm':2400})
    visible=[]
    for r in train:
        d=store.get(r);visible.append(d['observed'][d['keep'].astype(bool)])
    threshold=float(np.quantile(np.concatenate(visible),.9));del visible
    save('TRAIN_STATISTICS.json',{'high_threshold':threshold,'source':'train_visible_only'})
    allrows={};times={}
    for arm in ARMS:
        status({'state':'starting_arm','arm':arm,'train_cases':len(train),'dev_cases':len(dev)})
        model,seconds=train_one(arm,store,train,man);times[arm]=seconds
        if arm!='A0' and seconds>1.5*times['A0']:
            save('ENGINEERING_STOP.json',{'reason':'training_wall_time_ratio','times':times});raise RuntimeError('training wall time over gate')
        allrows[arm]=evaluate(arm,model,store,dev,threshold);del model;torch.cuda.empty_cache()
    verify();result=summary(allrows);result.update(times=times,source_drift=0,train_cases=len(train),dev_cases=len(dev))
    save('RESULT.json',result);status({'state':'complete','result':result['status']})

if __name__=='__main__':
    try: main()
    except Exception as exc:
        status({'state':'failed_or_engineering_stop','error_type':type(exc).__name__,'error':str(exc)[:500]})
        raise
