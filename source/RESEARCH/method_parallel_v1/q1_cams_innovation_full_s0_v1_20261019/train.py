import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import copy
import json
import random
import time
import numpy as np
import torch
from common import ROOT, HERE, CACHE, ARMS, REGIONS, write, verify_freeze
from data import Cases
from model import Reconstruction
from stopping import EarlyStopping
from research_v2.train_multiyear_fusion import sample_patch

def macro(rows):
    return float(np.mean([np.mean([np.mean([x['mae'] for x in rows if x['region']==r and x['date'][5:7]==f'{m:02d}'])
                                  for m in range(1,13)]) for r in REGIONS]))

def starts(size,patch):
    if size<patch:raise ValueError('field smaller than patch')
    return sorted(set(list(range(0,size-patch+1,patch//2))+[size-patch]))

@torch.no_grad()
def evaluate(model,cases,device,shuffle=False):
    rows=[];model.eval()
    bridge_coefficients = None
    if shuffle:
        bridge_coefficients=json.loads((CACHE/'manifest.json').read_text())['regions']
    for idx in range(len(cases)):
        case=cases[idx];h,w=case['y'].shape[-2:];p=40
        total=np.zeros((h,w));den=np.zeros_like(total)
        edge=np.maximum(.1,1-np.abs(np.linspace(-1,1,p)));weight=edge[:,None]*edge[None,:]
        positions=[(i,j) for i in starts(h,p) for j in starts(w,p)]
        extra=case['extra']
        if shuffle:
            # Canonical cyclic permutation of available dev dates within region/month.
            candidates=sorted([j for j,r in enumerate(cases.records)
                if r['region']==case['region'] and r['date'][5:7]==case['date'][5:7]],
                key=lambda j:(cases.records[j]['date'],cases.records[j]['donor']))
            # Deduplicate target dates: donors do not create independent CAMS days.
            unique=[]
            for j in candidates:
                if not unique or cases.records[j]['date']!=cases.records[unique[-1]]['date']:unique.append(j)
            if len(unique)<2: raise RuntimeError('date shuffle requires two dev target dates/month')
            source=next(j for j in unique if cases.records[j]['date']==case['date'])
            other=unique[(unique.index(source)+max(1,len(unique)//2))%len(unique)]
            from data import innovation_features
            other_case=cases[other]
            beta=bridge_coefficients[case['region']]['bridge_beta']
            # Change only CAMS date; keep the current date's climatology.
            prior=(other_case['extra'][0].numpy()
                   - beta[2]*other_case['xc'][0].numpy()
                   + beta[2]*case['xc'][0].numpy()).astype('float32')
            extra=torch.from_numpy(innovation_features(prior,case['xs'].numpy()))
        for start in range(0,len(positions),12):
            crops=positions[start:start+12]
            inputs=[torch.stack([(extra if k=='extra' else case[k])[:,i:i+p,j:j+p]
                                for i,j in crops]).to(device) for k in ('xs','xt','xc','extra')]
            pred=model(*inputs)[:,0].cpu().numpy()
            if not np.isfinite(pred).all():raise FloatingPointError('prediction')
            for (i,j),a in zip(crops,pred):total[i:i+p,j:j+p]+=a*weight;den[i:i+p,j:j+p]+=weight
        pred=total/den;mask=case['miss'][0].numpy().astype(bool);y=case['y'][0].numpy()
        rows.append({'region':case['region'],'date':case['date'],'donor':case['donor'],
                     'mae':float(np.abs(pred[mask]-y[mask]).mean()),'n_hidden':int(mask.sum())})
    return rows

def run(arm,device_name='cuda'):
    frozen=verify_freeze();manifest=json.loads((CACHE/'manifest.json').read_text())
    out=ROOT/'RESEARCH/runs'/f'q1_cams_full_{arm}_s0_v1'
    if (out/'manifest.json').exists():
        old=json.loads((out/'manifest.json').read_text())
        if old['freeze_sha256']!=frozen:raise RuntimeError('completed run freeze mismatch')
        print('SKIP_COMPLETE',arm,flush=True);return
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device(device_name)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.manual_seed(0);np.random.seed(0);random.seed(0)
    mode=arm=='innovation_climate'
    train=Cases([r for r in manifest['records'] if r['split']=='train'],climate_only=mode)
    dev=Cases([r for r in manifest['records'] if r['split']=='dev'],climate_only=mode)
    model=Reconstruction(arm).to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    rng=np.random.default_rng(0)
    groups=[[i for i,r in enumerate(train.records) if r['region']==region] for region in REGIONS]
    if any(not g for g in groups):raise RuntimeError('empty train region')
    history=[];losses=[];best_rows=None;stopping=EarlyStopping(4);t0=time.monotonic()
    for step in range(4801):
        if step:
            selected=[];crops=[]
            for _ in range(4):
                group=groups[int(rng.integers(3))];case=train[group[int(rng.integers(len(group)))]]
                selected.append(case);crops.append(sample_patch(case,40,rng))
            stack=lambda k:torch.stack([c[k][:,i:i+40,j:j+40] for c,(i,j) in zip(selected,crops)]).to(device)
            model.train();pred=model(*(stack(k) for k in ('xs','xt','xc','extra')))
            mask=stack('miss').bool();target=stack('y')
            if not mask.any():raise RuntimeError('empty hidden batch')
            loss=(pred-target).abs()[mask].mean()
            if not torch.isfinite(loss):raise FloatingPointError('loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            losses.append({'step':step,'loss':float(loss.detach().cpu())})
            if step%100==0:
                write(out/'losses.json',losses)
                write(out/'progress.json',{'arm':arm,'step':step,'cap':4800,'elapsed_seconds':time.monotonic()-t0})
        if step%200==0:
            rows=evaluate(model,dev,device);value=macro(rows)
            improved,stop=stopping.update(value,step)
            history.append({'step':step,'macro_mae':value,'bad_checks':stopping.bad,
                            'mean_recent_train_loss':float(np.mean([x['loss'] for x in losses[-200:]])) if losses else None,
                            'elapsed_seconds':time.monotonic()-t0})
            write(out/f'dev_step{step:04d}.json',rows);write(out/'history.json',history)
            if improved:
                best_rows=rows
                torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},out/'selected.pt')
            print(json.dumps({'arm':arm,**history[-1]}),flush=True)
            if stop:break
    actual_step=step;early_stop=stopping.bad>=4;at_cap=step==4800
    torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},out/'last.pt')
    write(out/'losses.json',losses);write(out/'selected_dev.json',best_rows)
    model.load_state_dict(torch.load(out/'selected.pt',map_location='cpu',weights_only=True))
    if arm not in ('unet','innovation_climate'):
        write(out/'shuffled_dev.json',evaluate(model,dev,device,shuffle=True))
    result={'arm':arm,'seed':0,'max_steps':4800,'actual_steps':actual_step,'selected_step':stopping.best_step,
            'stop_reason':'early_stopping' if early_stop else 'cap','at_cap':at_cap,'early_stopping':early_stop,
            'cap_with_recent_best':at_cap and stopping.best_step>3600,'validation_opportunities':len(history),
            'macro_mae':stopping.best,'last_macro_mae':history[-1]['macro_mae'],
            'regions':{r:float(np.mean([np.mean([x['mae'] for x in best_rows if x['region']==r and x['date'][5:7]==f'{m:02d}'])
                       for m in range(1,13)])) for r in REGIONS},
            'parameters':sum(p.numel() for p in model.parameters()),'seconds':time.monotonic()-t0,
            'freeze_sha256':frozen,'train_cases':len(train),'dev_cases':len(dev),'no_2025_scoring':True}
    verify_freeze();write(out/'manifest.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--device',default='cuda')
    args=p.parse_args();run(args.arm,args.device)

