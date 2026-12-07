import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import json
import time
import numpy as np
import torch
from common import HERE,ROOT,OLD,CACHE,REGIONS,ARMS,sha,write,verify,run_dir
TRAIN_ARMS=ARMS
verify_inputs=verify
from data import Cases
from model import Calibrated as Correction

def macro(rows):
    return float(np.mean([np.mean([np.mean([x['mae'] for x in rows if x['region']==r and x['date'][5:7]==f'{m:02d}'])
                                  for m in range(1,13)]) for r in REGIONS]))

def stack(cases,keys,device):return [torch.stack([c[k] for c in cases]).to(device) for k in keys]

@torch.no_grad()
def evaluate(model,cases,device):
    model.eval();rows={}
    for region in REGIONS:
        ids=[i for i,r in enumerate(cases.records) if r['region']==region]
        for start in range(0,len(ids),8):
            batch=[cases[i] for i in ids[start:start+8]]
            prediction=model(*stack(batch,('features','climate_pair','p0','keep','observed','latent','kernel_base','prior_cams','prior_climate'),device)).cpu().numpy()
            for c,p in zip(batch,prediction):
                mask=c['miss'][0].numpy().astype(bool);y=c['y'][0].numpy()
                if not np.isfinite(p).all():raise FloatingPointError('prediction')
                rows[c['file']]={'region':c['region'],'date':c['date'],'donor':c['donor'],
                                  'mae':float(np.abs(p[0][mask]-y[mask]).mean()),'n_hidden':int(mask.sum())}
    return [rows[c['file']] for c in cases.records]

def run(arm):
    verify_inputs();frozen=sha(HERE/'FREEZE.json');inputs_hash=sha(HERE/'KERNEL_FREEZE.json')
    out=run_dir(arm)
    if (out/'manifest.json').exists():
        old=json.loads((out/'manifest.json').read_text())
        if old['source_freeze']!=frozen or old['input_freeze']!=inputs_hash:raise RuntimeError('completed run differs')
        return
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(0)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda')
    m=json.loads((CACHE/'manifest.json').read_text())
    train=Cases([r for r in m['records'] if r['split']=='train']);dev=Cases([r for r in m['records'] if r['split']=='dev'])
    model=Correction(arm,m['statistics'],json.loads((HERE.parent/'q1_fica_cams_s0_v1_20261019/LATENT_FREEZE.json').read_text())['statistics']).to(device);opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    groups=[[i for i,r in enumerate(train.records) if r['region']==region] for region in REGIONS]
    rng=np.random.default_rng(0);best=float('inf');best_rows=None;best_step=None;history=[];losses=[];t0=time.monotonic()
    for step in range(2401):
        if step:
            group=groups[int(rng.integers(3))];batch=[train[group[int(rng.integers(len(group)))]] for _ in range(4)]
            model.train();pred=model(*stack(batch,('features','climate_pair','p0','keep','observed','latent','kernel_base','prior_cams','prior_climate'),device))
            y,mask=stack(batch,('y','miss'),device);mask=mask.bool();loss=(pred-y).abs()[mask].mean()
            if not torch.isfinite(loss):raise FloatingPointError('loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append({'step':step,'loss':float(loss.detach().cpu())})
            if step%100==0:write(out/'progress.json',{'step':step,'cap':2400,'arm':arm})
        if step%200==0:
            rows=evaluate(model,dev,device);value=macro(rows)
            if step==0:
                baseline=json.loads((OLD/'teacher_dev.json').read_text())
                if max(abs(a['mae']-b['mae']) for a,b in zip(rows,baseline))>1e-10:raise RuntimeError('zero adapter changes teacher score')
            history.append({'step':step,'macro_mae':value,'seconds':time.monotonic()-t0})
            write(out/f'dev_step{step:04d}.json',rows);write(out/'history.json',history)
            if value<best:
                best=value;best_step=step;best_rows=rows
                torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},out/'selected.pt')
            print(json.dumps({'arm':arm,**history[-1]}),flush=True)
    torch.save({k:v.detach().cpu().clone() for k,v in model.state_dict().items()},out/'last.pt')
    write(out/'selected_dev.json',best_rows);write(out/'losses.json',losses)
    result={'arm':arm,'seed':0,'actual_steps':2400,'selected_step':best_step,'macro_mae':best,
            'last_macro_mae':history[-1]['macro_mae'],'parameters_trainable':sum(p.numel() for p in model.parameters()),
            'parameters_effectively_active':sum(p.numel() for p in model.parameters())-(321 if arm=='cams_unconditioned' else 0),'teacher_frozen':True,'teacher_sha256':m['teacher_sha256'],'source_freeze':frozen,'input_freeze':inputs_hash,
            'seconds':time.monotonic()-t0,'regions':{r:float(np.mean([np.mean([x['mae'] for x in best_rows if x['region']==r and x['date'][5:7]==f'{month:02d}']) for month in range(1,13)])) for r in REGIONS},
            'no_2025':True}
    verify_inputs();write(out/'manifest.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=TRAIN_ARMS,required=True);a=p.parse_args();run(a.arm)
