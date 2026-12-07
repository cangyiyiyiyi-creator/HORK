import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
FULL=HERE.parent/'q1_cams_innovation_full_s0_v1_20261019'
AUDIT=HERE.parent/'q1_cams_innovation_budget_audit_s0_v1_20261019'
OLD_CACHE=FULL/'cache';CACHE=HERE/'cache'
TEACHER=ROOT/'RESEARCH/runs/q1_cams_full_unet_s0_v1'
REGIONS=('ncp','yrd','scb')
TRAIN_ARMS=('satellite_coarse','climate_coarse','cams_coarse','cams_fine')
ARMS=('unet',)+TRAIN_ARMS
sys.path.insert(0,str(ROOT))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def write(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def source_freeze():
    files=list(HERE.glob('*.py'))+[HERE/'PREREG.md',FULL/'FREEZE.json',FULL/'model.py',
        OLD_CACHE/'manifest.json',TEACHER/'selected.pt',TEACHER/'manifest.json',TEACHER/'selected_dev.json',AUDIT/'FREEZE.json']
    for name in ('unet','unet_cams','innovation_fixed','innovation','innovation_climate'):
        files.append(ROOT/'RESEARCH/runs'/f'q1_cams_budget_audit_{name}_s0_v1'/'manifest.json')
    value={str(p.relative_to(ROOT)):sha(p) for p in files}
    p=HERE/'SOURCE_FREEZE.json'
    if p.exists():
        if json.loads(p.read_text())!=value:raise RuntimeError('source freeze changed')
    else:write(p,value)

def verify_source():
    for p,h in json.loads((HERE/'SOURCE_FREEZE.json').read_text()).items():
        if sha(ROOT/p)!=h:raise RuntimeError('frozen source mismatch: '+p)
    for package in (FULL,AUDIT):
        for p,h in json.loads((package/'FREEZE.json').read_text()).items():
            if sha(ROOT/p)!=h:raise RuntimeError('upstream source freeze mismatch: '+p)

def frozen_teacher():
    spec=importlib.util.spec_from_file_location('frozen_unet_reconstruction',FULL/'model.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    import torch
    model=mod.Reconstruction('unet')
    model.load_state_dict(torch.load(TEACHER/'selected.pt',map_location='cpu',weights_only=True))
    for parameter in model.parameters():parameter.requires_grad_(False)
    return model.eval()

def verify_inputs():
    verify_source()
    for p,h in json.loads((HERE/'INPUT_FREEZE.json').read_text()).items():
        if sha(ROOT/p)!=h:raise RuntimeError('adapter cache mismatch: '+p)
