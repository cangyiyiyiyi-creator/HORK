import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=HERE.parent/'q1_cams_coarse_adapter_s0_v1_20261019'
CACHE=OLD/'cache'
REGIONS=('ncp','yrd','scb')
ARMS=('calibrated_cams','calibrated_climate','cams_no_cv','cams_unconditioned')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def write(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def freeze():
    paths=list(HERE.glob('*.py'))+[HERE.parent/f'q1_{n}_cams_s0_v1_20261019/RESULT.json' for n in ('cora','ctt','fica','gca')]+[HERE/'PREREG.md',HERE.parent/'q1_fica_cams_s0_v1_20261019/LATENT_FREEZE.json',HERE.parent/'q1_cams_innovation_full_s0_v1_20261019/cache/manifest.json',OLD/'SOURCE_FREEZE.json',OLD/'INPUT_FREEZE.json',OLD/'RESULT.json',
        ROOT/'RESEARCH/runs/q1_cams_full_unet_s0_v1/selected.pt',
        ROOT/'RESEARCH/runs/q1_cams_coarse_satellite_coarse_s0_v1/selected.pt',
        ROOT/'RESEARCH/runs/q1_cams_coarse_satellite_coarse_s0_v1/selected_dev.json',
        HERE.parent/'q1_cams_innovation_budget_audit_s0_v1_20261019/RESULT.json']
    result={str(p.relative_to(ROOT)):sha(p) for p in paths}
    if (HERE/'FREEZE.json').exists():assert json.loads((HERE/'FREEZE.json').read_text())==result
    else:write(HERE/'FREEZE.json',result)

def verify():
    for p,h in json.loads((HERE/'FREEZE.json').read_text()).items():
        if sha(ROOT/p)!=h:raise RuntimeError('source mismatch: '+p)
    for name in ('SOURCE_FREEZE.json','INPUT_FREEZE.json'):
        for p,h in json.loads((OLD/name).read_text()).items():
            if sha(ROOT/p)!=h:raise RuntimeError('upstream mismatch: '+p)

def run_dir(arm):return ROOT/'RESEARCH/runs'/f'q1_c3k_{arm}_s0_v1'
