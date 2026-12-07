import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / 'locked_date_guard_v2'))
import locked_dates

REGIONS = ('ncp', 'yrd', 'scb')
ARMS = ('unet', 'unet_cams', 'innovation_fixed', 'innovation', 'innovation_climate')
DATA = ROOT / 'RESEARCH/data/q1_multiregion_point_v1'
CAMS = HERE.parent / 'q1_cams_gee_full_20261019/full'
CACHE = HERE / 'cache'

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)

def freeze():
    sources = list(HERE.glob('*.py')) + [HERE / 'PREREG.md']
    for folder in ('research_v2', 'research_v3', 'fusion_kit'):
        sources += list((ROOT / folder).rglob('*.py'))
    sources += [ROOT / 'train_fusion.py']
    sources += list((HERE.parent / 'locked_date_guard_v2').glob('*.py'))
    sources += [ROOT / 'RESEARCH/observation_aware_v4/protocol.json']
    sources += [CACHE / 'manifest.json']
    payload = {str(p.relative_to(ROOT)): sha(p) for p in sources if p.is_file()}
    destination = HERE / 'FREEZE.json'
    if destination.exists():
        if json.loads(destination.read_text()) != payload:
            raise RuntimeError('freeze changed; use a new package version')
    else: write(destination, payload)
    return payload

def verify_freeze():
    f = json.loads((HERE / 'FREEZE.json').read_text())
    for p, digest in f.items():
        if sha(ROOT / p) != digest: raise RuntimeError('freeze mismatch: ' + p)
    return sha(HERE / 'FREEZE.json')
