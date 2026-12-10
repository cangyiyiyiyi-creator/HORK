"""Shared cache reader for the manuscript's mask-aware baselines.

Store, batch and setup are extracted unchanged from the archived harness.
The Gaussian window formula is extracted unchanged from its support helper.
No SWJ alternative model or training entry point is imported.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import collections
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = next(x for x in Path(__file__).resolve().parents if (x / 'research_v3').is_dir())
OLD = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
sys.path.insert(0, str(OLD))
import common as old

KEYS = ('features','climate_pair','p0','keep','observed','latent',
        'kernel_base','prior_cams','prior_climate')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''): h.update(b)
    return h.hexdigest()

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

def setup():
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required, never CPU fallback')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(0);np.random.seed(0)

def gaussian_windows(h, w, device, dtype):
    yy = (torch.arange(h, device=device, dtype=dtype) + .5) / h
    xx = (torch.arange(w, device=device, dtype=dtype) + .5) / w
    centres = torch.tensor([.125, .375, .625, .875], device=device, dtype=dtype)
    wy = torch.exp(-.5 * ((yy[None] - centres[:, None]) / .2) ** 2)
    wx = torch.exp(-.5 * ((xx[None] - centres[:, None]) / .2) ** 2)
    b = (wy[:, None, :, None] * wx[None, :, None, :]).reshape(16, h * w)
    return b / b.sum(0, keepdim=True)
