"""E14 final: frozen disagreement-weighting operator evaluated on the 2025 set.

The operator was fitted on the 436-case development subset only:

    w = clip(|yN - yH| / q90, 0, 1),   q90 = 0.06067332625389099
    y = (1-w) yH + w yN

q90 is frozen here and this script reads the 941-case 2025 evaluation set once.
No parameter is adjusted on 2025.

Parents: the frozen HOKR corrector, and the two mask-aware baselines trained on
the 2022-2023 training split of cache_s0 at 7200 updates.  Nothing was trained on
2025.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

P = Path(__file__).resolve().parent
ROOT = next(x for x in P.parents if (x / 'research_v3').is_dir())
FORMAL = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
E14 = P
sys.path.insert(0, str(E14))
sys.path.insert(0, str(FORMAL))
sys.path.insert(0, str(FORMAL / 'evaluation_2025'))

import dl_gapfill as D  # noqa: E402
from common_2025 import SEED_2025, Seed2025Cases, stack  # noqa: E402
import common as fc  # noqa: E402
import train as T  # noqa: E402
from models import build_corrector  # noqa: E402

Q90 = 0.06067332625389099
HIGH = 1.0733914613723756
CACHE_2025 = FORMAL / 'evaluation_2025/cache_2025/s0'


def load_dl(name, nll, records, device='cuda'):
    model = D.MaskedUNet(nll=nll).to(device)
    ckpt = E14 / name
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model.eval()
    return model


def batch_from(npz):
    def t(k, cast=None):
        v = torch.from_numpy(npz[k].astype(np.float32) if cast is None else npz[k].astype(cast))
        return v[None]
    return {'features': t('features'), 'climate_pair': t('climate_pair'),
            'p0': t('p0'), 'keep': t('keep'), 'observed': t('observed'),
            'latent': t('latent')}


def main():
    man = json.loads((SEED_2025[0] / 'manifest.json').read_text())
    records = man['records']
    cases = Seed2025Cases(0, records, True)
    keys = T.CORRECTOR_KEYS['meta']

    hokr = build_corrector('cams_hidden', man['statistics'], man['latent_statistics'])
    hokr.load_state_dict(torch.load(fc.run_dir('corrector', 0, 'cams_hidden') / 'selected.pt',
                                    map_location='cpu', weights_only=True))
    hokr = hokr.cuda().eval()

    l1 = load_dl('l1_seed0_st7200_last.pt', False, records)
    nll = load_dl('nll_seed0_st7200_last.pt', True, records)

    rows = {'hokr': [], 'l1': [], 'nll': [], 'F7': []}
    with torch.no_grad():
        for i, rec in enumerate(records):
            case = cases[i]
            miss = case['miss'][0].numpy().astype(bool)
            keep = case['keep'][0].numpy().astype(bool)
            y = case['y'][0].numpy().astype(float)

            ph = hokr(*stack([case], keys, 'cuda')).cpu().numpy()[0, 0]
            path = CACHE_2025 / rec['file']
            with np.load(path, allow_pickle=False) as z:
                raw = {k: z[k] for k in z.files}
            b = {k: v.cuda() for k, v in batch_from(raw).items()}
            out_l = l1(D.make_inputs(b))
            pl = torch.where(b['keep'].bool(), b['observed'], out_l[:, :1])[0, 0].cpu().numpy()
            out_n = nll(D.make_inputs(b))
            pn = torch.where(b['keep'].bool(), b['observed'], out_n[:, :1])[0, 0].cpu().numpy()
            vn = out_n[:, 1][0].cpu().numpy()

            if not (np.allclose(ph[keep], y[keep], atol=1e-6)
                    and np.allclose(pl[keep], y[keep], atol=1e-6)
                    and np.allclose(pn[keep], y[keep], atol=1e-6)):
                raise RuntimeError(f'visible pixels not reproduced at case {i}')

            def metric(pred):
                err = np.abs(pred - y)
                high = miss & (y > HIGH)
                return {'overall': float(err[miss].mean()),
                        'high': float(err[high].mean()) if high.any() else None,
                        'n_high': int(high.sum())}
            rows['hokr'].append(metric(ph))
            rows['l1'].append(metric(pl))
            rows['nll'].append(metric(pn))
            w = np.clip(np.abs(pn - ph) / Q90, 0.0, 1.0)
            pf = ph.copy()
            pf[miss] = (1 - w[miss]) * ph[miss] + w[miss] * pn[miss]
            rows['F7'].append(metric(pf))

    out = {}
    for k, v in rows.items():
        out[k] = {'overall': float(np.mean([r['overall'] for r in v])),
                  'high': float(np.mean([r['high'] for r in v if r['high'] is not None])),
                  'cases_with_high': int(sum(1 for r in v if r['high'] is not None))}
    out['cases'] = len(records)
    out['q90_frozen'] = Q90
    out['threshold'] = HIGH
    high_n = out['hokr']['high']
    nll_n = out['nll']['high']
    gap = high_n - nll_n
    out['gap_closure_pct'] = 100 * (high_n - out['F7']['high']) / gap if gap else None
    (P / 'STACK_2025.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
