"""E14: frozen disagreement-weighting operator on the 2026 H1 provider product.

The 2026 case object does not expose the 39-channel layout the baselines take, but
`common_e2.A.seed_quantities` does: features(10), climate_pair(2), latent(24),
p0(1).  Together with `keep` and the observed value (`y` on visible pixels) that
reconstructs the exact input the baselines were trained on.

q90 is frozen from the 2024 development fit.  Nothing is tuned on 2026.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

P = Path(__file__).resolve().parent
ROOT = next(x for x in P.parents if (x / 'research_v3').is_dir())
FORMAL = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
E2 = P.parent / 'E2_GAIN_SIGN'
sys.path.insert(0, str(P))
sys.path.insert(0, str(FORMAL))
sys.path.insert(0, str(E2))

import dl_gapfill as D  # noqa: E402
import common_e2 as C  # noqa: E402
import common as fc  # noqa: E402
from models import build_corrector  # noqa: E402

Q90 = 0.06067332625389099
HIGH = 1.0733914613723756


def load_dl(name, nll):
    model = D.MaskedUNet(nll=nll).cuda()
    model.load_state_dict(torch.load(P / name, map_location='cpu', weights_only=True))
    return model.eval()


def main():
    A = C.A
    recs = C.dataset_cases('2026AUTHOR')
    man = json.loads((fc.seed_cache(0) / 'manifest.json').read_text())
    hokr = build_corrector('cams_hidden', man['statistics'], man['latent_statistics'])
    hokr.load_state_dict(torch.load(
        fc.run_dir('corrector', 0, 'cams_hidden') / 'selected.pt',
        map_location='cpu', weights_only=True))
    hokr = hokr.cuda().eval()
    l1 = load_dl('l1_seed0_st7200_last.pt', False)
    nll = load_dl('nll_seed0_st7200_last.pt', True)
    backbone = A.load_backbone(0)

    rows = {k: [] for k in ('hokr', 'l1', 'nll', 'F7')}
    done = 0
    with torch.no_grad():
        for region, obj in C._region_builders('2026AUTHOR'):
            for r in [x for x in recs if x['region'] == region]:
                case = obj.case(r['date'], r['donor'])
                if case is None:
                    continue
                miss = case['miss'].numpy()[0].astype(bool)
                keep = np.asarray(case['keep']).astype(bool)
                y = case['y'].numpy()[0].astype(float)
                q = A.seed_quantities(case, backbone)
                ph = A.predict_corrector(hokr, case, q).astype(float)

                def t(name, arr, extra=None):
                    a = np.asarray(arr, dtype=np.float32)
                    if a.ndim == 2:
                        a = a[None]
                    return torch.from_numpy(a)[None].cuda()
                b = {'features': t('features', q['features']),
                     'climate_pair': t('climate_pair', q['climate_pair']),
                     'latent': t('latent', q['latent']),
                     'p0': t('p0', q['p0']),
                     'keep': torch.from_numpy(keep[None, None].astype(np.float32)).cuda(),
                     # E16_OBSERVED_CHANNEL established what this channel is:
                     # log10 observations on `keep`, and an RBF interpolation of
                     # those log10 values everywhere else (benchmark.prepare_inputs,
                     # linear kernel, smoothing 0.01, 24 neighbours, degree 0).
                     # The rebuild matches the cached channel to 1.2e-7.  It is
                     # neither the CAMS prior nor zero, so the previous
                     # `where(keep, y, p0)` reconstruction was wrong.  The case
                     # object already carries it as xs[0]; read it directly.
                     'observed': case['xs'][0][None, None].float().cuda()}
                out_l = l1(D.make_inputs(b))
                pl = torch.where(b['keep'].bool(), b['observed'],
                                 out_l[:, :1])[0, 0].cpu().numpy()
                out_n = nll(D.make_inputs(b))
                pn = torch.where(b['keep'].bool(), b['observed'],
                                 out_n[:, :1])[0, 0].cpu().numpy()

                def metric(pred):
                    err = np.abs(pred - y)
                    high = miss & (y > HIGH)
                    return {'overall': float(err[miss].mean()),
                            'high': float(err[high].mean()) if high.any() else None}
                rows['hokr'].append(metric(ph))
                rows['l1'].append(metric(pl))
                rows['nll'].append(metric(pn))
                w = np.clip(np.abs(pn - ph) / Q90, 0.0, 1.0)
                pf = ph.copy()
                pf[miss] = (1 - w[miss]) * ph[miss] + w[miss] * pn[miss]
                rows['F7'].append(metric(pf))
                done += 1
                if done % 100 == 0:
                    print(json.dumps({'cases': done}), flush=True)
            del obj

    out = {k: {'overall': float(np.mean([r['overall'] for r in v])),
               'high': float(np.mean([r['high'] for r in v if r['high'] is not None])),
               'cases_with_high': int(sum(1 for r in v if r['high'] is not None))}
           for k, v in rows.items()}
    out['cases'] = done
    out['q90_frozen'] = Q90
    gap = out['hokr']['high'] - out['nll']['high']
    out['gap_closure_pct'] = 100 * (out['hokr']['high'] - out['F7']['high']) / gap if gap else None
    (P / 'STACK_2026.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
