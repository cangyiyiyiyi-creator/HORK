"""Replay only the manuscript F7 disagreement-weighted fusion.

Fold assignment, q90 and blending retain the archived F7 code. The saved info
retains the final fold scale, matching the historical implementation. This
script requires external prediction assets and does not run on import.
"""
import json
import re
import sys
from pathlib import Path
import numpy as np

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import dl_gapfill as D
SWJ = D.SWJ
TH = json.loads((SWJ / 'TRAIN_STATISTICS.json').read_text())['high_threshold']

def load_cases():
    selection = json.loads((SWJ / 'SELECTION.json').read_text())['records']
    store = D.cache.Store()
    out = []
    for record in [r for r in selection if r['split'] == 'dev']:
        case = store.get(record)
        out.append({'region': record['region'], 'month': record['date'][:7],
                    'miss': np.squeeze(case['miss']).astype(bool),
                    'y': np.squeeze(case['y']).astype(float),
                    'prior': np.squeeze(np.asarray(case['p0'])).astype(float),
                    'support': np.squeeze(D.support(case))})
    return out

def load_npz(name):
    with np.load(P / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if re.fullmatch(r'[pv]\d+', k)}

def full(case, vec):
    out = np.array(case['y'], dtype=float)
    out[case['miss']] = vec
    return out

def metrics(pred, case):
    miss, y = case['miss'], case['y']
    err = np.abs(pred - y)
    high = miss & (y > TH)
    sup = case['support'][miss]
    low = miss & (case['support'] <= float(np.quantile(sup, .25)))
    return {'overall': float(err[miss].mean()),
            'high': float(err[high].mean()) if high.any() else None,
            'low_support': float(err[low].mean()) if low.any() else None}

def summarise(rows):
    return {k: float(np.mean([r[k] for r in rows if r[k] is not None]))
            for k in ('overall', 'high', 'low_support')}

def main():
    cases = load_cases()
    H = load_npz('hokr_s0_predictions.npz')
    L = load_npz('l1_s0_st7200_predictions.npz')
    N = load_npz('nll_s0_st7200_predictions.npz')
    pred = {k: [full(c, src[f'p{i}']) for i, c in enumerate(cases)]
            for k, src in (('hokr', H), ('l1', L), ('nll', N))}
    parents = {k: summarise([metrics(p, c) for p, c in zip(v, cases)])
               for k, v in pred.items()}
    # Whole region-month cells enter a fold; retain the historical assignment.
    keys = sorted({(c['region'], c['month']) for c in cases})
    fold = {}
    for k in keys:
        assign = (sum(map(ord, k[0])) + int(k[1][5:])) % 2
        for i, c in enumerate(cases):
            if (c['region'], c['month']) == k:
                fold[i] = assign

    preds = {'F7': [None] * len(cases)}
    info = {}
    for f in (0, 1):
        fit_idx = [i for i in range(len(cases)) if fold[i] != f]
        test_idx = [i for i in range(len(cases)) if fold[i] == f]
        # ---------- F7: disagreement weighting ----------
        dis = np.concatenate([np.abs(pred['nll'][i][cases[i]['miss']]
                                     - pred['hokr'][i][cases[i]['miss']])
                              for i in fit_idx])
        scale = float(np.quantile(dis, .9))
        info['F7'] = {'q90_disagreement': scale}
        for i in test_idx:
            c = cases[i]
            w = np.clip(np.abs(pred['nll'][i][c['miss']] - pred['hokr'][i][c['miss']])
                        / max(scale, 1e-6), 0.0, 1.0)
            p = pred['hokr'][i].copy()
            p[c['miss']] = ((1 - w) * pred['hokr'][i][c['miss']]
                            + w * pred['nll'][i][c['miss']])
            preds['F7'][i] = p

    variants = {'F7': summarise([metrics(p, c) for p, c in zip(preds['F7'], cases)])}
    out = {'dev_cases': len(cases), 'threshold': TH, 'folds': 2,
           'protocol': 'whole region-month cells assigned by the historical formula; '
                       'parameters come from the other fold; info retains the last fold scale',
           'parents': parents, 'variants': variants, 'info': info}
    (P / 'FUSION_F7_REPLAY.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
