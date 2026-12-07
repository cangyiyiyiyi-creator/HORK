"""E14 (v4): fusion operators that target predicted HOKR error, not signal size.

E14 v3 established that gating on "where the value is high" is structurally wrong:
HOKR fails on pixels it predicts low but that are actually high, and those never
enter the gate.  This version gates on observable estimates of HOKR's own error.

Operators
  F0  affine recalibration inside the prior gate (carried over as the control)
  F5  error-model blend: gradient-boosted model of |y - y_H| from observable
      features; blend weight rises with predicted error
  F6  monotone (isotonic) recalibration of the HOKR prediction
  F7  disagreement weighting: weight proportional to |y_N - y_H|

Every fitted operator is validated by case-level 2-fold cross-validation: the
parameters used to score a case were fitted on the *other* fold only.  Reported
numbers are therefore out-of-fold and contain no leakage of the cases they are
scored on.

Nothing here uses `y` to construct a prediction.  `y` is used to fit parameters
(on the other fold) and to score.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

P = Path(__file__).resolve().parent
sys.path.insert(0, str(P))
import dl_gapfill as D  # noqa: E402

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


def features(case, h, n, logv):
    """Observable per-pixel descriptors; no truth enters."""
    miss = case['miss']
    loc_std = ndimage.uniform_filter(np.where(miss, h, np.nan), size=5)
    loc_std = np.nan_to_num(loc_std - h, nan=0.0)
    rows = np.column_stack([
        h[miss], case['prior'][miss], (h - case['prior'])[miss],
        case['support'][miss], logv[miss], loc_std[miss],
        np.full(int(miss.sum()), float(miss.mean())),
    ])
    return rows.astype(np.float32)


def main():
    cases = load_cases()
    H = load_npz('hokr_s0_predictions.npz')
    L = load_npz('l1_s0_st7200_predictions.npz')
    N = load_npz('nll_s0_st7200_predictions.npz')
    pred = {k: [full(c, src[f'p{i}']) for i, c in enumerate(cases)]
            for k, src in (('hokr', H), ('l1', L), ('nll', N))}
    logv = []
    for i, c in enumerate(cases):
        v = np.full(c['miss'].shape, -5.0)
        v[c['miss']] = np.asarray(N[f'v{i}'], dtype=float)
        logv.append(v)

    parents = {k: summarise([metrics(p, c) for p, c in zip(v, cases)])
               for k, v in pred.items()}
    print(json.dumps({'parents': parents}, indent=1), flush=True)

    # case-level folds, stratified by region-month so each fold sees every cell
    keys = sorted({(c['region'], c['month']) for c in cases})
    fold = {}
    for k in keys:
        assign = (sum(map(ord, k[0])) + int(k[1][5:])) % 2
        for i, c in enumerate(cases):
            if (c['region'], c['month']) == k:
                fold[i] = assign

    preds = {tag: [None] * len(cases) for tag in ('F0', 'F5', 'F6', 'F7')}
    info = {}

    for f in (0, 1):
        fit_idx = [i for i in range(len(cases)) if fold[i] != f]
        test_idx = [i for i in range(len(cases)) if fold[i] == f]

        # ---------- F0: affine calibration inside the prior gate ----------
        gx, gy = [], []
        for i in fit_idx:
            c = cases[i]
            g = c['miss'] & (c['prior'] >= TH)
            if g.any():
                gx.append(pred['hokr'][i][g])
                gy.append(c['y'][g])
        gx = np.concatenate(gx); gy = np.concatenate(gy)
        best = None
        for a in np.arange(0.5, 1.51, 0.01):
            b = float(np.median(gy - a * gx))
            v = float(np.abs(a * gx + b - gy).mean())
            if best is None or v < best[0]:
                best = (v, float(a), b)
        _, a0, b0 = best
        info['F0'] = {'alpha': a0, 'beta': b0}
        for i in test_idx:
            c = cases[i]
            g = c['miss'] & (c['prior'] >= TH)
            p = pred['hokr'][i].copy()
            if g.any():
                p[g] = a0 * p[g] + b0
            preds['F0'][i] = p

        # ---------- F5: error-model blend ----------
        from sklearn.ensemble import HistGradientBoostingRegressor
        X, T = [], []
        for i in fit_idx:
            c = cases[i]
            X.append(features(c, pred['hokr'][i], pred['nll'][i], logv[i]))
            T.append(np.abs(pred['hokr'][i][c['miss']] - c['y'][c['miss']]))
        X = np.concatenate(X); T = np.concatenate(T)
        model = HistGradientBoostingRegressor(max_iter=60, max_depth=4,
                                              learning_rate=0.1, random_state=0)
        model.fit(X, T)
        fit_err = model.predict(X)
        lo, hi = float(np.quantile(fit_err, .5)), float(np.quantile(fit_err, .9))
        info['F5'] = {'q50': lo, 'q90': hi, 'pixels': int(len(T))}
        for i in test_idx:
            c = cases[i]
            e = model.predict(features(c, pred['hokr'][i], pred['nll'][i], logv[i]))
            w = np.clip((e - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            p = pred['hokr'][i].copy()
            p[c['miss']] = ((1 - w) * pred['hokr'][i][c['miss']]
                            + w * pred['nll'][i][c['miss']])
            preds['F5'][i] = p

        # ---------- F6: isotonic recalibration ----------
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(out_of_bounds='clip')
        iso.fit(np.concatenate([pred['hokr'][i][cases[i]['miss']] for i in fit_idx]),
                np.concatenate([cases[i]['y'][cases[i]['miss']] for i in fit_idx]))
        info['F6'] = {'pixels': int(sum(int(cases[i]['miss'].sum()) for i in fit_idx))}
        for i in test_idx:
            c = cases[i]
            p = pred['hokr'][i].copy()
            p[c['miss']] = iso.predict(pred['hokr'][i][c['miss']])
            preds['F6'][i] = p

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

    variants = {tag: summarise([metrics(p, c) for p, c in zip(v, cases)])
                for tag, v in preds.items()}
    out = {'dev_cases': len(cases), 'threshold': TH, 'folds': 2,
           'protocol': 'case-level 2-fold; parameters for a case are fitted on the '
                       'other fold only',
           'parents': parents, 'variants': variants, 'info': info}
    (P / 'FUSION_PREREG_FIT_V4.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({'variants': variants, 'info': info}, indent=1))


if __name__ == '__main__':
    main()
