"""Read-only inspection of the frozen R3 cases.

Corrected 2026-10-20: the true scoring set T is the single connected blob chosen by
`plan_T_rules.rule_r3(miss, keep, keep|miss, rot_index)`, not "all invisible pixels".
T is rebuilt and checked against the frozen `sha_T` per case.
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R3 = HERE.parent / 'q1_eval_protocol_sensitivity_20261018'
CASES = R3 / 'cases_B_R3'
A_CASES = HERE.parents[1] / 'runs/q1_confirmation_2024_2025_v1/cases'
sys.path.insert(0, str(R3))

import plan_T_rules as P  # noqa: E402


def sha_mask(mask):
    return hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()


def main():
    freeze = json.loads((R3 / 'FREEZE_E_R3.json').read_text())
    recs = {(r['region'], r['target'], r['donor']): r
            for r in freeze['cases']['records'] if r.get('status') == 'planned'}
    print('freeze global_sha256 :', freeze['global_sha256'])
    print('planned records      :', len(recs))

    files = sorted(CASES.glob('*/*/*.npz'))
    t_from_a = t_from_b = hash_fail = 0
    sizes, frac = [], []
    by_year = Counter()
    for p in files:
        year, region, stem = p.parts[-3], p.parts[-2], p.stem
        _, target, donor = stem.split('_')
        rec = recs[(region, target, donor)]
        with np.load(p, allow_pickle=False) as z:
            keep_b = z['keep']
            miss_b = z['miss'][0]
            row = Path(str(z['row']))
        a = np.load(A_CASES / year / region / row.name, allow_pickle=False)
        keep_a = a['keep']
        miss_a = a['miss'][0]

        t_a, _ = P.rule_r3(miss_a, keep_a, keep_a | miss_a, rec['rot_index'])
        t_b, _ = P.rule_r3(miss_b, keep_b, keep_b | miss_b, rec['rot_index'])
        ok_a = sha_mask(t_a) == rec['sha_T']
        ok_b = sha_mask(t_b) == rec['sha_T']
        t_from_a += int(ok_a)
        t_from_b += int(ok_b)
        hash_fail += int(not (ok_a or ok_b))
        if ok_a:
            sizes.append(int(t_a.sum()))
            valid = float((keep_a | miss_a).sum())
            frac.append(float(t_a.sum()) / valid if valid else 0.)
            by_year[year] += 1

    print('T rebuilt from A case:', t_from_a, '/', len(files))
    print('T rebuilt from B case:', t_from_b, '/', len(files))
    print('T hash failures     :', hash_fail)
    print('per-year verified   :', dict(by_year))
    if sizes:
        q = np.percentile(sizes, [0, 25, 50, 75, 100]).astype(int)
        print('T pixels (verified) : min %d / p25 %d / median %d / p75 %d / max %d'
              % tuple(q))
        print('T fraction of valid : min %.3f / median %.3f / max %.3f'
              % (min(frac), float(np.median(frac)), max(frac)))


if __name__ == '__main__':
    main()
