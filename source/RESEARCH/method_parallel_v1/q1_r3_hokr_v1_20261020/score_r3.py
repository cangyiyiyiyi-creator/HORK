"""R3 scoring: frozen HOKR vs strong U-Net under conditions A/B (path A)."""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R3 = HERE.parent / 'q1_eval_protocol_sensitivity_20261018'
CASES = R3 / 'cases_B_R3'
A_CASES = HERE.parents[1] / 'runs/q1_confirmation_2024_2025_v1/cases'
sys.path.insert(0, str(R3))

import plan_T_rules as P  # noqa: E402
import adapter_r3 as A  # noqa: E402
import common as fc  # noqa: E402
import data as D  # noqa: E402

ARMS = ('HOKR', 'COKR', 'OSLR')
ARM_MAP = {'HOKR': 'cams_hidden', 'COKR': 'cams_fit', 'OSLR': 'satellite_coarse'}


def sha_bits(mask):
    return hashlib.sha256(np.packbits(np.asarray(mask, bool)).tobytes()).hexdigest()


def t_mask(rec, keep, miss):
    T, _ = P.rule_r3(miss, keep, keep | miss, rec['rot_index'])
    if sha_bits(T) != rec['sha_T']:
        raise RuntimeError('T hash mismatch ' + rec['relpath'])
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--out', default='ROWS_R3.json')
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]

    freeze = json.loads((R3 / 'FREEZE_E_R3.json').read_text())
    recs = [r for r in freeze['cases']['records'] if r.get('status') == 'planned']
    if args.limit:
        recs = recs[:args.limit]

    strong = {s: A.load_strong(s) for s in seeds}
    backbones = {s: A.load_backbone(s) for s in seeds}
    stats = {s: json.loads((fc.seed_cache(s) / 'manifest.json').read_text())['statistics'] for s in seeds}
    lstats = {s: json.loads((fc.seed_cache(s) / 'manifest.json').read_text())['latent_statistics'] for s in seeds}
    correctors = {(s, arm): A.load_corrector(s, ARM_MAP[arm], stats[s], lstats[s])
                  for s in seeds for arm in ARMS}

    rows = []
    regions = {}
    for rec in recs:
        year, region = rec['target'][:4], rec['region']
        if region not in regions:
            regions[region] = A.Region(region)
        reg = regions[region]
        a = np.load(A_CASES / year / region / Path(rec['relpath']).name, allow_pickle=False)
        with np.load(CASES / year / region / Path(rec['relpath']).name, allow_pickle=False) as z:
            keep_b = z['keep']
        keep_a = a['keep']
        T = t_mask(rec, keep_a, a['miss'][0])
        y = a['y'][0].astype('float64')
        for cond, keep in (('A', keep_a), ('B', keep_b)):
            case = reg.case(rec['target'], rec['donor'], keep=keep)
            if case is None:
                continue
            pred_strong = {s: A.predict_strong(strong[s], case) for s in seeds}
            for s in seeds:
                q = A.seed_quantities(case, backbones[s])
                mae = {'strong': float(np.abs(pred_strong[s][T] - y[T]).mean())}
                for arm in ARMS:
                    pred = A.predict_corrector(correctors[(s, arm)], case, q)
                    mae[arm] = float(np.abs(pred[T] - y[T]).mean())
                rows.append({'year': year, 'region': region, 'target': rec['target'],
                             'donor': rec['donor'], 'condition': cond, 'seed': s,
                             'n_t': int(T.sum()), **mae})
        print(json.dumps({'scored': len(rows), 'case': rec['relpath']}), flush=True)

    json.dump(rows, open(HERE / args.out, 'w'))
    print('rows', len(rows))


if __name__ == '__main__':
    main()
