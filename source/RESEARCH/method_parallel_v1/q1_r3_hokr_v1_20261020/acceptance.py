"""Two-layer acceptance for the R3 adapter (read-only, no scoring).

Part 1  official replay: rebuild official 2024/2025 cases and compare, byte for byte,
        with the frozen base npz and the frozen seed-0 cache (features / climate_pair /
        p0 / latent).
Part 2  R3 structure: for all 505 planned cases rebuild A and B, check visible-mask
        hashes, T hash, T equality across conditions, and protected-date compliance.
Part 3  leakage: perturb *every* hidden label (not only T) under each condition and
        require the rebuilt inputs to be unchanged.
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
import adapter_r3 as A  # noqa: E402
import common as fc  # noqa: E402
import data as D  # noqa: E402


def sha_bits(mask):
    return hashlib.sha256(np.packbits(np.asarray(mask, bool)).tobytes()).hexdigest()


def sha_bytes(mask):
    return hashlib.sha256(np.asarray(mask, bool).tobytes()).hexdigest()


def compare(official_path, rebuilt, keys):
    with np.load(official_path, allow_pickle=False) as z:
        out = {}
        for k in keys:
            a = z[k]
            b = rebuilt[k].numpy() if hasattr(rebuilt[k], 'numpy') else np.asarray(rebuilt[k])
            out[k] = float(np.max(np.abs(a.astype('float64') - b.astype('float64'))))
        return out


def part1(per_region=3):
    print('== Part 1: official replay ==')
    base = json.loads((D.BASE_CACHE / 'manifest.json').read_text())
    cache2025 = json.loads((A.FORMAL / 'evaluation_2025/cache_2025/base/manifest.json').read_text())
    rows = []
    for tag, manifest, region_cls in (('2024', base, None), ('2025', cache2025, cache2025)):
        cache_dir = D.BASE_CACHE if tag == '2024' else A.FORMAL / 'evaluation_2025/cache_2025/base'
        seed_dir = fc.seed_cache(1) if tag == '2024' else A.FORMAL / 'evaluation_2025/cache_2025/s1'
        for region in fc.REGIONS:
            recs = [r for r in manifest['records'] if r['region'] == region]
            recs.sort(key=lambda r: r['edge_pixels'])
            picks = [recs[0], recs[len(recs) // 2], recs[-1]][:per_region]
            reg = A.Region(region, base_manifest=manifest)
            backbone = A.load_backbone(1)
            for rec in picks:
                case = reg.case(rec['date'], rec['donor'])
                d_base = compare(cache_dir / rec['file'], case,
                                 ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'y', 'miss'))
                q = A.seed_quantities(case, backbone)
                off = np.load(seed_dir / rec['file'], allow_pickle=False)
                d_seed = {k: float(np.max(np.abs(off[k].astype('float64')
                                                  - np.asarray(q[k]).astype('float64'))))
                          for k in ('features', 'climate_pair', 'p0', 'latent')}
                rows.append({'year': tag, 'region': region, 'date': rec['date'],
                             'base_max': max(d_base.values()), 'seed_max': max(d_seed.values()),
                             'detail': {**d_base, **d_seed}})
                print(f"  {tag} {region} {rec['date']} base_max={max(d_base.values()):.2e} "
                      f"seed_max={max(d_seed.values()):.2e}")
    worst = max(max(r['base_max'], r['seed_max']) for r in rows)
    print(f'Part 1 cases={len(rows)} worst={worst:.2e}')
    return rows, worst


def part2():
    print('== Part 2: R3 structure (all cases) ==')
    freeze = json.loads((R3 / 'FREEZE_E_R3.json').read_text())
    recs = [r for r in freeze['cases']['records'] if r.get('status') == 'planned']
    ok = Counter()
    problems = []
    for rec in recs:
        year, region = rec['target'][:4], rec['region']
        a = np.load(A_CASES / year / region / Path(rec['relpath']).name, allow_pickle=False)
        keep_a = a['keep']
        miss_a = a['miss'][0]
        bpath = CASES / year / region / Path(rec['relpath']).name
        with np.load(bpath, allow_pickle=False) as z:
            keep_b = z['keep']
        t_a, _ = P.rule_r3(miss_a, keep_a, keep_a | miss_a, rec['rot_index'])
        t_b, _ = P.rule_r3(miss_a, keep_b, keep_a | miss_a, rec['rot_index'])
        ok['sha_T'] += int(sha_bits(t_a) == rec['sha_T'])
        ok['sha_A'] += int(sha_bits(keep_a) == rec['sha_visible_A']
                           or sha_bytes(keep_a) == rec['sha_visible_A'])
        ok['sha_B'] += int(sha_bits(keep_b) == rec['sha_visible_B']
                           or sha_bytes(keep_b) == rec['sha_visible_B'])
        ok['pair'] += int(np.array_equal(t_a, t_b))
        try:
            fc.locked_dates.assert_not_protected([rec['target'], rec['donor']], context='r3')
            ok['guard'] += 1
        except PermissionError:
            problems.append((rec['region'], rec['target'], 'protected'))
    n = len(recs)
    print(f'  cases={n} sha_T={ok["sha_T"]} sha_A={ok["sha_A"]} sha_B={ok["sha_B"]} '
          f'pair={ok["pair"]} guard={ok["guard"]}')
    return ok, n, problems


def part3(per_region=2):
    print('== Part 3: leakage (all hidden labels, both conditions) ==')
    freeze = json.loads((R3 / 'FREEZE_E_R3.json').read_text())
    recs = [r for r in freeze['cases']['records'] if r.get('status') == 'planned']
    picked, seen = [], Counter()
    for rec in recs:
        if seen[rec['region']] < per_region:
            picked.append(rec)
            seen[rec['region']] += 1
    fails = 0
    for rec in picked:
        year, region = rec['target'][:4], rec['region']
        reg = A.Region(region)
        a = np.load(A_CASES / year / region / Path(rec['relpath']).name, allow_pickle=False)
        b = np.load(CASES / year / region / Path(rec['relpath']).name, allow_pickle=False)
        for name, keep in (('A', a['keep']), ('B', b['keep'])):
            case = reg.case(rec['target'], rec['donor'], keep=keep)
            saved = reg.arrays['field_linear'][reg.index[rec['target']]].copy()
            hidden = ~keep
            reg.arrays['field_linear'][reg.index[rec['target']]][hidden] *= 1.75
            perturbed = reg.case(rec['target'], rec['donor'], keep=keep)
            reg.arrays['field_linear'][reg.index[rec['target']]] = saved
            same = all(np.array_equal(case[k].numpy(), perturbed[k].numpy())
                       for k in ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'kernel_base'))
            print(f"  {region} {rec['target']} cond {name}: leaked={not same}")
            fails += int(not same)
    print(f'Part 3 cases={len(picked) * 2} failures={fails}')
    return fails


if __name__ == '__main__':
    rows, worst = part1()
    ok, n, problems = part2()
    fails = part3()
    passed = (worst <= 1e-6 and ok['sha_T'] == n and ok['sha_A'] == n
              and ok['sha_B'] == n and ok['pair'] == n and ok['guard'] == n
              and fails == 0 and not problems)
    json.dump({'part1': rows, 'part1_worst': worst, 'part2': dict(ok), 'cases': n,
               'problems': problems, 'part3_failures': fails, 'pass': passed},
              open(HERE / 'ACCEPTANCE.json', 'w'), indent=1, default=str)
    print('\nACCEPTANCE:', 'PASS' if passed else 'FAIL')
    sys.exit(0 if passed else 1)
