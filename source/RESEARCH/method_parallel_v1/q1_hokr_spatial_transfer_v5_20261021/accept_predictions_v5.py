"""v5 acceptance step 2: reproduce archived predictions, then perturb hidden labels.

For each (region, seed) the archived development rows in
`q1_formal_<arm>_s<seed>_v1/selected_dev.json` carry a per-case MAE.  Rebuilding
the very same case and running the frozen weights must reproduce that MAE; the
pipeline is deterministic, so the tolerance is 1e-6 and it is not relaxed.

The label-perturbation test multiplies hidden targets by 1.75, rebuilds the case
and reruns the model: inputs, kernel features and predictions must be unchanged,
because no label value may enter the inference path.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter_v5 as A  # noqa: E402

TOL = 1e-6
MANIFEST = A.CAMS_CACHE / 'manifest.json'
ARMS = (('cams_hidden', 'hokr'), ('climate_hidden', 'climate'), ('unet_coords', 'strong'))


def archived_rows(arm, seed):
    path = A.fc.run_dir('corrector', seed, arm) / 'selected_dev.json' if arm != 'unet_coords' \
        else A.fc.run_dir('strong', seed) / 'selected_dev.json'
    return {(r['region'], r['date'], r['donor']): r for r in json.loads(path.read_text())}


def pick_cases(manifest, per_region=2):
    rows = [r for r in manifest['records'] if r['split'] == 'dev']
    out, seen = [], {}
    for r in rows:
        seen.setdefault(r['region'], 0)
        if seen[r['region']] < per_region:
            out.append(r)
            seen[r['region']] += 1
    return out


def main():
    manifest = json.loads(MANIFEST.read_text())
    cases = pick_cases(manifest)
    regions = {}
    results = []
    perturb = []
    for record in cases:
        region = record['region']
        if region not in regions:
            regions[region] = A.Region(region, beta=manifest['regions'][region]['bridge_beta'],
                                       climate_beta=manifest['regions'][region]['climate_bridge_beta'])
        reg = regions[region]
        case = reg.case(record['date'], record['donor'])
        if case is None:
            results.append(dict(region=region, date=record['date'], rebuilt=False))
            continue
        for seed in (0, 1, 2):
            backbone = A.load_backbone(seed)
            q = A.seed_quantities(case, backbone)
            stats, latent_stats = A.seed_stats(seed)
            for arm, label in ARMS:
                if arm == 'unet_coords':
                    model = A.load_strong(seed)
                    prediction = A.predict_strong(model, case)
                    ref = archived_rows('unet_coords', seed)
                else:
                    model = A.load_corrector(seed, arm, stats, latent_stats)
                    prediction = A.predict_corrector(model, case, q)
                    ref = archived_rows(arm, seed)
                mae = A.case_mae(prediction, case)
                archived = ref.get((region, record['date'], record['donor']))
                diff = None if archived is None else abs(mae - archived['mae'])
                results.append(dict(region=region, date=record['date'], seed=seed, arm=label,
                                    computed=mae, archived=None if archived is None else archived['mae'],
                                    abs_diff=diff, ok=(diff is not None and diff <= TOL)))
        # label perturbation on this case (hidden targets only)
        hidden = case['miss'][0].numpy().astype(bool)
        saved = reg.arrays['field_linear'][reg.index[record['date']]].copy()
        reg.arrays['field_linear'][reg.index[record['date']]][hidden] *= 1.75
        perturbed = reg.case(record['date'], record['donor'])
        reg.arrays['field_linear'][reg.index[record['date']]] = saved
        same_inputs = all(torch.equal(case[k], perturbed[k])
                          for k in ('xs', 'xt', 'xc', 'extra', 'extra_climate', 'kernel_base'))
        backbone = A.load_backbone(0)
        q0 = A.seed_quantities(case, backbone)
        q1 = A.seed_quantities(perturbed, backbone)
        same_features = all(np.array_equal(q0[k], q1[k]) for k in ('features', 'climate_pair', 'p0', 'latent', 'raw'))
        stats, latent_stats = A.seed_stats(0)
        model = A.load_corrector(0, 'cams_hidden', stats, latent_stats)
        p0 = A.predict_corrector(model, case, q0)
        p1 = A.predict_corrector(model, perturbed, q1)
        climate_model = A.load_corrector(0, 'climate_hidden', stats, latent_stats)
        c0 = A.predict_corrector(climate_model, case, q0)
        c1 = A.predict_corrector(climate_model, perturbed, q1)
        strong = A.load_strong(0)
        s0, s1 = A.predict_strong(strong, case), A.predict_strong(strong, perturbed)
        perturb.append(dict(region=region, date=record['date'], inputs_unchanged=bool(same_inputs),
                            features_unchanged=bool(same_features),
                            hokr_prediction_identical=bool(np.array_equal(p0, p1)),
                            climate_prediction_identical=bool(np.array_equal(c0, c1)),
                            strong_prediction_identical=bool(np.array_equal(s0, s1))))
    missing = [r for r in results if r.get('archived') is None]
    bad = [r for r in results if not r.get('ok')]
    payload = dict(tolerance=TOL, compared=len(results), failures=bad,
                   missing_reference=missing,
                   worst_abs_diff=max((r['abs_diff'] for r in results if r.get('abs_diff') is not None), default=None),
                   perturbation=perturb, rows=results)
    payload['pass_all'] = bool(not bad and not missing and all(
        p['inputs_unchanged'] and p['features_unchanged'] and p['hokr_prediction_identical']
        and p['climate_prediction_identical'] and p['strong_prediction_identical']
        for p in perturb))
    (HERE / 'PREDICTION_ACCEPTANCE_V5.json').write_text(json.dumps(payload, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps(dict(pass_all=payload['pass_all'], compared=len(results), failures=len(bad),
                          missing=len(missing), worst=payload['worst_abs_diff']), indent=1))
    for r in bad[:6]:
        print('FAIL', r)
    for p in perturb:
        print('perturb', p)


if __name__ == '__main__':
    main()
