"""Nine frozen-arm inferences on the frozen Gansu case index (2024 and 2025).

Arms: `cams_hidden`, `climate_hidden`, `unet_coords` x seeds 0/1/2.
No training, no case selection here: the date/donor list is read from
`GANSU_CASES.json` and must match the hash stored in `GANSU_FREEZE.json`.

Numeric mode is the formal deterministic recipe stated in `PREREG.md` section 4
(TF32 off everywhere); it is applied identically to all arms and seeds.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / 'q1_hokr_spatial_transfer_v5_20261021'
if str(V5) not in sys.path:
    sys.path.insert(0, str(V5))
import adapter_v5 as A  # noqa: E402

REGION = 'nw_ganning'
DATA_ROOT = A.ROOT / 'RESEARCH/data/q1_spatial_transfer_v2'
FREEZE = HERE / 'GANSU_FREEZE.json'
CASES = HERE / 'GANSU_CASES.json'
OUT = HERE / 'results'
ARMS = ('cams_hidden', 'climate_hidden', 'unet_coords')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n')
    tmp.replace(path)


def main():
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before running')
    freeze = json.loads(FREEZE.read_text())
    if not freeze.get('ready_for_scoring'):
        raise RuntimeError('GANSU_FREEZE has ready_for_scoring=false')
    if sha(CASES) != freeze['case_index_sha256']:
        raise RuntimeError('case index hash does not match the freeze')
    for relative, digest in freeze['source_cache'].items():
        if sha(A.ROOT / relative) != digest:
            raise RuntimeError('frozen source cache changed: ' + relative)
    cases = json.loads(CASES.read_text())
    records = cases['records']
    if len(records) != sum(freeze['case_counts'].values()):
        raise RuntimeError('case count mismatch against the freeze')

    region = A.Region(REGION, data_root=DATA_ROOT,
                      beta=freeze['bridge_beta'],
                      climate_beta=freeze['climate_bridge_beta'])
    config = {
        'region': REGION,
        'case_index_sha256': freeze['case_index_sha256'],
        'numeric_mode': {'threads': 2, 'deterministic_algorithms': True,
                         'cudnn_benchmark': False, 'cudnn_allow_tf32': False,
                         'matmul_allow_tf32': False},
        'torch': torch.__version__,
        'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'arms': list(ARMS),
        'no_training': True,
    }
    print(json.dumps({**config, 'cases': len(records)}), flush=True)

    OUT.mkdir(exist_ok=True)
    for seed in (0, 1, 2):
        destination = OUT / f'results_seed{seed}.json'
        if destination.exists():
            print(json.dumps({'skip': str(destination), 'reason': 'exists'}), flush=True)
            continue
        strong = A.load_strong(seed)
        backbone = A.load_backbone(seed)
        stats, latent_stats = A.seed_stats(seed)
        correctors = {arm: A.load_corrector(seed, arm, stats, latent_stats)
                      for arm in ('cams_hidden', 'climate_hidden')}
        rows = []
        for index, record in enumerate(records):
            built = region.case(record['date'], record['donor'])
            if built is None:
                raise RuntimeError('frozen case failed to rebuild: ' + record['date'])
            miss = built['miss'][0].numpy().astype(bool)
            if int(miss.sum()) != record['n_miss']:
                raise RuntimeError('hidden-cell count changed: ' + record['date'])
            if built['cams_sha256'] != record['cams_sha256']:
                raise RuntimeError('CAMS input changed: ' + record['date'])
            case = dict(built)
            case['observed'] = built['xs'][0:1]
            q = A.seed_quantities(case, backbone)
            row = {'date': record['date'], 'donor': record['donor'],
                   'year': record['year'], 'month': record['month'],
                   'n_miss': int(miss.sum()), 'n_keep': record['n_keep']}
            row['mae_unet_coords'] = A.case_mae(A.predict_strong(strong, built), built)
            for arm in ('cams_hidden', 'climate_hidden'):
                prediction = A.predict_corrector(correctors[arm], case, q)
                row[f'mae_{arm}'] = A.case_mae(prediction, case)
            if not all(np.isfinite(row[f'mae_{arm}']) for arm in ARMS):
                raise FloatingPointError('non-finite MAE: ' + record['date'])
            rows.append(row)
            if (index + 1) % 100 == 0:
                print(json.dumps({'seed': seed, 'done': index + 1,
                                  'total': len(records)}), flush=True)
        write(destination, {'config': config, 'seed': seed, 'rows': rows})
        print(json.dumps({'seed': seed, 'rows': len(rows),
                          'mean': {arm: float(np.mean([r[f'mae_{arm}'] for r in rows]))
                                   for arm in ARMS}}), flush=True)
        del strong, backbone, correctors
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
