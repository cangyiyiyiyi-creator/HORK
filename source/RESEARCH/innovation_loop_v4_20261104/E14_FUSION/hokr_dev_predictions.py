"""E14 step 2: HOKR per-pixel predictions on the same 436 dev cases as Table X.

The mask-aware baselines were scored on a 436-case development subset taken from
`SWJ_NORMAL_SEED0_V1_20261102/SELECTION.json`.  To fuse against them we need the
frozen HOKR corrector's per-pixel prediction on exactly those cases, in exactly
that order, stored in the same `p<index>` layout that `dl_gapfill.py` writes.

Reads the frozen cache and the frozen checkpoint only; writes nothing outside E14.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

P = Path(__file__).resolve().parent
ROOT = next(x for x in P.parents if (x / 'research_v3').is_dir())
FORMAL = ROOT / 'RESEARCH/method_parallel_v1/q1_three_methods_formal_v1_20261019'
SWJ = ROOT / 'RESEARCH/codex_mainline_v1_20261101/SWJ_NORMAL_SEED0_V1_20261102'
sys.path.insert(0, str(FORMAL))

import common as fc  # noqa: E402
import train as T  # noqa: E402
from models import build_corrector  # noqa: E402

KEYS = T.CORRECTOR_KEYS['meta']


def main():
    selection = json.loads((SWJ / 'SELECTION.json').read_text())['records']
    dev = [r for r in selection if r['split'] == 'dev']
    cache = fc.seed_cache(0)
    manifest = json.loads((cache / 'manifest.json').read_text())
    by_file = {r['file']: r for r in manifest['records']}
    missing = [r['file'] for r in dev if r['file'] not in by_file]
    if missing:
        raise RuntimeError(f'{len(missing)} selection files absent from cache_s0')

    cases = T.SeedCases([by_file[r['file']] for r in dev], True)
    cases.bind(cache)
    model = build_corrector('cams_hidden', manifest['statistics'],
                            manifest['latent_statistics'])
    ckpt = fc.run_dir('corrector', 0, 'cams_hidden') / 'selected.pt'
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model = model.cuda().eval()

    payload = {'meta_records': []}
    with torch.no_grad():
        for i in range(len(dev)):
            case = cases[i]
            pred = model(*T.stack([case], KEYS, 'cuda')).cpu().numpy()[0, 0]
            miss = case['miss'][0].numpy().astype(bool)
            keep = case['keep'][0].numpy().astype(bool)
            observed = case['observed'][0].numpy()
            if not np.allclose(pred[keep], observed[keep], atol=1e-6):
                raise RuntimeError(f'visible pixels not preserved at {i}')
            payload['p' + str(i)] = pred[miss].astype(np.float32)
            payload['meta_records'].append(
                {'region': dev[i]['region'], 'date': dev[i]['date'],
                 'donor': dev[i]['donor'], 'file': dev[i]['file']})
    np.savez_compressed(P / 'hokr_s0_predictions.npz', **payload)
    (P / 'hokr_s0_cases.json').write_text(json.dumps(payload['meta_records'],
                                                    ensure_ascii=False, indent=1))
    print(json.dumps({'cases': len(dev), 'checkpoint': str(ckpt)}))


if __name__ == '__main__':
    main()
