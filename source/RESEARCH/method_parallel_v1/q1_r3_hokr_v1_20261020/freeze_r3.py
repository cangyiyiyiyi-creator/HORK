"""Freeze the R3-HOKR scoring inputs: code, weights, frozen cases, protocol."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R3 = HERE.parent / 'q1_eval_protocol_sensitivity_20261018'
FORMAL = HERE.parent / 'q1_three_methods_formal_v1_20261019'
RUNS = HERE.parents[1] / 'runs'

CODE = ['adapter_r3.py', 'case_builder.py', 'score_r3.py', 'acceptance.py', 'inspect_r3.py']
ARMS = {'HOKR': 'cams_hidden', 'COKR': 'cams_fit', 'OSLR': 'satellite_coarse'}
SEEDS = (0, 1, 2)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    payload = {
        'purpose': 'R3 connected-gap stress test applied to the frozen formal v1 models',
        'path': 'A (R3 donor/T/masks kept; v1 inputs rebuilt per visible set)',
        'protocol_sha256': sha(HERE / 'PREREG_R3_HOKR.md'),
        'r3_freeze_sha256': sha(R3 / 'FREEZE_E_R3.json'),
        'r3_cases_sha256': sorted({sha(p) for p in (R3 / 'cases_B_R3').glob('*/*/*.npz')}),
        'code': {name: sha(HERE / name) for name in CODE},
        'weights': {},
        'formal_freeze_sha256': sha(FORMAL / 'FREEZE.json'),
        'accepted': json.loads((HERE / 'ACCEPTANCE.json').read_text())['pass'],
        'numeric_mode': {'deterministic': True, 'tf32': False, 'cublas_workspace': ':4096:8'},
        'arms': ARMS,
        'seeds': list(SEEDS),
    }
    w = {}
    for s in SEEDS:
        w[f'backbone_s{s}'] = sha(RUNS / f'q1_formal_unet_s{s}_v1/selected.pt')
        w[f'strong_s{s}'] = sha(RUNS / f'q1_formal_unet_coords_s{s}_v1/selected.pt')
        for label, arm in ARMS.items():
            w[f'{label}_s{s}'] = sha(RUNS / f'q1_formal_{arm}_s{s}_v1/selected.pt')
    payload['weights'] = w
    out = HERE / 'FREEZE_R3_HOKR.json'
    out.write_text(json.dumps(payload, indent=1))
    print('wrote', out, 'cases_hashes', len(payload['r3_cases_sha256']),
          'weights', len(w), 'accepted', payload['accepted'])


if __name__ == '__main__':
    main()
