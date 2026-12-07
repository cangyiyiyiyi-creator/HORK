import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / 'locked_date_guard_v2'))
import locked_dates

REGIONS = ('ncp', 'yrd', 'scb')
SEEDS = (0, 1, 2)

BASE = HERE.parent / 'q1_cams_innovation_full_s0_v1_20261019'
BASE_CACHE = BASE / 'cache'
KERNEL = HERE.parent / 'q1_c3k_cams_s0_v1_20261019'
KERNEL_CACHE = KERNEL / 'kernel_inputs'
FICA = HERE.parent / 'q1_fica_cams_s0_v1_20261019'
CAMS = HERE.parent / 'q1_cams_gee_full_20261019/full'
DATA = ROOT / 'RESEARCH/data/q1_multiregion_point_v1'
RUNS = ROOT / 'RESEARCH/runs'

BACKBONE_STEPS = 4800
STRONG_STEPS = 7200
CONTINUE_STEPS = 2400
CORRECTOR_STEPS = 2400
VALIDATION_EVERY = 200

# Core methods and pre-registered structural/controls.
CORRECTOR_ARMS = (
    'satellite_coarse',      # OSLR, no CAMS, low-frequency constrained
    'satellite_fine',        # OSLR same parameters, full-resolution, no CAMS
    'cams_fit',              # COKR, CAMS
    'climate_fit',           # COKR exact no-CAMS control
    'cams_unconditioned',    # COKR without calibrated posterior to corrector
    'cams_no_aux',           # COKR hidden-only loss (no visible-point auxiliary term)
    'cams_hidden',           # HOKR hierarchical, CAMS
    'climate_hidden',        # HOKR exact no-CAMS control
    'cams_hidden_global',    # HOKR global, no local calibration, CAMS
    'climate_hidden_global', # HOKR global, no local calibration, exact no-CAMS
)
COKR_ARMS = ('cams_fit', 'climate_fit', 'cams_unconditioned', 'cams_no_aux')
OSLR_ARMS = ('satellite_coarse', 'satellite_fine')
HOKR_ARMS = ('cams_hidden', 'climate_hidden', 'cams_hidden_global', 'climate_hidden_global')

# Primary family per seed.  The report resolves __unet__, __strong__ and __continue__.
PRIMARY_COMPARISONS = (
    ('cokr_cams_vs_exact_climate', 'cams_fit', 'climate_fit'),
    ('hokr_cams_vs_exact_climate', 'cams_hidden', 'climate_hidden'),
    ('hokr_local_vs_global', 'cams_hidden', 'cams_hidden_global'),
    ('oslr_lowfreq_vs_fullres', 'satellite_coarse', 'satellite_fine'),
    ('cokr_vs_strong_unet', 'cams_fit', '__strong__'),
    ('hokr_vs_strong_unet', 'cams_hidden', '__strong__'),
    ('oslr_vs_satellite_unet', 'satellite_coarse', '__unet__'),
    ('continue_vs_backbone', '__continue__', '__unet__'),
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def run_dir(kind, seed, arm=None):
    if kind == 'backbone':
        return RUNS / f'q1_formal_unet_s{seed}_v1'
    if kind == 'strong':
        return RUNS / f'q1_formal_unet_coords_s{seed}_v1'
    if kind == 'continue':
        return RUNS / f'q1_formal_unet_continue_s{seed}_v1'
    if kind == 'corrector':
        if arm not in CORRECTOR_ARMS:
            raise ValueError(arm)
        return RUNS / f'q1_formal_{arm}_s{seed}_v1'
    raise ValueError(kind)


def seed_cache(seed):
    return HERE / f'cache_s{seed}'


def freeze_sources():
    sources = list(HERE.glob('*.py')) + [HERE / 'PREREG.md']
    for folder in ('research_v2', 'research_v3', 'fusion_kit'):
        sources += list((ROOT / folder).rglob('*.py'))
    sources += [ROOT / 'train_fusion.py']
    sources += list((HERE.parent / 'locked_date_guard_v2').glob('*.py'))
    sources += [ROOT / 'RESEARCH/observation_aware_v4/protocol.json']
    sources += [BASE_CACHE / 'manifest.json', KERNEL / 'KERNEL_FREEZE.json']
    payload = {str(p.relative_to(ROOT)): sha(p) for p in sources if p.is_file()}
    destination = HERE / 'FREEZE.json'
    if destination.exists():
        if json.loads(destination.read_text()) != payload:
            raise RuntimeError('formal source/config freeze changed; use a new package version')
    else:
        write(destination, payload)
    return payload


def verify_freeze():
    f = json.loads((HERE / 'FREEZE.json').read_text())
    for p, digest in f.items():
        if sha(ROOT / p) != digest:
            raise RuntimeError('formal freeze mismatch: ' + p)
    return sha(HERE / 'FREEZE.json')


def assert_no_2025(records):
    for r in records:
        if r['date'][:4] == '2025' or r['donor'][:4] == '2025':
            raise RuntimeError('2025 is forbidden before FREEZE_SELECTED')
        locked_dates.assert_not_protected([r['date'], r['donor']], context='formal dev case')
