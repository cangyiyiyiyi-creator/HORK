"""Binding audit: do the frozen records, checkpoints and result files agree?

The runner (`run_arms.py`) checked the source cache and the case index but did
not re-verify `GANSU_FREEZE.json['dependencies']`. This script closes that gap
and additionally binds the result files to the frozen case list.

It never re-scores: it reads hashes, manifests and the stored per-case rows.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / 'q1_hokr_spatial_transfer_v5_20261021'
for p in (str(V5),):
    if p not in sys.path:
        sys.path.insert(0, p)
import adapter_v5 as A  # noqa: E402

EVAL = A.FORMAL / 'evaluation_2025'
if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))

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


def main():
    freeze = json.loads(FREEZE.read_text())
    cases = json.loads(CASES.read_text())
    checks, failures = {}, []

    def record(name, ok, detail=None):
        checks[name] = {'ok': bool(ok), 'detail': detail}
        if not ok:
            failures.append({'check': name, 'detail': detail})

    record('ready_for_scoring', freeze.get('ready_for_scoring') is True)
    record('case_index_sha256', sha(CASES) == freeze['case_index_sha256'],
           freeze['case_index_sha256'])

    for relative, digest in freeze['source_cache'].items():
        record('source:' + relative, sha(A.ROOT / relative) == digest, digest)

    for name, digest in freeze['dependencies'].items():
        if name == 'prereg_sha256':
            path = HERE / 'PREREG.md'
        elif name == 'freeze_script_sha256':
            path = HERE / 'freeze_gansu.py'
        elif name == 'adapter_v5_sha256':
            path = V5 / 'adapter_v5.py'
        elif name == 'selected_freeze_sha256':
            path = A.FORMAL / 'FREEZE_SELECTED.json'
        elif name == 'formal_source_freeze_sha256':
            path = A.FORMAL / 'FREEZE.json'
        elif name == 'evaluation_2025_source_freeze_sha256':
            path = EVAL / 'FREEZE_2025_SOURCE.json'
        elif name == 'multiyear_method_sha256':
            path = A.ROOT / 'research_v2/multiyear_method.py'
        elif name == 'train_multiyear_fusion_sha256':
            path = A.ROOT / 'research_v2/train_multiyear_fusion.py'
        else:
            raise RuntimeError('unhandled dependency: ' + name)
        record('dependency:' + name, sha(path) == digest, digest)

    # model checkpoints, seed caches and all frozen runs (hashes inside FREEZE_SELECTED)
    import common_2025 as E
    try:
        E.verify_sources_2025()
        E.verify_selected()
        record('frozen_models_and_sources', True)
    except Exception as error:  # pragma: no cover - audit path
        record('frozen_models_and_sources', False, f'{type(error).__name__}: {error}')

    index = {(r['date'], r['donor']): r for r in cases['records']}
    expected_months = {int(y): set(v) for y, v in freeze['included_months'].items()}
    for seed in (0, 1, 2):
        path = OUT / f'results_seed{seed}.json'
        payload = json.loads(path.read_text())
        config = payload['config']
        record(f's{seed}:case_index', config['case_index_sha256'] == freeze['case_index_sha256'])
        mode = config['numeric_mode']
        record(f's{seed}:numeric_mode',
               mode == {'threads': 2, 'deterministic_algorithms': True,
                        'cudnn_benchmark': False, 'cudnn_allow_tf32': False,
                        'matmul_allow_tf32': False}, mode)
        record(f's{seed}:rows', len(payload['rows']) == len(index), len(payload['rows']))
        bad = []
        for row in payload['rows']:
            key = (row['date'], row['donor'])
            if key not in index:
                bad.append({'date': row['date'], 'problem': 'not in frozen index'})
                continue
            frozen_row = index[key]
            if row['n_miss'] != frozen_row['n_miss']:
                bad.append({'date': row['date'], 'problem': 'n_miss changed'})
            if row['n_keep'] != frozen_row['n_keep']:
                bad.append({'date': row['date'], 'problem': 'n_keep changed'})
            for arm in ARMS:
                value = row[f'mae_{arm}']
                if not (isinstance(value, float) and value == value and value >= 0):
                    bad.append({'date': row['date'], 'problem': f'invalid mae_{arm}'})
        record(f's{seed}:row_binding', not bad, bad[:5] or None)
        months_by_year, counts_by_year = {}, {}
        for row in payload['rows']:
            months_by_year.setdefault(row['year'], set()).add(row['month'])
            counts_by_year[row['year']] = counts_by_year.get(row['year'], 0) + 1
        record(f's{seed}:months',
               all(months <= expected_months[int(year)]
                   for year, months in months_by_year.items()),
               {str(k): sorted(v) for k, v in months_by_year.items()})
        record(f's{seed}:year_counts',
               {str(k): v for k, v in counts_by_year.items()} == freeze['case_counts'],
               counts_by_year)

    paths = [OUT / f'results_seed{s}.json' for s in (0, 1, 2)]
    paths += [HERE / 'RESULTS.json', HERE / 'RESULTS_V2.json', HERE / 'RESULTS_V2.md',
              HERE / 'STATS_V2_SPEC.md', HERE / 'ERRATUM_METRIC_V1.md']
    artifacts = {p.name: sha(p) for p in paths if p.exists()}

    post_hoc = {name: sha(HERE / name) for name in
                ('run_arms.py', 'stats_v2.py', 'summarise.py', 'audit_binding.py')
                if (HERE / name).exists()}

    payload = {
        'checks': checks,
        'n_checks': len(checks),
        'failures': failures,
        'pass_all': not failures,
        'artifacts': artifacts,
        'post_hoc_binding': {
            'note': 'the runner and the statistics scripts were written after the freeze; '
                    'they are not covered by the pre-run freeze and are hashed here for '
                    'traceability only',
            'hashes': post_hoc,
        },
        'freeze_dependencies_checked': sorted(freeze['dependencies']),
    }
    (HERE / 'BINDING_AUDIT.json').write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + '\n')
    print(json.dumps({'n_checks': len(checks), 'failures': failures,
                      'pass_all': payload['pass_all'],
                      'post_hoc': sorted(post_hoc)}, indent=1))


if __name__ == '__main__':
    main()
