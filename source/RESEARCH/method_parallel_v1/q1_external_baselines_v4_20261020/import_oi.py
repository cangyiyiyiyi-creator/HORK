"""Import unchanged OI artifacts with their original hashes; never import VarNet."""
import argparse
import shutil
from bridge import HERE, ROOT, load, write, sha, run_dir, verify_selected

OLD = HERE.parent / 'q1_external_baselines_v3_20261020'
OLD_RUNS = ROOT / 'RESEARCH/runs/q1_external_baselines_v3_20261020'
RUNS = [('oi_cams', 0)] + [('oi_backbone', s) for s in (0, 1, 2)]


def verify_old():
    for rel, h in load(OLD/'FREEZE.json').items():
        if sha(ROOT/rel) != h:
            raise RuntimeError('Historical source changed: '+rel)
    selected = load(OLD/'SELECTED_FREEZE.json')
    if selected['source_sha256'] != sha(OLD/'FREEZE.json'):
        raise RuntimeError('Historical selected/source mismatch')
    for rel, h in selected['files'].items():
        if sha(ROOT/rel) != h:
            raise RuntimeError('Historical artifact changed: '+rel)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('dev', '2025'))
    stage = parser.parse_args().stage
    verify_old()
    if stage == '2025':
        verify_selected()
    evidence = {}
    for arm, seed in RUNS:
        src = OLD_RUNS/f'{arm}_s{seed}'; dst = run_dir(arm, seed)
        if stage == 'dev':
            manifest = load(src/'manifest.json')
            if manifest['arm'] != arm or manifest['seed'] != seed:
                raise RuntimeError('OI identity mismatch')
            evidence[str(dst.relative_to(ROOT))] = dict(source=str(src.relative_to(ROOT)), hashes={})
            dst.mkdir(parents=True, exist_ok=True)
            for name in ('manifest.json', *manifest['artifacts']):
                source = src/name; target = dst/name; h = sha(source)
                if target.exists() and sha(target) != h:
                    raise RuntimeError('Refuse to overwrite differing OI artifact')
                if not target.exists():
                    shutil.copy2(source, target)
                evidence[str(dst.relative_to(ROOT))]['hashes'][name] = h
        else:
            binding = load(HERE/'OI_IMPORT.json')
            expected = binding['evaluation_2025_sha256'][str((src/'evaluation_2025.json').relative_to(ROOT))]
            if sha(src/'evaluation_2025.json') != expected:
                raise RuntimeError('Imported 2025 artifact changed since source freeze')
            obj = load(src/'evaluation_2025.json')
            if obj['selected_freeze_sha256'] != sha(OLD/'SELECTED_FREEZE.json'):
                raise RuntimeError('Historical 2025 binding mismatch')
            for row in obj['rows']:
                if not row['date'].startswith('2025-'):
                    raise RuntimeError('Wrong evaluation year')
            obj['imported_from'] = dict(path=str((src/'evaluation_2025.json').relative_to(ROOT)),
                                       sha256=expected, selected_freeze_sha256=obj['selected_freeze_sha256'])
            obj['selected_freeze_sha256'] = sha(HERE/'SELECTED_FREEZE.json')
            target = dst/'evaluation_2025.json'
            if target.exists() and load(target) != obj:
                raise RuntimeError('Refuse to overwrite differing 2025 import')
            write(target, obj)
    if stage == 'dev':
        obj = dict(source_freeze=sha(OLD/'FREEZE.json'), source_selected=sha(OLD/'SELECTED_FREEZE.json'),
                   imports=evidence, evaluation_2025_sha256={
                       str((OLD_RUNS/f'{a}_s{s}'/'evaluation_2025.json').relative_to(ROOT)):
                       sha(OLD_RUNS/f'{a}_s{s}'/'evaluation_2025.json') for a,s in RUNS})
        target = HERE/'OI_IMPORT.json'
        if target.exists() and load(target) != obj:
            raise RuntimeError('OI import record changed')
        write(target, obj)
    print('Verified/imported four unchanged OI runs:', stage, flush=True)


if __name__ == '__main__':
    main()
