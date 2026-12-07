"""Verify tracked release bytes and Python syntax, using the standard library."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / 'provenance/MANIFEST_SHA256.json').read_text(encoding='utf-8'))
    errors = []
    syntax_count = 0
    for relative, expected in manifest['files'].items():
        path = ROOT / relative
        if not path.is_file() or path.is_symlink():
            errors.append({'path': relative, 'reason': 'missing_or_symlink'})
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            errors.append({'path': relative, 'reason': 'sha256_mismatch'})
        if path.suffix == '.py':
            try:
                ast.parse(path.read_text(encoding='utf-8-sig'), filename=relative)
                syntax_count += 1
            except SyntaxError:
                errors.append({'path': relative, 'reason': 'syntax_error'})
    print(json.dumps({'passed': not errors, 'hash_checks': len(manifest['files']),
                      'python_syntax_checks': syntax_count, 'errors': errors}, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
