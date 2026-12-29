"""Reconstruct and verify the frozen HOKR files downloaded from Zenodo."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).resolve().parents[1] / 'reproducibility/submission_20261229/ZENODO_CHUNKS.json')
    arguments = parser.parse_args()
    manifest = json.loads(arguments.manifest.read_text())
    directory = arguments.directory.resolve()
    for specification in manifest['files']:
        target = directory / specification['name']
        digest = hashlib.sha256()
        if len(specification['chunks']) == 1 and specification['chunks'][0]['name'] == specification['name']:
            with target.open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
        else:
            if target.exists():
                raise SystemExit(f'Output already exists: {target}')
            temporary = target.with_suffix(target.suffix + '.partial')
            with temporary.open('xb') as output:
                for chunk in specification['chunks']:
                    path = directory / chunk['name']
                    chunk_digest = hashlib.sha256()
                    if path.stat().st_size != chunk['bytes']:
                        raise SystemExit(f'Wrong byte size: {path.name}')
                    with path.open('rb') as stream:
                        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                            chunk_digest.update(block)
                            digest.update(block)
                            output.write(block)
                    if chunk_digest.hexdigest() != chunk['sha256']:
                        raise SystemExit(f'SHA-256 mismatch: {path.name}')
            if digest.hexdigest() != specification['sha256']:
                raise SystemExit(f'SHA-256 mismatch: {target.name}')
            temporary.rename(target)
        if target.stat().st_size != specification['bytes'] or digest.hexdigest() != specification['sha256']:
            raise SystemExit(f'File verification failed: {target.name}')
        print(f'Verified {target.name}')
    target = directory / 'HOKR_GMD_ARCHIVE_20261227.tar.zst'
    temporary = target.with_suffix(target.suffix + '.partial')
    if target.exists():
        raise SystemExit(f'Output already exists: {target}')
    digest = hashlib.sha256()
    with temporary.open('xb') as output:
        for number in range(1, 14):
            with (directory / f'{target.name}.part{number:02d}').open('rb') as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                    digest.update(block)
                    output.write(block)
    if digest.hexdigest() != manifest['original_archive_sha256']:
        raise SystemExit('Reconstructed archive SHA-256 mismatch')
    temporary.rename(target)
    print(f'Verified full archive {target.name}: {digest.hexdigest()}')


if __name__ == '__main__':
    main()
