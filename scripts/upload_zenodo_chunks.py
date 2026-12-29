"""Transfer small, independently verifiable chunks to the fixed Zenodo draft."""
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

from upload_zenodo_from_github import API, DEPOSITION_ID, HEADERS, REPOSITORY, TAG, TOKEN, request_json

MANIFEST = json.loads((Path(__file__).resolve().parents[1] / 'reproducibility/submission_20261229/ZENODO_CHUNKS.json').read_text())


def run_curl(url, output, *, upload=None):
    config = f'header = "Authorization: Bearer {TOKEN}"\n'
    arguments = ['curl', '--config', '-', '--fail-with-body', '--silent', '--show-error',
                 '--connect-timeout', '30', '--speed-time', '300', '--speed-limit', '1024',
                 '--max-time', '1200', '--output', str(output), '--write-out', '%{http_code}']
    if upload:
        arguments += ['--upload-file', str(upload), '--header', 'Content-Type: application/octet-stream']
    result = subprocess.run(arguments + [url], input=config, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode:
        print(f'Transfer returned HTTP {result.stdout}, curl exit {result.returncode}', flush=True)
        if output.exists() and output.stat().st_size < 2048:
            print(output.read_text(errors='replace'), flush=True)
    return result.returncode


def remote_files():
    return {file['filename']: file for file in request_json(API + '/files', authenticated=True)}


def verify_remote(remote, chunk):
    assert int(remote.get('filesize', remote.get('size'))) == chunk['bytes'], chunk['name']
    assert remote['checksum'].removeprefix('md5:') == chunk['md5'], chunk['name']


def upload_group(group):
    specification = next(file for file in MANIFEST['files'] if file['group'] == group)
    release = request_json(f'https://api.github.com/repos/{REPOSITORY}/releases/tags/{TAG}')
    asset = next(asset for asset in release['assets'] if asset['name'] == specification['name'])
    assert asset['size'] == specification['bytes']
    assert asset['digest'] == 'sha256:' + specification['sha256']
    record = request_json(API, authenticated=True)
    assert not record['submitted']
    bucket = record['links']['bucket']
    receipt = []
    selected_chunk = os.environ.get('CHUNK_NAME')
    with tempfile.TemporaryDirectory(prefix='hokr-chunks-') as temporary:
        folder = Path(temporary)
        original = folder / specification['name']
        print(f'Downloading frozen asset {original.name}', flush=True)
        subprocess.run(['curl', '--fail', '--location', '--silent', '--show-error', '--retry', '3',
                        '--output', str(original), asset['browser_download_url']], check=True)
        digest = hashlib.sha256()
        with original.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        assert original.stat().st_size == specification['bytes'] and digest.hexdigest() == specification['sha256']
        with original.open('rb') as stream:
            for chunk in specification['chunks']:
                if selected_chunk and chunk['name'] != selected_chunk:
                    continue
                previous = remote_files().get(chunk['name'])
                if previous:
                    verify_remote(previous, chunk)
                    print(f'Already uploaded {chunk["name"]}', flush=True)
                    receipt.append(dict(chunk, zenodo_md5_verified=True))
                    continue
                stream.seek(chunk['offset'])
                content = stream.read(chunk['bytes'])
                assert hashlib.sha256(content).hexdigest() == chunk['sha256']
                part = folder / chunk['name']
                part.write_bytes(content)
                del content
                url = bucket.rstrip('/') + '/' + urllib.parse.quote(chunk['name'])
                for attempt in range(6):
                    print(f'Uploading {chunk["name"]} ({chunk["bytes"]:,} bytes), attempt {attempt + 1}', flush=True)
                    code = run_curl(url, folder / 'response.json', upload=part)
                    previous = remote_files().get(chunk['name'])
                    if previous:
                        verify_remote(previous, chunk)
                        break
                    print(f'Retrying {chunk["name"]}, curl exit {code}', flush=True)
                    time.sleep(5 * (attempt + 1))
                else:
                    raise RuntimeError(f'Upload failed for {chunk["name"]}')
                print(f'Verified server checksum {chunk["name"]}', flush=True)
                receipt.append(dict(chunk, zenodo_md5_verified=True))
                part.unlink()
    Path('ZENODO_CHUNK_RECEIPT.json').write_text(json.dumps({'group':group,'chunks':receipt},indent=2)+'\n')


def verify_all():
    files = remote_files()
    receipts = []
    archive_digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix='hokr-verify-') as temporary:
        items = [(specification, chunk) for specification in MANIFEST['files']
                 for chunk in specification['chunks']]

        def download(item):
            _, chunk = item
            assert chunk['name'] in files, chunk['name']
            remote = files[chunk['name']]
            verify_remote(remote, chunk)
            output = Path(temporary) / chunk['name']
            for attempt in range(4):
                if run_curl(remote['links']['download'], output) == 0:
                    return output
            raise RuntimeError(f'Could not download Zenodo chunk {chunk["name"]}')

        with ThreadPoolExecutor(max_workers=6) as pool:
            pending = {index:pool.submit(download, item)
                       for index, item in enumerate(items[:6])}
            digest = hashlib.sha256()
            for index, (specification, chunk) in enumerate(items):
                output = pending.pop(index).result()
                chunk_digest = hashlib.sha256()
                with output.open('rb') as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                        chunk_digest.update(block)
                        digest.update(block)
                        if specification['group'] != 'supplement':
                            archive_digest.update(block)
                assert output.stat().st_size == chunk['bytes'] and chunk_digest.hexdigest() == chunk['sha256'], chunk['name']
                output.unlink()
                receipts.append(dict(chunk, zenodo_download_sha256_verified=True))
                print(f'Zenodo download SHA-256 verified {chunk["name"]}', flush=True)
                if chunk is specification['chunks'][-1]:
                    assert digest.hexdigest() == specification['sha256'], specification['name']
                    digest = hashlib.sha256()
                next_index = index + 6
                if next_index < len(items):
                    pending[next_index] = pool.submit(download, items[next_index])
    assert archive_digest.hexdigest() == MANIFEST['original_archive_sha256']
    receipt = {'deposition_id':DEPOSITION_ID, 'original_archive_sha256':archive_digest.hexdigest(),
               'chunks':receipts, 'all_zenodo_download_sha256_verified':True}
    Path('ZENODO_CHUNK_VERIFICATION.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__ == '__main__':
    if os.environ.get('PREPARE_MATRIX') == 'true':
        present = remote_files()
        missing = []
        for specification in MANIFEST['files']:
            for chunk in specification['chunks']:
                if chunk['name'] in present:
                    verify_remote(present[chunk['name']], chunk)
                else:
                    missing.append({'group':specification['group'], 'name':chunk['name']})
        with Path(os.environ['GITHUB_OUTPUT']).open('a') as output:
            output.write('matrix=' + json.dumps({'include':missing}) + '\n')
            output.write('missing_count=' + str(len(missing)) + '\n')
        print(f'{len(missing)} missing chunks will be transferred.', flush=True)
    elif os.environ.get('VERIFY_ONLY') == 'true':
        verify_all()
    else:
        upload_group(os.environ['ASSET_GROUP'])
