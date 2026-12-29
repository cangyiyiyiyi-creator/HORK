"""Transfer a pinned public GitHub release to an existing Zenodo draft."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REPOSITORY = 'cangyiyiyiyi-creator/HORK'
TAG = 'hokr-gmd-20261227'
SOURCE_COMMIT = '32071b430c56537f47491ad40ab8a6d01f3eac4b'
DEPOSITION_ID = 25742316
API = f'https://zenodo.org/api/deposit/depositions/{DEPOSITION_ID}'
TOKEN = os.environ['ZENODO_ACCESS_TOKEN']
HEADERS = {'Authorization': f'Bearer {TOKEN}', 'Accept': 'application/json',
           'User-Agent': 'HOKR-submission-archive/1.0'}
PROGRESS = {}
PROGRESS_LOCK = threading.Lock()


def update_progress(name, state, **details):
    with PROGRESS_LOCK:
        PROGRESS[name] = dict(state=state, updated_at=time.time(), **details)
        Path('TRANSFER_PROGRESS.json').write_text(json.dumps(PROGRESS, indent=2) + '\n')


def upload_position(process, path):
    descriptors = Path('/proc') / str(process.pid) / 'fd'
    for descriptor in descriptors.glob('*'):
        try:
            if descriptor.resolve() == path:
                info = descriptor.parent.parent / 'fdinfo' / descriptor.name
                return int(next(line.split()[1] for line in info.read_text().splitlines()
                                if line.startswith('pos:')))
        except (FileNotFoundError, ProcessLookupError, StopIteration):
            continue
    return 0


def request_json(url, *, authenticated=False, method='GET'):
    headers = HEADERS if authenticated else {'Accept': 'application/json', 'User-Agent': 'HOKR-submission-archive/1.0'}
    if urllib.parse.urlsplit(url).hostname == 'api.github.com':
        headers = dict(headers, Authorization='Bearer ' + os.environ['GITHUB_TOKEN'])
    for attempt in range(5):
        request = urllib.request.Request(url, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                content = response.read()
                return json.loads(content) if content else None
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code != 429:
                raise RuntimeError(f'HTTP {error.code} from {urllib.parse.urlsplit(url).hostname}') from None
            if attempt == 4:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(5 * (attempt + 1))


def check_remote(remote, asset, md5):
    size = remote.get('filesize', remote.get('size'))
    checksum = remote.get('checksum', '').removeprefix('md5:')
    if int(size) != asset['size'] or checksum != md5:
        raise RuntimeError(f"Zenodo checksum or byte-size mismatch for {asset['name']}")


def transfer(asset, bucket):
    name = asset['name']
    expected_sha256 = asset['digest'].removeprefix('sha256:')
    if len(expected_sha256) != 64:
        raise RuntimeError(f'Missing GitHub SHA-256 for {name}')
    with tempfile.TemporaryDirectory(prefix='hokr-upload-') as temporary:
        folder = Path(temporary)
        path = folder / name
        md5 = hashlib.md5()
        sha256 = hashlib.sha256()
        print(f'Downloading {name} ({asset["size"]:,} bytes)', flush=True)
        update_progress(name, 'downloading', total_bytes=asset['size'])
        with urllib.request.urlopen(asset['browser_download_url'], timeout=120) as response:
            with path.open('wb') as output:
                for block in iter(lambda: response.read(8 * 1024 * 1024), b''):
                    output.write(block)
                    md5.update(block)
                    sha256.update(block)
        if path.stat().st_size != asset['size'] or sha256.hexdigest() != expected_sha256:
            raise RuntimeError(f'GitHub download verification failed for {name}')
        local_md5 = md5.hexdigest()
        remote_files = request_json(API + '/files', authenticated=True)
        previous = next((item for item in remote_files if item['filename'] == name), None)
        if previous:
            check_remote(previous, asset, local_md5)
            print(f'Already verified in Zenodo: {name}', flush=True)
            return dict(name=name, bytes=asset['size'], sha256=expected_sha256,
                        md5=local_md5, zenodo_md5_verified=True)

        url = bucket.rstrip('/') + '/' + urllib.parse.quote(name)
        config = f'header = "Authorization: Bearer {TOKEN}"\n'
        config += 'header = "User-Agent: HOKR-submission-archive/1.0"\n'
        for attempt in range(5):
            print(f'Uploading {name}, attempt {attempt + 1}', flush=True)
            response_path = folder / 'response.json'
            process = subprocess.Popen([
                'curl', '--config', '-', '--fail-with-body', '--silent', '--show-error',
                '--connect-timeout', '30', '--speed-time', '300', '--speed-limit', '1024',
                '--max-time', '7200', '--header', 'Content-Type: application/octet-stream',
                '--upload-file', str(path), '--output', str(response_path), url,
            ], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            process.stdin.write(config)
            process.stdin.close()
            process.stdin = None
            while process.poll() is None:
                try:
                    process.communicate(timeout=30)
                except subprocess.TimeoutExpired:
                    position = upload_position(process, path)
                    print(f'Transfer progress {name}: {position:,}/{asset["size"]:,} bytes read', flush=True)
                    update_progress(name, 'uploading', total_bytes=asset['size'],
                                    bytes_read=position, attempt=attempt + 1)
            if process.returncode == 0:
                check_remote(json.loads(response_path.read_text()), asset, local_md5)
                update_progress(name, 'uploaded_md5_verified', total_bytes=asset['size'])
                print(f'Verified Zenodo size and MD5: {name}', flush=True)
                return dict(name=name, bytes=asset['size'], sha256=expected_sha256,
                            md5=local_md5, zenodo_md5_verified=True)
            remote_files = request_json(API + '/files', authenticated=True)
            previous = next((item for item in remote_files if item['filename'] == name), None)
            if previous:
                check_remote(previous, asset, local_md5)
                return dict(name=name, bytes=asset['size'], sha256=expected_sha256,
                            md5=local_md5, zenodo_md5_verified=True)
            print(f'Retrying {name} after curl exit {process.returncode}', flush=True)
            time.sleep(10 * (attempt + 1))
        raise RuntimeError(f'Upload failed for {name}')


def main():
    release = request_json(f'https://api.github.com/repos/{REPOSITORY}/releases/tags/{TAG}')
    if release['draft'] or release['target_commitish'] != SOURCE_COMMIT:
        raise RuntimeError('Unexpected GitHub release version')
    expected = ['HOKR_2026_H1_SUPPLEMENT_20261229.tar.zst']
    expected += [f'HOKR_GMD_ARCHIVE_20261227.tar.zst.part{number:02d}' for number in range(1, 14)]
    expected += ['SHA256SUMS',
                 'SHA256SUMS_2026', 'ASSETS_2026.csv', 'COVERAGE_2026.json',
                 'ARCHIVE_2026.json', 'ARCHIVE_AND_ACCESS_CN.md']
    group = os.environ.get('ASSET_GROUP', '')
    verify_only = os.environ.get('VERIFY_ONLY') == 'true'
    if group == 'supplement':
        expected = [expected[0]]
    elif group == 'metadata':
        expected = [name for name in expected if not name.endswith('.tar.zst') and '.part' not in name]
    elif group:
        expected = [f'HOKR_GMD_ARCHIVE_20261227.tar.zst.part{int(group):02d}']
    assets = {item['name']: item for item in release['assets']}
    if any(name not in assets for name in expected):
        raise RuntimeError('The release is missing an expected asset')
    # Remove only this task's empty draft placeholders left by interrupted uploads.
    pending = request_json(f'https://zenodo.org/api/records/{DEPOSITION_ID}/draft/files', authenticated=True)
    for entry in pending['entries']:
        if entry['key'] in expected and entry['status'] != 'completed':
            request_json(entry['links']['self'], authenticated=True, method='DELETE')
            print(f'Removed incomplete draft placeholder {entry["key"]}', flush=True)
    record = request_json(API, authenticated=True)
    if record['submitted']:
        raise RuntimeError('The Zenodo record is already published')
    receipts = []
    if verify_only:
        remote = {item['filename']: item for item in request_json(API + '/files', authenticated=True)}
        for name in expected:
            if name not in remote or int(remote[name]['filesize']) != assets[name]['size']:
                raise RuntimeError(f'Missing or wrong-sized Zenodo file {name}')
            receipts.append(dict(name=name, bytes=assets[name]['size'],
                                 sha256=assets[name]['digest'].removeprefix('sha256:'),
                                 md5=remote[name]['checksum'].removeprefix('md5:')))
    else:
        with ThreadPoolExecutor(max_workers=1 if group else 3) as pool:
            futures = [pool.submit(transfer, assets[name], record['links']['bucket']) for name in expected]
            for future in as_completed(futures):
                receipts.append(future.result())
    remote_files = {item['filename']: item for item in request_json(API + '/files', authenticated=True)}
    original_hash = hashlib.sha256()
    for receipt in sorted(receipts, key=lambda item: item['name']):
        name = receipt['name']
        request = urllib.request.Request(remote_files[name]['links']['download'], headers=HEADERS)
        digest = hashlib.sha256()
        print(f'Checking SHA-256 by downloading the Zenodo copy: {name}', flush=True)
        with urllib.request.urlopen(request, timeout=120) as response:
            for block in iter(lambda: response.read(8 * 1024 * 1024), b''):
                digest.update(block)
                if name.startswith('HOKR_GMD_ARCHIVE_20261227.tar.zst.part'):
                    original_hash.update(block)
        if digest.hexdigest() != receipt['sha256']:
            raise RuntimeError(f'Zenodo download SHA-256 mismatch: {name}')
        receipt['zenodo_download_sha256_verified'] = True
    expected_original_hash = 'f91900c94f799b33c5c183fb192cce1805348d9bff9f35bc9bb693f137534259'
    if not group and original_hash.hexdigest() != expected_original_hash:
        raise RuntimeError('The reconstructed Zenodo archive has a different SHA-256')
    receipt = {'deposition_id': DEPOSITION_ID, 'github_release': release['html_url'],
               'original_archive_sha256': original_hash.hexdigest() if not group else None,
               'assets': sorted(receipts, key=lambda item: item['name'])}
    Path('ZENODO_TRANSFER_RECEIPT.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(f'All {len(receipts)} release assets transferred and verified.', flush=True)


if __name__ == '__main__':
    main()
