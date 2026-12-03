import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = 'pharmaco-explainer-f40599677e52574b86d8e7ccc6dc842471519cbd'

def check(path, digest, size=None):
    if not path.is_file():
        raise FileNotFoundError(f'{path.name} is absent; run fetch_assets.py first.')
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != digest or (size is not None and path.stat().st_size != size):
        raise ValueError(f'Asset identity mismatch: {path.name}')

def verify_assets(only='all'):
    rows = json.loads((HERE / 'asset_sources.json').read_text())
    if only in ('all', 'data'):
        for row in rows:
            if row['relative_path'].startswith('inputs/'):
                check(HERE / row['relative_path'], row['sha256'], row['bytes'])
    if only in ('all', 'source'):
        files = json.loads((HERE / 'upstream_files_sha256.json').read_text())
        for name, digest in files.items():
            check(HERE / 'upstream' / SOURCE / name, digest)
    return {'status': 'PASS', 'scope': only}

def main():
    parser = argparse.ArgumentParser(description='Fetch fixed official M7 assets; verify bytes and SHA256 before use.')
    parser.add_argument('--only', choices=['all', 'data', 'source'], default='all')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--print-plan', action='store_true')
    args = parser.parse_args()
    rows = json.loads((HERE / 'asset_sources.json').read_text())
    rows = [r for r in rows if args.only == 'all' or (r['relative_path'].endswith('.zip') == (args.only == 'source'))]
    if args.print_plan:
        print(json.dumps({'bytes': sum(r['bytes'] for r in rows), 'assets': rows}, indent=2))
        return
    if not args.verify_only:
        for row in rows:
            path = HERE / row['relative_path']
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                partial = path.with_suffix(path.suffix + '.download')
                request = urllib.request.Request(row['url'], headers={'User-Agent': 'RECHEM-R4-reproducibility'})
                with urllib.request.urlopen(request, timeout=60) as response, partial.open('wb') as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                check(partial, row['sha256'], row['bytes'])
                partial.replace(path)
            check(path, row['sha256'], row['bytes'])
            if path.suffix == '.zip':
                root = (HERE / 'upstream').resolve()
                root.mkdir(exist_ok=True)
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        if not (root / name).resolve().is_relative_to(root):
                            raise ValueError('Archive path escapes the source directory.')
                    archive.extractall(root)
            print('verified', row['relative_path'], flush=True)
    print(json.dumps(verify_assets(args.only)))

if __name__ == '__main__':
    main()
