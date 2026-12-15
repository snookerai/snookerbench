#!/usr/bin/env python3
"""Download a private trajectory release, verify all checksums, then publish locally."""
import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from modelscope_hub import HubApi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repo', required=True, help='ModelScope dataset id, e.g. <owner>/<dataset>')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name('.' + output.name + '.downloading')
    token = os.environ.get('MODELSCOPE_API_TOKEN') or getpass.getpass('ModelScope CN token: ')
    api = HubApi(endpoint='https://modelscope.cn', token=token)
    print(json.dumps({'authenticated_user': api.whoami().username, 'output': str(output)}), flush=True)
    api.download_repo(args.repo, 'dataset', local_dir=stage, max_workers=8)
    expected, total_bytes = {}, 0
    for line in (stage / 'SHA256SUMS').read_text().splitlines():
        digest, relative = line.split('  ', 1)
        path = (stage / relative).resolve()
        if not path.is_relative_to(stage.resolve()) or not path.is_file():
            raise ValueError(f'Missing or unsafe path: {relative}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Checksum mismatch: {relative}')
        expected[relative] = digest
        total_bytes += path.stat().st_size
    total_bytes += (stage / 'SHA256SUMS').stat().st_size
    # The checked loader is part of our own authenticated, checksum-verified release.
    version2 = (stage / 'qualifying/train/data.jsonl').is_file()
    sys.path.insert(0, str(stage / ('tools' if version2 else 'qualifying')))
    from load_dataset import check
    validation = {s: check(stage / 'qualifying' / (f'{s}/data.jsonl' if version2 else f'{s}.jsonl'))
                  for s in ('train', 'test')}
    manifest = json.loads((stage / 'qualifying/manifest.json').read_text())
    for split, result in validation.items():
        count = manifest['counts'][split] if version2 else manifest[split]['shots']
        if result['samples'] != count:
            raise ValueError('Manifest sample count mismatch')
    stage.rename(output)
    report = dict(repo_id=args.repo, directory=str(output), verified_files=len(expected),
                  release_files=len(expected) + 1, release_bytes=total_bytes,
                  validation=validation, completed=True)
    output.with_name(output.name + '.download-validation.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
