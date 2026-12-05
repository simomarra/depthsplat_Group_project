"""Download only extra HDR frames needed by the frozen Hypersim bounded plan.

Prints the files by default; use --download to retrieve them. The contributed
Hypersim downloader is queried first to ensure each request matches one file.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--source-plan', type=Path, required=True)
    parser.add_argument('--downloader', type=Path, required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    original_bytes = args.source_plan.read_bytes()
    original = json.loads(original_bytes)
    if (plan.get('dataset') != 'hypersim' or len(plan['scenes']) != 10 or
            hashlib.sha256(original_bytes).hexdigest() != plan['source_plan_sha256']):
        raise ValueError('Bounded plan differs from frozen source plan')
    total = 0
    for scene, record in plan['scenes'].items():
        source = original['scenes'][scene]
        keys = record['missing_prepared_frame_keys']
        if sorted(set(record['bounded_input_frame_keys']) -
                  set(source['required_image_frame_keys'])) != keys:
            raise ValueError(f'Missing image manifest differs from source: {scene}')
        if set(record['bounded_input_frame_keys']) & set(source['target_frame_keys']):
            raise ValueError(f'Target used as bounded input: {scene}')
        for key in keys:
            match = re.fullmatch(r'(cam_\d\d)/frame\.(\d{4})', key)
            if match is None or key not in source['frame_keys']:
                raise ValueError(f'Invalid released image key: {scene}/{key}')
            camera, number = match.groups()
            relative = (f'{scene}/images/scene_{camera}_final_hdf5/'
                        f'frame.{number}.color.hdf5')
            destination = args.directory / relative
            print(relative, flush=True)
            total += 1
            if not args.download:
                continue
            if destination.is_file() and destination.stat().st_size > 1000:
                continue
            base = [sys.executable, str(args.downloader), '--scene', scene,
                    '--contains', f'scene_{camera}_final_hdf5',
                    '--contains', f'frame.{number}.color.hdf5']
            listing = subprocess.run(base + ['--list'], text=True,
                                     capture_output=True, check=True)
            lines = [line.strip() for line in listing.stdout.splitlines()
                     if line.strip()]
            if lines != [relative]:
                raise ValueError(f'Download request is not unique: {lines}')
            subprocess.run(base + ['--directory', str(args.directory), '--silent'],
                           check=True)
            if not destination.is_file() or destination.stat().st_size <= 1000:
                raise RuntimeError(f'Incomplete image: {destination}')
    if total != 30:
        raise ValueError(f'Expected 30 extra images; planned {total}')
    print(f'FINISHED: {total} additional Hypersim HDR images', flush=True)


if __name__ == '__main__':
    main()
