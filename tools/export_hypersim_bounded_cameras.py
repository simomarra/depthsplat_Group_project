"""Export poses for six frozen Hypersim bounded inputs per scene (no images)."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hypersim_camera_model import rectification
from prepare_hypersim_images import camera_poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--source-plan', type=Path, required=True)
    parser.add_argument('--camera-root', type=Path, required=True)
    parser.add_argument('--camera-parameters', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    bounded = json.loads(args.plan.read_text(encoding='utf-8'))
    raw = args.source_plan.read_bytes()
    source = json.loads(raw)
    if (hashlib.sha256(raw).hexdigest() != bounded['source_plan_sha256']
            or set(source['scenes']) != set(bounded['scenes'])):
        raise ValueError('Frozen scene plan mismatch')
    if args.out.exists():
        raise FileExistsError(f'Refusing to replace camera export: {args.out}')
    args.out.mkdir(parents=True)
    for scene, record in bounded['scenes'].items():
        keys = record['bounded_input_frame_keys']
        if len(keys) != len(set(keys)) or len(keys) != 6:
            raise ValueError(f'Expected six unique camera keys: {scene}')
        original = source['scenes'][scene]
        if set(keys) & set(original['target_frame_keys']):
            raise ValueError(f'Target/input overlap: {scene}')
        camera = rectification(args.camera_parameters, scene)
        poses = np.stack(list(camera_poses(args.camera_root, scene, keys, camera,
                                           original['meters_per_asset_unit'])))
        intrinsics = np.repeat(camera['intrinsics'][None].astype(np.float32), 6, axis=0)
        np.savez(args.out / f'{scene}.npz', frame_keys=np.asarray(keys),
                 extrinsics=poses, intrinsics=intrinsics)
        print(f'Exported {scene}: six bounded cameras', flush=True)
    print(f'EXPORTED: 10 bounded camera files under {args.out}', flush=True)


if __name__ == '__main__':
    main()
