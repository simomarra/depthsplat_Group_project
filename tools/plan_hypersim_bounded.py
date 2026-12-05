"""Plan six boundedv2_360 inputs for frozen Hypersim scenes without downloading images.

Run on the PC that holds Hypersim's small camera HDF5 metadata. The resulting
plan uses the original sampler's float32 farthest-point algorithm; validate
its chosen frame keys against the Torch sampler on HPC before inference.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from hypersim_camera_model import rectification
from prepare_hypersim_images import camera_poses


def bounded_fps(positions, eligible, count=6):
    """Original bounded sampler FPS, with optional withheld targets removed."""
    xyz = np.asarray(positions[eligible], dtype=np.float32)
    distance = np.full(len(xyz), 1e10, dtype=np.float32)
    farthest = int(np.argmax(np.sum((xyz - xyz.mean(axis=0)) ** 2, axis=1)))
    selected = []
    for _ in range(count):
        selected.append(int(eligible[farthest]))
        dist = np.sum((xyz - xyz[farthest]) ** 2, axis=1)
        distance = np.minimum(distance, dist)
        farthest = int(np.argmax(distance))
    if len(set(selected)) != count:
        raise ValueError('FPS selected duplicate frames')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--camera-root', type=Path, required=True)
    parser.add_argument('--camera-parameters', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f'Refusing to replace frozen plan: {args.out}')

    raw = args.plan.read_bytes()
    source = json.loads(raw)
    if source['dataset'] != 'hypersim' or len(source['scenes']) != 10:
        raise ValueError('Expected the frozen ten-scene Hypersim view plan')
    result = {
        'dataset': 'hypersim',
        'source_plan_sha256': hashlib.sha256(raw).hexdigest(),
        'rule': ('Original boundedv2_360 test window: first 51 frames on the '
                 'frozen input camera path, six float32 farthest-point inputs. '
                 'When original inputs intersect held-out targets, exclude '
                 'those targets from the 51-frame candidate window and rerun FPS.'),
        'scenes': {},
    }
    missing_total = 0
    for scene, record in source['scenes'].items():
        input_rows = record['input_trajectory_indices']
        input_keys = [record['frame_keys'][i] for i in input_rows]
        first_keys = input_keys[:51]
        if len(first_keys) != 51 or any(not k.startswith(record['input_camera'] + '/')
                                      for k in first_keys):
            raise ValueError(f'Invalid input camera trajectory: {scene}')
        camera = rectification(args.camera_parameters, scene)
        poses = np.stack(list(camera_poses(
            args.camera_root, scene, first_keys, camera,
            record['meters_per_asset_unit'])))
        positions = poses[:, :3, 3].astype(np.float32)
        original = bounded_fps(positions, np.arange(51, dtype=np.int64))
        target_keys = set(record['target_frame_keys'])
        overlap = [first_keys[i] for i in original if first_keys[i] in target_keys]
        if overlap:
            eligible = np.asarray([i for i, key in enumerate(first_keys)
                                   if key not in target_keys], dtype=np.int64)
            selected = bounded_fps(positions, eligible)
        else:
            selected = original
        selected_keys = [first_keys[i] for i in selected]
        if len(set(selected_keys)) != 6 or target_keys.intersection(selected_keys):
            raise ValueError(f'Target leakage or duplicate inputs: {scene}')
        missing = sorted(set(selected_keys) - set(record['required_image_frame_keys']))
        missing_total += len(missing)
        result['scenes'][scene] = {
            'input_camera': record['input_camera'],
            'window_frame_keys': first_keys,
            'window_positions_float32': positions.tolist(),
            'unadjusted_input_frame_keys': [first_keys[i] for i in original],
            'target_overlap_before_adjustment': overlap,
            'target_exclusion_applied': bool(overlap),
            'bounded_input_indices_in_window': selected,
            'bounded_input_frame_keys': selected_keys,
            'frozen_target_frame_keys': record['target_frame_keys'],
            'missing_prepared_frame_keys': missing,
        }
        print(f'{scene}: six inputs, {len(overlap)} target overlaps avoided, '
              f'{len(missing)} additional images needed')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {args.out}; total additional images: {missing_total}')


if __name__ == '__main__':
    main()
