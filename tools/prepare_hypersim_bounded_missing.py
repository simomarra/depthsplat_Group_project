"""Prepare only missing bounded inputs using the original scene exposure.

The result contains PNGs only. Existing prepared images and frozen targets on
HPC are never touched by this script. Upload the resulting directory to HPC.
"""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from hypersim_camera_model import rectification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--source-plan', type=Path, required=True)
    parser.add_argument('--exposures', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--camera-parameters', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    source_bytes = args.source_plan.read_bytes()
    source = json.loads(source_bytes)
    exposures = json.loads(args.exposures.read_text(encoding='utf-8'))
    if (hashlib.sha256(source_bytes).hexdigest() != plan['source_plan_sha256']
            or set(plan['scenes']) != set(source['scenes'])
            or set(exposures) != set(plan['scenes'])):
        raise ValueError('Scene or frozen plan mismatch')
    if args.out.exists():
        raise FileExistsError(f'Refusing to replace prepared images: {args.out}')

    count = 0
    for scene, record in plan['scenes'].items():
        old = exposures[scene]
        if (old['source_plan_sha256'] != plan['source_plan_sha256']
                or old['image_count'] != len(source['scenes'][scene]['required_image_frame_keys'])
                or not np.isfinite(old['exposure']) or old['exposure'] <= 0
                or old['gamma'] != 2.2):
            raise ValueError(f'Existing preparation metadata disagrees: {scene}')
        camera = rectification(args.camera_parameters, scene)
        if (not np.allclose(camera['intrinsics'], old['intrinsics'], atol=1e-6)
                or not np.isclose(camera['zoom'], old['camera_zoom'], atol=1e-6)):
            raise ValueError(f'Camera rectification differs: {scene}')
        height, width = camera['height'], camera['width']
        pixel_scale = np.diag([width, height, 1.0])
        transform = (pixel_scale @ camera['original_from_centered']
                     @ np.linalg.inv(pixel_scale))
        y, x = np.mgrid[:height, :width]
        source_points = transform @ np.stack(
            (x.ravel() + .5, y.ravel() + .5, np.ones(x.size)))
        source_x = (source_points[0] / source_points[2] - .5).reshape(height, width)
        source_y = (source_points[1] / source_points[2] - .5).reshape(height, width)
        for key in record['missing_prepared_frame_keys']:
            camera_name, frame = key.split('/')
            number = frame.removeprefix('frame.')
            raw = (args.raw_root / scene / 'images'
                   / f'scene_{camera_name}_final_hdf5'
                   / f'frame.{number}.color.hdf5')
            if not raw.is_file() or raw.stat().st_size <= 1000:
                raise FileNotFoundError(raw)
            with h5py.File(raw, 'r') as f:
                hdr = np.asarray(f['dataset'][:], dtype=np.float32)
            if (hdr.shape != (height, width, 3) or not np.isfinite(hdr).all()
                    or (hdr < 0).any()):
                raise ValueError(f'Invalid raw HDR image: {raw}')
            aligned = np.stack([
                map_coordinates(hdr[..., channel], [source_y, source_x],
                                order=1, mode='nearest')
                for channel in range(3)], axis=-1)
            encoded = (255 * np.power(
                np.clip(aligned * old['exposure'], 0, 1), 1 / old['gamma'])
                       ).round().astype('uint8')
            destination = args.out / scene / 'images' / f'{key}.png'
            destination.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(encoded, 'RGB').save(destination)
            count += 1
        print(f'Prepared {scene}: {len(record["missing_prepared_frame_keys"])} '
              f'additional images, fixed exposure {old["exposure"]:.6f}', flush=True)
    if count != 30:
        raise ValueError(f'Expected 30 files, got {count}')
    print(f'PREPARED: 30 additional images under {args.out}', flush=True)


if __name__ == '__main__':
    main()
