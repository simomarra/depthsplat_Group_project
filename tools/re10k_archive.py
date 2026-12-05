"""Read RealEstate10K scene images and OpenCV cameras from one scene tar."""

import json
import tarfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def read_scene(path, scene):
    path = Path(path)
    with tarfile.open(path, 'r') as archive:
        member = archive.getmember(f'{scene}/scene_meta.json')
        if not member.isfile():
            raise ValueError('Scene metadata is not a regular file')
        metadata = json.load(archive.extractfile(member))
        if (metadata.get('scene_name') != scene
                or metadata.get('camera_convention') != 'opencv'
                or metadata.get('camera_model') != 'PINHOLE'):
            raise ValueError(f'Unsupported scene camera metadata: {scene}')
        frames = metadata['frames']
        if len(frames) < 28:
            raise ValueError('At least 28 frames are needed for 18 views and 10 targets')
        names = []
        poses = []
        intrinsics = []
        dimensions = set()
        for frame in frames:
            filename = frame['file_path']
            if (not isinstance(filename, str)
                    or not filename.startswith('images/')
                    or Path(filename).is_absolute()
                    or '..' in Path(filename).parts
                    or Path(filename).suffix.lower() != '.png'):
                raise ValueError('Unexpected image path in scene metadata')
            name = f'{scene}/{filename}'
            if not archive.getmember(name).isfile():
                raise ValueError(f'Missing regular image file: {name}')
            names.append(name)
            dimensions.add((frame['w'], frame['h']))
            poses.append(frame['transform_matrix'])
            width, height = frame['w'], frame['h']
            intrinsics.append([[frame['fl_x'] / width, 0., frame['cx'] / width],
                               [0., frame['fl_y'] / height, frame['cy'] / height],
                               [0., 0., 1.]])
    if len(set(names)) != len(names) or dimensions != {(640, 360)}:
        raise ValueError('Duplicate frame or unexpected image dimensions')
    extrinsics = np.asarray(poses, dtype=np.float32)
    cameras = np.asarray(intrinsics, dtype=np.float32)
    if (extrinsics.shape != (len(frames), 4, 4)
            or cameras.shape != (len(frames), 3, 3)
            or not np.isfinite(extrinsics).all()
            or not np.isfinite(cameras).all()
            or not np.allclose(extrinsics[:, 3], [0., 0., 0., 1.])
            or not np.allclose(np.linalg.det(extrinsics[:, :3, :3]), 1., atol=1e-4)
            or np.any(cameras[:, :2, :2].diagonal(axis1=1, axis2=2) <= 0)):
        raise ValueError('Invalid camera matrices')
    return extrinsics, cameras, names


def read_images(path, names):
    arrays = []
    with tarfile.open(path, 'r') as archive:
        for name in names:
            with Image.open(BytesIO(archive.extractfile(name).read())) as image:
                if image.size != (640, 360):
                    raise ValueError(f'Unexpected image size: {name}')
                arrays.append(np.asarray(image.convert('RGB')).copy())
    return arrays
