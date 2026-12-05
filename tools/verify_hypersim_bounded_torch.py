"""Verify frozen Hypersim bounded FPS inputs with the repository's Torch FPS."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.dataset.view_sampler.view_sampler_bounded_v2 import farthest_point_sample


def choose(positions, candidates):
    points = torch.as_tensor(positions, dtype=torch.float32)
    candidate_indices = torch.as_tensor(candidates, dtype=torch.long)
    indices = farthest_point_sample(points[candidate_indices][None], 6)[0]
    return candidate_indices[indices].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prepared-root', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    raw = args.source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == plan['source_plan_sha256']
    original = json.loads(raw)
    total = 0
    for scene, record in plan['scenes'].items():
        source = original['scenes'][scene]
        keys = record['window_frame_keys']
        assert keys == [source['frame_keys'][i] for i in
                        source['input_trajectory_indices'][:51]]
        positions = record['window_positions_float32']
        raw_indices = choose(positions, range(51))
        assert [keys[i] for i in raw_indices] == record['unadjusted_input_frame_keys'], scene
        overlaps = set(record['unadjusted_input_frame_keys']) & set(source['target_frame_keys'])
        assert sorted(overlaps) == sorted(record['target_overlap_before_adjustment']), scene
        candidates = ([i for i, key in enumerate(keys)
                       if key not in source['target_frame_keys']]
                      if overlaps else range(51))
        chosen = choose(positions, candidates)
        assert chosen == record['bounded_input_indices_in_window'], scene
        assert [keys[i] for i in chosen] == record['bounded_input_frame_keys'], scene
        assert record['frozen_target_frame_keys'] == source['target_frame_keys'], scene
        missing = sorted(set(record['bounded_input_frame_keys']) -
                         set(source['required_image_frame_keys']))
        assert record['missing_prepared_frame_keys'] == missing, scene
        metadata = json.loads((args.prepared_root / scene / 'preprocessing.json').read_text())
        assert metadata['source_plan_sha256'] == plan['source_plan_sha256'], scene
        assert metadata['image_count'] == len(source['required_image_frame_keys']), scene
        total += len(missing)
        print(f'VERIFIED {scene}: {len(missing)} additional images')
    assert len(plan['scenes']) == 10
    print(f'TORCH VERIFIED: ten scenes, {total} additional images')


if __name__ == '__main__':
    main()
