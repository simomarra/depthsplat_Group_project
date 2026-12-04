#!/bin/bash
#SBATCH --job-name=ds-hypersim-bounded
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --time=04:00:00
#SBATCH --output=/home/3274075/DepthSplat_view_selection/logs/hypersim-bounded-%j.log

set -euo pipefail
module load miniconda3 cuda/12.4
source /software/miniconda3/etc/profile.d/conda.sh
conda activate /home/3274075/DepthSplat_baseline/envs/depthsplat
export TORCH_HOME=/home/3274075/DepthSplat_baseline/cache/torch
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

PROJECT=/home/3274075/DepthSplat_view_selection
BASELINE=/home/3274075/DepthSplat_baseline
CODE="${CODE:?Set CODE to the checkout to evaluate}"
PLAN="$CODE/plans/hypersim_view_plan_seed2026.json"
BOUNDED="$CODE/plans/hypersim_bounded_seed2026.json"
PREPARED="$PROJECT/hypersim_prepared"
EXTRA="$PROJECT/hypersim_bounded_prepared_missing"
CAMERAS="$PROJECT/hypersim_bounded_cameras"
UNIFORM_ROOT="${1:?Pass directory containing <scene>/comparison for all ten scenes}"
RUN_ROOT="$PROJECT/outputs/hypersim_bounded_ten_${SLURM_JOB_ID}"
cd "$CODE"
mkdir -p "$RUN_ROOT/provenance"
cp "$PLAN" "$BOUNDED" jobs/compare_hypersim_bounded_ten.sbatch \
  "$PROJECT/hypersim_config/resolved_config.yaml" "$RUN_ROOT/provenance/"
git rev-parse HEAD > "$RUN_ROOT/provenance/repository_commit.txt"
sha256sum tools/run_one_scene_comparison.py "$PLAN" "$BOUNDED" \
  src/dataset/view_sampler/view_sampler_bounded_v2.py \
  "$BASELINE/pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth" \
  > "$RUN_ROOT/provenance/input_sha256.txt"

python - "$PLAN" "$BOUNDED" "$PREPARED" "$EXTRA" "$CAMERAS" \
  "$UNIFORM_ROOT" "$RUN_ROOT/provenance/scene_ids.txt" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np

plan, bounded, prepared, extra, cameras, uniform_root, destination = map(Path, sys.argv[1:])
old = json.loads(plan.read_text())
new = json.loads(bounded.read_text())
scenes = old['scene_selection']['scene_ids']
if len(scenes) != 10 or len(set(scenes)) != 10 or set(scenes) != set(new['scenes']):
    raise SystemExit('Frozen Hypersim ten-scene plans disagree')
for scene in scenes:
    record = new['scenes'][scene]
    keys = record['bounded_input_frame_keys']
    targets = record['frozen_target_frame_keys']
    if len(keys) != 6 or len(set(keys)) != 6 or set(keys) & set(targets):
        raise SystemExit(f'Invalid bounded inputs or targets: {scene}')
    with np.load(cameras / f'{scene}.npz', allow_pickle=False) as data:
        if data['frame_keys'].tolist() != keys:
            raise SystemExit(f'Camera frames differ from the bounded plan: {scene}')
    for key in record['missing_prepared_frame_keys']:
        if not (extra / scene / 'images' / f'{key}.png').is_file():
            raise SystemExit(f'Missing bounded image: {scene}/{key}')
    for key in old['scenes'][scene]['required_image_frame_keys']:
        if not (prepared / scene / 'images' / f'{key}.png').is_file():
            raise SystemExit(f'Missing original prepared image: {scene}/{key}')
    source = uniform_root / scene / 'comparison'
    selection = json.loads((source / 'selection.json').read_text())
    if selection['target_frame_keys'] != targets:
        raise SystemExit(f'Original targets differ: {scene}')
    for condition in ('uniform_primary_only', 'uniform_support'):
        if json.loads((source / condition / 'status.json').read_text())['status'] != 'complete':
            raise SystemExit(f'Incomplete earlier condition: {scene}/{condition}')
destination.write_text('\n'.join(scenes) + '\n')
print('PREFLIGHT VERIFIED: 10 paired scenes, all bounded images and cameras', flush=True)
PY

index=0
while IFS= read -r scene; do
  index=$((index + 1))
  OLD="$UNIFORM_ROOT/$scene/comparison"
  echo "START BASELINE $index/10: $scene"
  python tools/run_one_scene_comparison.py \
    --config "$PROJECT/hypersim_config/resolved_config.yaml" \
    --checkpoint "$BASELINE/pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth" \
    --hypersim-plan "$PLAN" --prepared-root "$PREPARED" \
    --hypersim-bounded-plan "$BOUNDED" \
    --hypersim-bounded-cameras "$CAMERAS" --hypersim-extra-root "$EXTRA" \
    --bounded-baseline-targets "$OLD/selection.json" \
    --scene "$scene" --out "$RUN_ROOT/$scene" \
    --num-primary 6 --num-targets 10 --render-chunk 2 --warmups 1 --save-gaussians
  echo "FINISHED BASELINE $index/10: $scene"
done < "$RUN_ROOT/provenance/scene_ids.txt"

python - "$RUN_ROOT" "$UNIFORM_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root, old_root = map(Path, sys.argv[1:])
scenes = (root / 'provenance/scene_ids.txt').read_text().splitlines()
results = []
for index, scene in enumerate(scenes):
    source = old_root / scene / 'comparison'
    selection = json.loads((source / 'selection.json').read_text())
    selected = json.loads((root / scene / 'selection.json').read_text())
    baseline = json.loads((root / scene / 'boundedv2_primary_only/metrics.json').read_text())
    primary = json.loads((source / 'uniform_primary_only/metrics.json').read_text())
    support = json.loads((source / 'uniform_support/metrics.json').read_text())
    keys = selection['target_frame_keys']
    if (selected['target_frame_keys'] != keys or
            any(metrics['target_frame_keys'] != keys
                for metrics in (baseline, primary, support)) or
            not (primary['target_indices'] == support['target_indices'] ==
                 selection['target_indices'])):
        raise SystemExit(f'Mismatched paired Hypersim targets: {scene}')
    results.append({'scene': scene,
                    'bounded_context_adjustment': selected['bounded_context_adjustment'],
                    'boundedv2_primary_only': baseline,
                    'uniform_primary_only': primary,
                    'uniform_support': support})
(root / 'all_scenes_metrics.json').write_text(json.dumps(results, indent=2) + '\n')
print(f'ALL TEN HYPERSIM THREE-CONDITION COMPARISONS COMPLETE: {root}', flush=True)
PY
