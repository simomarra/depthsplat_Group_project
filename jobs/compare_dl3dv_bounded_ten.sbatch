#!/bin/bash
#SBATCH --job-name=ds-dl3dv-bounded
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --time=04:00:00
#SBATCH --output=/home/3274075/DepthSplat_view_selection/logs/dl3dv-bounded-%j.log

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
PLAN="$CODE/plans/dl3dv_scenes_seed2026.json"
OLD="${1:?Pass the completed uniform ten-scene output directory}"
RUN_ROOT="$PROJECT/outputs/dl3dv_bounded_ten_${SLURM_JOB_ID}"
cd "$CODE"
mkdir -p "$RUN_ROOT/provenance"
cp "$PLAN" jobs/compare_dl3dv_bounded_ten.sbatch "$PROJECT/hypersim_config/resolved_config.yaml" "$RUN_ROOT/provenance/"
git rev-parse HEAD > "$RUN_ROOT/provenance/repository_commit.txt"
sha256sum tools/run_one_scene_comparison.py tools/selection_protocol.py \
  src/dataset/view_sampler/view_sampler_bounded_v2.py "$PLAN" \
  "$BASELINE/pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth" \
  > "$RUN_ROOT/provenance/input_sha256.txt"

python - "$PLAN" "$OLD" "$RUN_ROOT/provenance/scene_ids.txt" <<'PY'
import json
import sys
from pathlib import Path

plan, old, destination = sys.argv[1:]
scenes = json.loads(Path(plan).read_text())['scene_ids']
if len(scenes) != 10 or len(set(scenes)) != 10:
    raise SystemExit('Unexpected ten-scene DL3DV plan')
for scene in scenes:
    source = Path(old) / scene
    selected = json.loads((source / 'selection.json').read_text())
    if selected['scene'] != scene or len(selected['target_indices']) != 10:
        raise SystemExit(f'Invalid frozen targets for {scene}')
    for name in ('uniform_primary_only', 'uniform_support'):
        if json.loads((source / name / 'status.json').read_text())['status'] != 'complete':
            raise SystemExit(f'Incomplete uniform result for {scene}: {name}')
Path(destination).write_text('\n'.join(scenes) + '\n')
print('All ten paired uniform comparison scenes ready', flush=True)
PY

index=0
while IFS= read -r scene; do
  index=$((index + 1))
  echo "START BASELINE $index/10: $scene"
  python tools/run_one_scene_comparison.py \
    --config "$PROJECT/hypersim_config/resolved_config.yaml" \
    --checkpoint "$BASELINE/pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth" \
    --dataset-root "$BASELINE/data/dl3dv_seed2026" \
    --bounded-baseline-targets "$OLD/$scene/selection.json" \
    --bounded-exclude-target-overlap \
    --scene "$scene" --out "$RUN_ROOT/$scene" \
    --num-primary 6 --num-targets 10 --render-chunk 2 --warmups 1 --save-gaussians
  echo "FINISHED BASELINE $index/10: $scene"
done < "$RUN_ROOT/provenance/scene_ids.txt"

python - "$RUN_ROOT" "$OLD" <<'PY'
import json
import sys
from pathlib import Path

root, old = sys.argv[1:]
root = Path(root)
results = []
for scene in (root / 'provenance/scene_ids.txt').read_text().splitlines():
    source = Path(old) / scene
    selected = json.loads((source / 'selection.json').read_text())
    baseline = json.loads((root / scene / 'boundedv2_primary_only/metrics.json').read_text())
    selection_baseline = json.loads((root / scene / 'selection.json').read_text())
    primary = json.loads((source / 'uniform_primary_only/metrics.json').read_text())
    support = json.loads((source / 'uniform_support/metrics.json').read_text())
    if not (selected['target_indices'] == baseline['target_indices']
            == primary['target_indices'] == support['target_indices']):
        raise SystemExit(f'Mismatched frozen target images for {scene}')
    results.append({'scene': scene,
                    'bounded_context_adjustment': selection_baseline['bounded_context_adjustment'],
                    'boundedv2_primary_only': baseline,
                    'uniform_primary_only': primary, 'uniform_support': support})
(root / 'all_scenes_metrics.json').write_text(json.dumps(results, indent=2) + '\n')
print(f'ALL TEN DL3DV THREE-CONDITION COMPARISONS COMPLETE: {root}', flush=True)
PY
