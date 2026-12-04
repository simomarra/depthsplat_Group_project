#!/bin/bash
#SBATCH --job-name=ds-re10k-10
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --time=04:00:00
#SBATCH --output=/home/3274075/DepthSplat_view_selection/logs/re10k-ten-%j.log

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
PLAN="$CODE/plans/re10k_scenes_seed2026.json"
ARCHIVES="$BASELINE/data/re10k_seed2026_archives"
RUN_ROOT="$PROJECT/outputs/re10k_ten_seed2026_${SLURM_JOB_ID}"
cd "$CODE"
mkdir -p "$RUN_ROOT/provenance"
cp "$PLAN" jobs/compare_re10k_ten_scenes.sbatch "$RUN_ROOT/provenance/"
cp "$PROJECT/hypersim_config/resolved_config.yaml" "$RUN_ROOT/provenance/"
git rev-parse HEAD > "$RUN_ROOT/provenance/repository_commit.txt"
sha256sum tools/run_one_scene_comparison.py tools/selection_protocol.py \
  tools/re10k_archive.py "$PLAN" \
  "$BASELINE/pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth" \
  > "$RUN_ROOT/provenance/input_sha256.txt"

python - "$PLAN" "$ARCHIVES" "$RUN_ROOT/provenance/scene_ids.txt" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path('tools').resolve()))
from re10k_archive import read_scene

plan_path, archives, destination = map(Path, sys.argv[1:])
scenes = json.loads(plan_path.read_text(encoding='utf-8'))['scene_ids']
if len(scenes) != 10 or len(set(scenes)) != 10:
    raise SystemExit('Frozen RealEstate10K roster must contain ten unique scenes')
for scene in scenes:
    extrinsics, intrinsics, names = read_scene(archives / f'{scene}.tar', scene)
    print(f'Camera metadata OK: {scene}: {len(names)} frames', flush=True)
destination.write_text('\n'.join(scenes) + '\n', encoding='utf-8')
PY
python -c 'import torch; assert torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name())'

index=0
while IFS= read -r scene; do
  index=$((index + 1))
  printf '\nSTART SCENE %d/10: %s\n' "$index" "$scene"
  python tools/run_one_scene_comparison.py \
    --config "$PROJECT/hypersim_config/resolved_config.yaml" \
    --checkpoint "$BASELINE/pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth" \
    --re10k-plan "$PLAN" --re10k-archives "$ARCHIVES" --scene "$scene" \
    --out "$RUN_ROOT/$scene" --num-primary 6 --num-targets 10 --seed 2026 \
    --render-chunk 2 --warmups 1 --save-gaussians
  printf 'FINISHED SCENE %d/10: %s\n' "$index" "$scene"
done < "$RUN_ROOT/provenance/scene_ids.txt"

python - "$RUN_ROOT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
scenes = (root / 'provenance/scene_ids.txt').read_text().splitlines()
summary = []
for scene in scenes:
    folder = root / scene
    selection = json.loads((folder / 'selection.json').read_text())
    primary = json.loads((folder / 'uniform_primary_only/metrics.json').read_text())
    support = json.loads((folder / 'uniform_support/metrics.json').read_text())
    if (primary['target_indices'] != support['target_indices']
            or primary['target_indices'] != selection['target_indices']
            or len(primary['target_indices']) != 10
            or len(selection['methods']['trajectory']['primary']) != 6
            or sum(map(len, selection['methods']['trajectory']['secondary'])) != 12
            or selection['baseline_input_indices']):
        raise SystemExit(f'Invalid paired results for {scene}')
    summary.append({'scene': scene, 'uniform_primary_only': primary,
                    'uniform_support': support})
(root / 'all_scenes_metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
print(f'ALL TEN REAL ESTATE SCENES COMPLETE: {root}', flush=True)
PY
