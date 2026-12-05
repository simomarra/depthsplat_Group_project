#!/bin/bash
#SBATCH --job-name=dl3dv-focused-two
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:4g.40gb:1
#SBATCH --time=08:00:00
#SBATCH --output=/home/3274075/DepthSplat_view_selection/logs/dl3dv-focused-%j.log

set -euo pipefail
module load miniconda3 cuda/12.4
source /software/miniconda3/etc/profile.d/conda.sh
conda activate /home/3274075/DepthSplat_baseline/envs/depthsplat
export TORCH_HOME=/home/3274075/DepthSplat_baseline/cache/torch
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1

PROJECT=/home/3274075/DepthSplat_view_selection
BASELINE=/home/3274075/DepthSplat_baseline
CODE="$SLURM_SUBMIT_DIR"
OLD="$CODE/reproducibility/dl3dv_focused_frozen_uniform"
RUN="$PROJECT/outputs/dl3dv_focused_two_${SLURM_JOB_ID}"
cd "$CODE"
mkdir -p "$RUN/provenance"
cp jobs/run_dl3dv_focused_ten.sbatch "$RUN/provenance/"
sha256sum tools/run_one_scene_comparison.py diagnostics/{conditions,io,run}.py \
    "$BASELINE/pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth" \
    > "$RUN/provenance/input_sha256.txt"

python - "$OLD" "$RUN/provenance/scene_ids.txt" <<'PY'
import json, sys
from pathlib import Path
old, output = map(Path, sys.argv[1:])
rows = json.loads((old / 'all_scenes_metrics.json').read_text())
scenes = [row['scene'] for row in rows]
if len(scenes) != len(set(scenes)) or len(scenes) != 10:
    raise SystemExit('Expected exactly ten prior DL3DV scenes')
for scene in scenes:
    plan = json.loads((old / scene / 'selection.json').read_text())
    if plan['scene'] != scene or len(plan['target_indices']) != 10:
        raise SystemExit(f'Invalid old selection {scene}')
output.write_text('\n'.join(scenes) + '\n')
print('VERIFIED 10 frozen DL3DV scene selections',flush=True)
PY

index=0
while IFS= read -r scene; do
  index=$((index+1))
  echo "START FOCUSED $index/10: $scene"
  python tools/run_one_scene_comparison.py \
    --config "$CODE/reproducibility/dl3dv_focused_resolved_config.yaml" \
    --checkpoint "$BASELINE/pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth" \
    --dataset-root "$BASELINE/data/dl3dv_seed2026" \
    --frozen-selection "$OLD/$scene/selection.json" --export-diagnostics \
    --scene "$scene" --out "$RUN/$scene/inputs" \
    --num-primary 6 --num-targets 10 --render-chunk 2 --warmups 1
  python -m diagnostics.run --run "$RUN/$scene/inputs" --method trajectory \
    --checkpoint "$BASELINE/pretrained/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth" \
    --conditions secondary_depth_confidence secondary_features_only \
    --out "$RUN/$scene/diagnostics"
  echo "FINISHED FOCUSED $index/10: $scene"
done < "$RUN/provenance/scene_ids.txt"

python - "$RUN" "$OLD" <<'PY'
import json, sys
from pathlib import Path
run, old = map(Path, sys.argv[1:])
rows=[]
for scene in (run/'provenance/scene_ids.txt').read_text().splitlines():
    source=json.loads((old/scene/'selection.json').read_text())
    exported=json.loads((run/scene/'inputs/selection.json').read_text())
    status=json.loads((run/scene/'diagnostics/status.json').read_text())
    summary=json.loads((run/scene/'diagnostics/summary.json').read_text())
    if (status['status'] != 'complete' or source['target_indices'] != exported['target_indices']
            or source['methods'] != exported['methods']):
        raise SystemExit(f'Mismatched scene or incomplete diagnostics {scene}')
    by_name={item['condition']:item for item in summary}
    if set(by_name) != {'baseline','secondary_depth_confidence','secondary_features_only'}:
        raise SystemExit(f'Unexpected diagnostic conditions {scene}: {list(by_name)}')
    rows.append({'scene':scene, 'baseline_internal':by_name['baseline'],
                 'secondary_depth_confidence':by_name['secondary_depth_confidence'],
                 'secondary_features_only':by_name['secondary_features_only']})
(run/'all_scenes_metrics.json').write_text(json.dumps(rows,indent=2)+'\n')
print(f'ALL TEN DL3DV TWO-HYBRID DIAGNOSTICS COMPLETE: {run}',flush=True)
PY
