#!/bin/bash
#SBATCH --job-name=ds-dl3dv-10-convert
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/home/3274075/DepthSplat_baseline/logs/dl3dv10-convert-%j.log

set -euo pipefail
module load miniconda3
source /software/miniconda3/etc/profile.d/conda.sh
conda activate /home/3274075/DepthSplat_baseline/envs/depthsplat
export OMP_NUM_THREADS=2

BASE=/home/3274075/DepthSplat_baseline
PROJECT=/home/3274075/DepthSplat_view_selection/code_primary_attention
RAW="$BASE/data/dl3dv_seed2026_raw"
CONVERTED="$BASE/data/dl3dv_seed2026"
PLAN="$PROJECT/plans/dl3dv_scenes_seed2026.json"

python - "$PLAN" "$RAW" "$CONVERTED" <<'PY'
import json
import sys
from pathlib import Path

plan, raw, output = map(Path, sys.argv[1:])
scenes = json.loads(plan.read_text(encoding="utf-8"))["scene_ids"]
found = {item.name for item in raw.iterdir() if item.is_dir()}
if len(scenes) != 10 or len(set(scenes)) != 10 or found != set(scenes):
    raise SystemExit(f"Raw scene roster mismatch: missing={set(scenes)-found}, extra={found-set(scenes)}")
if output.exists() or (output / "test").exists():
    raise SystemExit(f"Refusing to overwrite converted dataset: {output}")
print("Ten raw scenes present; converted output path is unused", flush=True)
PY

python -u "$BASE/code/src/scripts/convert_dl3dv_test.py" \
  --input_dir "$RAW" \
  --output_dir "$CONVERTED" \
  --img_subdir images_8

python - "$PLAN" "$CONVERTED" <<'PY'
import json
import sys
from io import BytesIO
from pathlib import Path
import torch
from PIL import Image

plan_path, root = map(Path, sys.argv[1:])
expected = set(json.loads(plan_path.read_text(encoding="utf-8"))["scene_ids"])
stage = root / "test"
index = {}
report = []
for chunk_file in sorted(stage.glob("*.torch")):
    chunk = torch.load(chunk_file, map_location="cpu", weights_only=False)
    for example in chunk:
        scene = example["key"]
        if scene in index:
            raise ValueError(f"Repeated scene: {scene}")
        frames = len(example["images"])
        if frames < 28 or frames != len(example["cameras"]) or frames != len(example["timestamps"]):
            raise ValueError(f"Incomplete scene: {scene}, {frames} frames")
        with Image.open(BytesIO(example["images"][0].numpy().tobytes())) as image:
            if image.size != (480, 270):
                raise ValueError(f"Unexpected image shape in scene {scene}: {image.size}")
        index[scene] = chunk_file.name
        report.append({"scene": scene, "frames": frames, "chunk": chunk_file.name})
    del chunk
if set(index) != expected:
    raise ValueError(f"Converted scene mismatch: missing={expected-set(index)}, extra={set(index)-expected}")
(stage / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
(root / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(f"CONVERSION VERIFIED: {len(index)} selected scenes, "
      f"{sum(item['frames'] for item in report)} total frames", flush=True)
PY
