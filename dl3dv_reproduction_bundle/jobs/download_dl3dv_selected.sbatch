#!/bin/bash
#SBATCH --job-name=ds-dl3dv-10-download
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=04:00:00
#SBATCH --output=/home/3274075/DepthSplat_baseline/logs/dl3dv10-download-%j.log

set -euo pipefail
BASE=/home/3274075/DepthSplat_baseline
PROJECT=/home/3274075/DepthSplat_view_selection/code_primary_attention
python3 -u "$PROJECT/tools/download_dl3dv_selected.py" \
  --plan "$PROJECT/plans/dl3dv_scenes_seed2026.json" \
  --inventory "$BASE/provenance/benchmark_inventory" \
  --previous-raw "$BASE/data/dl3dv_subset20_raw" \
  --output "$BASE/data/dl3dv_seed2026_raw" \
  --token-file "$BASE/cache/huggingface/token" \
  --download
