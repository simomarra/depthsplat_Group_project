#!/bin/bash
#SBATCH --job-name=ds-re10k-download
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=/home/3274075/DepthSplat_view_selection/logs/re10k-download-%j.log

set -euo pipefail
cd /home/3274075/DepthSplat_view_selection/code_primary_attention
python3 -u tools/download_re10k_selected.py \
  --plan plans/re10k_scenes_seed2026.json \
  --output /home/3274075/DepthSplat_baseline/data/re10k_seed2026_archives
