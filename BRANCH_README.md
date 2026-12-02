# Support views with all-view depth attention

Branch: `experiment/all-view-depth-attention`.

This is the all-view attention control. Explicit `primary_rows` and
`source_rows` assign two matching sources to each primary. Depth prediction,
including joint depth-regressor attention, still runs over all loaded views;
only primary tensors feed the Gaussian branch. With no role metadata, the
original encoder path is retained and the comparison runner checks equivalence.
Role-based support inference requires `eval()`.

## Conditions and reproduction

The runner evaluates FPS primary-only, FPS with support, uniform-distance
primary-only, and uniform-distance with support. Defaults are six primaries,
twelve supports and eight shared held-out targets. Without `--selection-plan`
it samples the full supplied path; use an enriched saved plan for a closed loop.
```bash
python tools/run_one_scene_comparison.py \
  --config /baseline/resolved_config.yaml \
  --dataset-root /data/dl3dv_converted --scene SCENE_ID \
  --num-primary 6 --num-targets 8 \
  --out /outputs/new_plan --plan-only
```

After inspecting the plan, repeat the same arguments with a different
`--out`, remove `--plan-only`, and add
`--checkpoint /models/depthsplat-full.pth --save-gaussians` inside a GPU allocation.

## Inspect a first-loop selection

```bash
python tools/compare_first_loop.py --scene-dir /data/raw_scene \
  --num-views 6 --heldout-targets 8 --no-images \
  --save-dir /outputs/new_loop_inspection
python tools/plot_saved_selection.py --run-dir /outputs/comparison
```

The raw scene needs `transforms.json`; omit `--no-images` to inspect images
from `images_8/`. The detector uses a spatial-return heuristic and can reject
open, stationary or degenerate trajectories. Inspect the figures before using
a detected loop. The duplicate closing row is excluded; supports can wrap
within a closed loop. Saved plans use source filename IDs to map to converted
rows, so they reject missing frames and input/target overlap.

`compare_first_loop.py` writes an inspection report. The reconstruction branches'
`--selection-plan` option expects the enriched schema demonstrated by
`assets/first_loop_scene_selection.json`, including `scene_id`,
`source_frame_ids_chronological` and `target_files`; the raw inspection report
alone is insufficient. Use the supplied saved plan only with its matching scene.
`plot_saved_selection.py` expects `selection.json` and `full_scene_cameras.npz`
from a compatible comparison run.

## Environment and inputs

Run commands from the repository root. The upstream [README](README.md#installation)
describes Python 3.10, PyTorch 2.4.0, torchvision 0.19.0 and CUDA 12.4, followed
by `pip install -r requirements.txt`. Gaussian rendering requires the CUDA
rasterizer extension. CPU selection/plotting checks need NumPy and Matplotlib;
tensor-routing checks also need PyTorch. Hypersim preparation additionally
needs `h5py` and `scipy`, which are not explicitly pinned in requirements.txt.

Model inference needs an existing full Gaussian reconstruction checkpoint with
`encoder.*` keys, the matching baseline `resolved_config.yaml`, and prepared
data. Check [DATASETS.md](DATASETS.md) and [MODEL_ZOO.md](MODEL_ZOO.md).
The commands below use example paths: replace them with your own files.
`--plan-only` avoids model construction and GPU inference but still needs
the dataset, resolved configuration and their Python dependencies.
Use a new output directory for each invocation.

## Interpreting a run

The comparison runner saves the frozen selection, resolved configuration,
environment/checkpoint provenance, per-condition `status.json`, `metrics.json`,
per-target scores, renders and depth arrays. `summary.json` records completed
conditions. `--save-gaussians` also exports Gaussian tensors and PLY files.
Check that every intended condition completed before comparing results.
Timing is a synchronized pass after warmups; scores and exports are outside
the measured reconstruction timing. A small scene comparison does not establish
an overall quality or speed improvement.

## CPU checks

```bash
python tools/test_first_loop.py
python tools/test_saved_loop_plan.py
python tools/test_selection_protocol.py
python tools/test_primary_support.py
python tools/test_selection_plots.py
```

## Review status (2026-12-02)

Branch-specific source, entry points and configuration were reviewed. Python
syntax and the CPU checks documented above were checked locally. Full CUDA
inference, checkpoint equivalence, data-dependent plan generation and Slurm
execution require the external data/model/HPC environment and were not run as
part of this documentation review. No new reconstruction scores are claimed.

Review changes: Restored the missing shared selection plotting module and added headless rendering checks.

Validation: **40 CPU tests passed**; all tracked Python files passed syntax parsing. Available documented inspection/comparison entry points passed `--help`; Slurm scripts passed Bash syntax checks.
