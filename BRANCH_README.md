# Primary-only depth attention and frozen Hypersim comparison

Branch: `experiment/primary-only-depth-attention`.

Joint cross-view attention in the depth regressor is restricted to primaries.
Secondary depth predictions remain available, using per-image regression.
Matching sources remain explicitly assigned, and only primaries generate
Gaussians. This is inference-only and adds no learned parameters. Attention
group sizes are restored after each call. The upstream no-role path is retained.

## Current protocol

The current runner evaluates exactly two conditions, `uniform_primary_only`
and `uniform_support`, with six identical uniform-distance primaries, twelve
supports and ten shared held-out targets. A separate six-frame FPS baseline
is used to exclude baseline inputs from target sampling; the runner does not
evaluate that baseline itself. Targets are sampled with a fixed seed from all
eligible scene frames. These are different semantics from older FPS/loop jobs.

### Hypersim

The committed `plans/hypersim_scenes_seed2026.json` and
`plans/hypersim_view_plan_seed2026.json` freeze ten scenes and their frame keys.
`download_hypersim_selected.py` lists required files by default; `--download`
uses an external contributed Hypersim range downloader supplied by the user.
`prepare_hypersim_images.py` needs the raw HDR RGB files, camera HDF5 metadata
and camera-parameter CSV. It rectifies cameras and applies one exposure per
scene estimated from inputs only, then saves PNGs, selected cameras and
`preprocessing.json`. Install `h5py` and `scipy` for preparation.

```bash
python tools/prepare_hypersim_images.py \
  --plan plans/hypersim_view_plan_seed2026.json --scene ai_007_005 \
  --raw-root /data/hypersim_raw --camera-root /data/hypersim_cameras \
  --camera-parameters /data/metadata_camera_parameters.csv \
  --out /data/hypersim_prepared/ai_007_005
python tools/run_one_scene_comparison.py \
  --config /baseline/resolved_config.yaml \
  --hypersim-plan plans/hypersim_view_plan_seed2026.json \
  --prepared-root /data/hypersim_prepared --scene ai_007_005 \
  --out /outputs/new_hypersim_plan --plan-only
```

Repeat the second command with a new output directory, without `--plan-only`,
and with `--checkpoint /models/depthsplat-full.pth --save-gaussians` on a GPU.
The config must retain the matching DL3DV-trained DepthSplat architecture;
this runner uses its own Hypersim loading path, not a Hypersim dataset config.
`jobs/compare_hypersim_first_scene.sbatch`, `compare_hypersim_remaining.sbatch`
and `compare_hypersim_sequential.sbatch` are site-specific launchers. Adapt
absolute paths and Slurm settings before use; they submit no jobs automatically.

### DL3DV

Supply `--dataset-root /data/dl3dv_converted --scene SCENE_ID` and
`--baseline-inputs /plans/baseline_inputs.json` instead of the Hypersim arguments.
The baseline JSON schema is `{"scene": "SCENE_ID", "frame_ids": [1, 2, 3, 4, 5, 6]}`;
replace the example IDs with the actual separate baseline's source frame IDs.
Defaults are six primaries, ten targets and seed 2026. Other counts are rejected.

The old `jobs/compare_one_scene.sbatch` and `compare_primary_attention.sbatch`
target the retired protocol. They now stop with an explanatory error instead of
passing removed arguments or an eight-target plan into the new runner.
First-loop inspection tools remain historical utilities; their saved selections
are not accepted by the current two-condition runner. The current runner writes
`selected_cameras.npz`, not the `full_scene_cameras.npz` expected by the legacy
`plot_saved_selection.py`.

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

Review changes: Updated stale selection tests for the six-primary/ten-target protocol, corrected attention provenance, and marked incompatible legacy launchers with an explicit retirement error. Restored the shared selection plotting module.

Validation: **41 CPU tests passed**; all tracked Python files passed syntax parsing. Available documented inspection/comparison entry points passed `--help`; Slurm scripts passed Bash syntax checks.
