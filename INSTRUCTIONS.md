# Instructions: prepare data, run comparisons and understand the code

For `experiment/primary-only-depth-attention`,
See [BRANCH_README.md](README.md) for the experiment and
[results/POSTER_METRICS_CHECK.md](results/POSTER_METRICS_CHECK.md) for the poster audit.

## 1. Choose your task

| Task | Entry point | Requirements |
| --- | --- | --- |
| Check the committed tables/poster means | `python tools/check_results.py` | Python standard library only. |
| Plan inputs without inference | Comparison runner with `--plan-only` | Resolved config, prepared data and model/dataset Python imports. |
| Compare Uniform against Uniform + support | Default comparison runner | Above plus full checkpoint and CUDA GPU. |
| Add Bounded FPS | Runner with `--bounded-baseline-targets` | Earlier paired run's `selection.json`, plus dataset-specific bounded assets. |
| Run ten scenes on HPC | `jobs/` scripts (section 8) | Slurm and adapted paths/environment. |
| Understand a file/function | Code maps in sections 7–8 | Repository source. |

## 2. Install a matching environment

The original project targets Python 3.10, PyTorch 2.4.0, torchvision 0.19.0 and
CUDA 12.4. Use a compatible GPU/Linux setup, following the upstream installation:

```bash
git clone --branch experiment/primary-only-depth-attention \
  https://github.com/simomarra/depthsplat_Group_project.git
cd depthsplat_Group_project
conda create -n depthsplat python=3.10
conda activate depthsplat
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install h5py scipy
```

`h5py` and `scipy` support Hypersim preparation and are not explicitly pinned in
`requirements.txt`. Rendering also needs the compiled Gaussian rasterizer in the
requirements; a working PyTorch import does not establish that rendering works.
See [README.md](UPSTREAM_README.md#installation) and [MODEL_ZOO.md](MODEL_ZOO.md).

Supply the full **Gaussian reconstruction** checkpoint, not a depth-only model.
The jobs name `depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth`. Loading
requires `encoder.*` keys and uses strict state loading.

The recorded [resolved_config.yaml](reproducibility/resolved_config.yaml) has
original HPC paths. The runner replaces roots/output/test/W&B settings; review
other machine paths. Preserve the checkpoint architecture and preprocessing:
DepthSplat, the `dl3dv` dataset config name, `local_mv_match=2`, Gaussian mode,
one surface, one Gaussian per pixel and both scene-baseline scaling options off.
Custom loaders evaluate Hypersim/RealEstate10K using this DL3DV-trained model
config; do not rename the config's dataset to those evaluation datasets.

Run all commands from the repository root. `/data`, `/models`, `/outputs` are
placeholders. Every runner `--out` directory must be new.

## 3. Prepare the data

### DL3DV

Use the ten IDs in [plans/dl3dv_scenes_seed2026.json](plans/dl3dv_scenes_seed2026.json).
Raw scenes contain `<scene>/transforms.json` and `images_8/` (480 × 270). The
runner needs converted data:

```text
/data/dl3dv_converted/test/index.json       # scene ID -> .torch chunk filename
/data/dl3dv_converted/test/000000.torch     # examples: key, cameras, timestamps, images
```

The downloader uses the pinned plan and inventory at the actual repository path
`reproducibility/dl3dv_inventory/` (note the doubled directory).
It reuses complete raw scenes through symlinks and verifies sizes/checksums:

```bash
python tools/download_dl3dv_selected.py \
  --plan plans/dl3dv_scenes_seed2026.json \
  --inventory reproducibility/dl3dv_inventory \
  --previous-raw /data/existing_dl3dv_raw --output /data/dl3dv_seed2026_raw \
  --token-file /private/huggingface_token.txt --dry-run
```

Replace `--dry-run` with `--download` to transfer. The script requires the token-file
argument, rejects over 2 GiB of missing downloads and refuses invalid existing
files. Keep token contents outside source code/logs.

If using the Slurm download job, first place the inventory where that job expects it. Run from the repository root:

```bash
BASE=/home/3274075/DepthSplat_baseline
mkdir -p "$BASE/provenance/benchmark_inventory"
cp -a reproducibility/dl3dv_inventory/. \
  "$BASE/provenance/benchmark_inventory/"
```

[jobs/convert_dl3dv_selected.sbatch](jobs/convert_dl3dv_selected.sbatch) wraps
`src/scripts/convert_dl3dv_test.py`, verifies all ten scenes and builds
`test/index.json` plus `conversion_report.json`. Adapt all paths, including its
external `$BASE/code` converter location. The converter calls Linux `du` and
does not create that index itself: retain the job's validation/index-building
step. Convert the complete trajectories. The runner sorts inputs by unique integer
source frame IDs, then maps selections back to converted rows; filename IDs and
array rows need not coincide.

### RealEstate10K

Use [plans/re10k_scenes_seed2026.json](plans/re10k_scenes_seed2026.json):

```bash
python tools/download_re10k_selected.py \
  --plan plans/re10k_scenes_seed2026.json --output /data/re10k_archives
```

**This downloads immediately**, with no dry-run mode. It checks the source roster
hash, archive sizes and structure. The runner reads `<scene>.tar` directly, with
members `<scene>/scene_meta.json` and `<scene>/images/*.png`. `re10k_archive.py`
requires OpenCV PINHOLE metadata, 640 × 360 images, valid camera matrices and at
least 28 frames. It preserves metadata frame order and normalizes intrinsics.
No DL3DV-style conversion is needed.

### Hypersim

Keep the committed [scene roster](plans/hypersim_scenes_seed2026.json) and
[view plan](plans/hypersim_view_plan_seed2026.json) for reproduction. You need
camera HDF5 metadata, `metadata_camera_parameters.csv`, selected HDR RGB files,
and an external contributed Hypersim range downloader (not bundled).

List required images for each scene, adding `--download` to retrieve them:

```bash
python tools/download_hypersim_selected.py \
  --plan plans/hypersim_view_plan_seed2026.json --scene ai_007_005 \
  --downloader /tools/hypersim_range_downloader.py --directory /data/hypersim_raw
python tools/prepare_hypersim_images.py \
  --plan plans/hypersim_view_plan_seed2026.json --scene ai_007_005 \
  --raw-root /data/hypersim_raw --camera-root /data/hypersim_cameras \
  --camera-parameters /data/metadata_camera_parameters.csv \
  --out /data/hypersim_prepared/ai_007_005
```

Repeat for all ten scenes. Preparation rectifies rays to a centered pinhole,
converts poses/scene scale and writes `images/cam_XX/frame.XXXX.png`,
`selected_cameras.npz` and `preprocessing.json` under each scene directory.
One exposure estimated from **input frames only** is applied to inputs and
targets, with gamma 2.2. The runner checks plan hashes, frame order and image
counts. Preserve preprocessing metadata: bounded extra inputs must reuse that
same exposure.

## 4. Run the two Uniform conditions

Check `python tools/run_one_scene_comparison.py --help` for supported flags.
First inspect a plan for a prepared DL3DV scene:

```bash
python tools/run_one_scene_comparison.py \
  --config reproducibility/resolved_config.yaml \
  --dataset-root /data/dl3dv_converted --scene SCENE_ID \
  --out /outputs/dl3dv_plan --plan-only
```

`selection.json` should have six `methods.trajectory.primary` rows, six pairs in
`methods.trajectory.secondary`, and ten `target_indices` disjoint from every input.
Use `--expected-frames N` to enforce a known full scene count. Planning constructs
no model and performs no inference, but still requires data and imported model
dependencies.

Run inside a GPU allocation using a different, new output directory:

```bash
python tools/run_one_scene_comparison.py \
  --config reproducibility/resolved_config.yaml \
  --checkpoint /models/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth \
  --dataset-root /data/dl3dv_converted --scene SCENE_ID \
  --num-primary 6 --num-targets 10 --seed 2026 \
  --render-chunk 2 --warmups 1 --out /outputs/dl3dv_pair --save-gaussians
```

This evaluates `uniform_primary_only` and then `uniform_support`. Both share six
primaries and ten targets; only the second loads twelve supports. Other primary/
target counts are rejected. DL3DV/RE10K derive the target RNG seed from the scene
ID plus seed 2026; Hypersim uses its frozen view plan.

For **RealEstate10K**, replace `--dataset-root` with both:

```bash
--re10k-plan plans/re10k_scenes_seed2026.json --re10k-archives /data/re10k_archives
```

For **Hypersim**, replace it with both:

```bash
--hypersim-plan plans/hypersim_view_plan_seed2026.json --prepared-root /data/hypersim_prepared
```

Keep config/checkpoint/scene/output arguments. Do not mix dataset modes.
Each supports `--plan-only` without a checkpoint. DL3DV optionally accepts
`--baseline-inputs` to reserve a separate baseline's source IDs, with schema
`{"scene":"SCENE_ID","frame_ids":[1,2,3,4,5,6]}` using actual IDs. The current
ten-scene DL3DV Uniform job does not supply that optional file.

## 5. Add Bounded FPS with identical targets

Run the Uniform pair first. Its full `selection.json` is required: the compact
committed metrics JSON/CSVs are not substitutes.

```bash
python tools/run_one_scene_comparison.py \
  --config reproducibility/resolved_config.yaml \
  --checkpoint /models/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth \
  --dataset-root /data/dl3dv_converted --scene SCENE_ID \
  --bounded-baseline-targets /outputs/dl3dv_pair/selection.json \
  --bounded-exclude-target-overlap \
  --out /outputs/dl3dv_bounded --render-chunk 2 --warmups 1 --save-gaussians
```

The runner loads `boundedv2_360.yaml`, overrides its counts to six inputs/ten
targets, selects bounded inputs and reuses the preceding pair's exact targets.
The output is `boundedv2_primary_only`. The overlap flag allows FPS to rerun
within rows 0–50 after target removal; it does not widen the window or change
targets. An adjustment is recorded in `selection.json` (one DL3DV scene).
For RE10K use its two dataset flags from section 4; its ten-scene bounded job
requires no adjustments.

### Hypersim bounded assets

In addition to the original prepared pair, Hypersim needs the committed
[bounded plan](plans/hypersim_bounded_seed2026.json), six bounded cameras per
scene and thirty extra prepared input images total. Four scenes exclude target
overlaps from the first 51 FPS candidates.

1. `tools/export_hypersim_bounded_cameras.py`: supply `--plan` (bounded plan),
   `--source-plan` (original view plan), `--camera-root`, `--camera-parameters`
   and new `--out`. Produces `<scene>.npz` with six matrices and frame keys.
2. `tools/download_hypersim_bounded_missing.py`: supply `--plan`, `--source-plan`,
   `--downloader`, `--directory`. Lists missing HDR files; append `--download`.
3. Build a JSON exposure manifest keyed by scene ID, where each value is the
   **complete existing** `<prepared-root>/<scene>/preprocessing.json` object.
   Supply it as `--exposures` to `tools/prepare_hypersim_bounded_missing.py`,
   with `--plan`, `--source-plan`, `--raw-root`, `--camera-parameters` and new
   `--out`. This reuses the original exposures rather than estimating new ones.
4. Validate NumPy plan choices against Torch FPS in the full environment:

   ```bash
   python -m tools.verify_hypersim_bounded_torch \
     --plan plans/hypersim_bounded_seed2026.json \
     --source plans/hypersim_view_plan_seed2026.json \
     --prepared-root /data/hypersim_prepared
   ```

For bounded inference use the normal Hypersim flags plus **all four**:

```bash
--bounded-baseline-targets /outputs/hypersim_pair/selection.json \
--hypersim-bounded-plan plans/hypersim_bounded_seed2026.json \
--hypersim-bounded-cameras /data/hypersim_bounded_cameras \
--hypersim-extra-root /data/hypersim_bounded_extra
```

The runner checks plan hashes, FPS frame keys/adjustments, matrices and missing
images. Preserve the paired targets and their original preprocessing.

## 6. Inspect outputs and interpret metrics

```text
<run>/
  selection.json              # inputs, targets, mappings, adjustments
  selected_cameras.npz        # loaded camera pool and frame keys
  resolved_config.yaml
  environment.json            # checkpoint/source hashes, device, timing scope
  legacy_equivalence.json     # no-role forward equivalence check
  summary.json                # conditions completed so far
  ground_truth/*.png
  <condition>/
    status.json               # started / complete / failed
    metrics.json
    scores_per_target.json
    primary/*.png
    secondary/*.png           # support condition only
    rendered/*.png
    depth_*.npy
    gaussians_full.pt         # with --save-gaussians
    gaussians.ply             # with --save-gaussians
```

Check every condition's `status.json` before pooling: `summary.json` is
incremental and can represent a partially completed run. The equivalence check
compares the no-role six-view forward against `encoder_depthsplat_reference.py`
with identical weights. It does not assert that support leaves predictions unchanged.

Per-scene PSNR/SSIM/LPIPS average ten targets; dataset means average ten scenes
equally. Higher PSNR/SSIM and lower LPIPS are better. This is mean per-target PSNR,
not PSNR from pooled pixel MSE. Encoder and render time are separate synchronized
passes after warmups; render total is divided by ten for per-target timing.
Preprocessing/transfer time is separate. Memory is the absolute PyTorch peak
allocated/reserved usage including resident models/inputs, recorded before scoring
and export, rather than incremental model-only memory.

**JSON memory is bytes; both CSVs already use GiB despite retained `_bytes`
headers.** The aggregate CSV's unit column records the conversion. Do not divide
CSV memory by `1024**3` again.

The source contains a legacy `environment.json` prototype string claiming global
depth-regressor attention is retained for Uniform runs. That text does not
describe the current role-based `regress_with_primary_attention` implementation.
Use the source/code map below; this audit does not rewrite historical metadata,
metrics or model code.

`--frozen-selection /old/selection.json` requires identical DL3DV inputs/targets/
mapping for a repeated run. With that option, `--export-diagnostics` writes exact
paired tensors to `diagnostic_inputs.npz`; it cannot accompany bounded mode and
is intended for frozen DL3DV pairs. Diagnostic interventions themselves live on
the separate diagnostics branch.

## 7. Model and sampling code

| File | Exact role |
| --- | --- |
| [run_one_scene_comparison.py](tools/run_one_scene_comparison.py) | CLI, custom loaders, paired/bounded selection, role metadata, strict checkpoint loading, equivalence checks, inference, rendering, scoring and exports. |
| [selection_protocol.py](tools/selection_protocol.py) | NumPy `make_plan`: six uniform primaries, twelve unique supports, optional reserved baseline rows, ten seeded targets outside every evaluated input set. Also contains `fps_numpy`. |
| [trajectory_spacing.py](src/dataset/view_sampler/trajectory_spacing.py) | Approximately equal cumulative camera travel distances, rather than equal frame-index intervals. |
| [secondary_selection.py](src/dataset/view_sampler/secondary_selection.py) | Unique local supports along the open trajectory; endpoints use inward supports. Default offset is 0.25 × nominal spacing, where nominal spacing is total path length / (primary count − 1). |
| [view_sampler_bounded_v2.py](src/dataset/view_sampler/view_sampler_bounded_v2.py) | Original `farthest_point_sample` and bounded sampler. Test mode starts at 0 and uses max context gap 50 here; six-view FPS stays in rows 0–50. |
| [boundedv2_360.yaml](config/dataset/view_sampler/boundedv2_360.yaml) | Bounded window/FPS config; runner overrides original counts to six inputs/ten targets. |
| [primary_support.py](src/model/encoder/primary_support.py) | Validates unique/disjoint local roles, excludes self-neighbors, creates explicit matching matrix, gathers primary-only context/results. Primaries use assigned supports; secondary references keep nearest-camera sources. |
| [encoder_depthsplat.py](src/model/encoder/encoder_depthsplat.py) | Rejects role-based training, passes primary rows into depth prediction, filters all-view depth/features before primary Gaussian heads. |
| [mv_unimatch.py](src/model/encoder/unimatch/mv_unimatch.py) | Multi-view depth pipeline. `regress_with_primary_attention` runs primaries jointly and secondary regression per image, then restores the full view count in `finally`. |
| [mv_transformer.py](src/model/encoder/unimatch/mv_transformer.py) | Multiview feature attention and source/camera batching. Primary-only regression does not eliminate support feature attention here. |
| [matching.py](src/model/encoder/unimatch/matching.py) | Source-feature warping with candidate depths and camera poses for cost-volume matching. |
| [encoder_depthsplat_reference.py](src/model/encoder/encoder_depthsplat_reference.py) | Reference no-role forward for numerical equivalence checks. |
| [metrics.py](src/evaluation/metrics.py) | PSNR/SSIM/LPIPS and cached LPIPS network for held-out render scoring. |
| [ply_export.py](src/model/ply_export.py) | Gaussian PLY export; runner supplies primary-only output context. |
| [src/main.py](src/main.py), [model_wrapper.py](src/model/model_wrapper.py) | General upstream training/testing entry point and Lightning wrapper; the controlled comparisons use the custom tool. |

Role indices refer to local rows in the **loaded context tensor**, not filename
IDs. Supports are packed after primaries: `primary_rows` shape `[1,6]`,
`source_rows` shape `[1,6,2]`. Extrinsics are OpenCV camera-to-world and intrinsics
are normalized. Supports still participate in the all-view feature/depth pipeline;
only the six primary views produce Gaussians.

## 8. Data tools and HPC launchers

### Tools in `tools/`

| Tool | Input → output / intended use |
| --- | --- |
| `download_dl3dv_selected.py` | Plan + inventory + existing raw root → verified/reused ten raw scenes; explicit dry-run/download modes. |
| `download_re10k_selected.py` | Pinned roster → ten verified tar files; immediate downloads. |
| `re10k_archive.py` | Tar metadata/images → checked camera/RGB arrays; helper, not a CLI. |
| `select_hypersim_scenes.py` | Public metadata CSV → seeded roster and three plotting scenes. Keep committed roster for reproduction. |
| `prepare_hypersim_views.py` | Roster + image CSV + camera HDF5 → frozen inputs/targets. Keep committed plan for reproduction. |
| `download_hypersim_selected.py` | View plan → list or selected HDR downloads; external downloader required. |
| `hypersim_camera_model.py` | Camera CSV → centered-pinhole rectification/ray mapping; helper. |
| `prepare_hypersim_images.py` | Selected HDR/cameras → rectified PNGs, camera NPZ, preprocessing using input-derived exposure. |
| `plot_hypersim_selection.py` | Plan + camera metadata → 3D input/path plots for three chosen scenes. |
| `plan_hypersim_bounded.py` | Original plan + full cameras → first-51-frame FPS plan, missing input keys and overlap adjustments. |
| `verify_hypersim_bounded_torch.py` | Plans + preprocessing → validates NumPy choices with repository Torch FPS. Use `python -m tools.verify_hypersim_bounded_torch` so `src` is importable. |
| `export_hypersim_bounded_cameras.py` | Bounded plan + original cameras → six bounded matrices/frame keys per scene in NPZ. |
| `download_hypersim_bounded_missing.py` | Plans → list/download thirty additional HDR inputs. |
| `prepare_hypersim_bounded_missing.py` | Extra HDR + original exposure metadata → additional prepared PNGs; existing images unchanged. |
| `test_selection_protocol.py` | CPU checks for selection, target exclusion, counts and path mapping. |
| `test_primary_support.py` | NumPy role validation and optional PyTorch batch/neighbor/result routing. Tensor checks skip if PyTorch is absent. |
| `check_results.py` | JSON/CSVs + retained poster reference → numerical audit and optional report; standard library only. |

Each CLI has `--help`; some preparation tools import h5py/SciPy before parsing
arguments and need those dependencies even for help.

### Jobs in `jobs/`

These are site-specific Slurm scripts. Adapt `#SBATCH`, `/home/3274075/...` paths,
modules, conda activation, cache, checkpoint/data/config and log directories.
`CODE` selects the checkout in comparison launchers but does not replace every
hard-coded preparation-job path. This documentation/audit submits no jobs.

| Job | Purpose/dependency |
| --- | --- |
| `download_dl3dv_selected.sbatch` | Selected raw DL3DV downloads on the configured CPU partition. |
| `convert_dl3dv_selected.sbatch` | Convert/validate ten scenes and build the index; adapt its external converter checkout. |
| `download_re10k_selected.sbatch` | Download/verify ten RE10K tar files. |
| `compare_dl3dv_ten_scenes.sbatch` | Sequential Uniform pairs for ten scenes; writes `all_scenes_metrics.json`. |
| `compare_dl3dv_bounded_ten.sbatch OLD_ROOT` | Requires completed pairs at `OLD_ROOT/<scene>/`; adds bounded FPS and combines three conditions. |
| `compare_re10k_ten_scenes.sbatch` | Uniform pairs for ten RE10K tar scenes. |
| `compare_re10k_bounded_ten.sbatch OLD_ROOT` | Requires completed pairs at `OLD_ROOT/<scene>/`; adds bounded FPS and combines conditions. |
| `compare_hypersim_first_scene.sbatch` | First Uniform pair, `ai_007_005`. |
| `compare_hypersim_remaining.sbatch` | Array indices 1–9 run remaining frozen scenes; each job writes `<job-root>/comparison/`. |
| `compare_hypersim_bounded_ten.sbatch UNIFORM_ROOT` | Requires ten pairs at `UNIFORM_ROOT/<scene>/comparison/`, bounded cameras and extra PNGs; preflight, bounded runs and three-condition aggregation. |

After adapting scripts on the cluster:

```bash
export CODE=/path/to/your/depthsplat_Group_project
sbatch jobs/compare_dl3dv_ten_scenes.sbatch
# After completion, substitute the actual output directory:
sbatch jobs/compare_dl3dv_bounded_ten.sbatch /path/to/completed_uniform_output
```

For Hypersim, arrange directories or symlinks so
`UNIFORM_ROOT/<scene>/comparison/` points to each completed pair. Its original
jobs create separate job roots; an unrearranged collection does not meet the
bounded launcher's input layout.

## 9. Verify results before reporting

```bash
python tools/test_selection_protocol.py
python tools/test_primary_support.py
python tools/check_results.py
python tools/check_results.py --poster /path/to/DepthSplat_Poster_85x120_No_CVPR_Updated.pptx
```

The audit verifies all 90 scene/condition CSV rows against three JSON summaries
(720 metric values), recomputes 72 aggregate rows including minima/maxima, checks
target identities/view/Gaussian counts and all 27 printed poster quality means.
`results/poster_reference.json` preserves visually transcribed labels and the
original file/chart hashes. Without `--poster`, that transcription is used;
with it, the exact supplied PPTX is verified too. Exit 0 means these checks pass.

```bash
python tools/check_results.py --poster /path/to/poster.pptx --report /outputs/metrics_check.md
```

The checker does not regenerate source tables. Bounded ten-scene jobs create
per-dataset `all_scenes_metrics.json`; uploaded CSVs are derived summaries, and no
original CSV-producing script is present. For new runs, derive rows from new
three-condition JSON, convert memory once and compute dataset statistics over
exactly ten scenes. Keep labels, rosters, target identities and units explicit.

The current audit finds **no numerical quality mismatch**. It checks printed
means; unlabelled scatter points have no exact data backing inside the supplied
PPTX. Per-scene values reconcile between CSV and JSON rather than being decoded
from image coordinates. Numerical time/memory labels are absent from the poster,
so those metrics are checked against JSON only. Independent rescoring requires
original renders/ground truth and per-target scoring files, not committed here.

## 10. Common failures

| Symptom | Check/action |
| --- | --- |
| Output directory already exists | Choose a new `--out`, also between planning and inference. |
| Missing DL3DV index or scene | Complete conversion and the launcher's index-validation step. |
| `src` import fails in Torch verifier | Use `python -m tools.verify_hypersim_bounded_torch` from the repo root. |
| Hypersim/RE10K config rejected | Keep the DL3DV-trained Gaussian model config; custom loaders handle evaluation data. |
| Checkpoint key/shape errors | Use full reconstruction checkpoint and matching architecture; loading is strict. |
| Bounded inputs overlap targets | DL3DV: inspect `--bounded-exclude-target-overlap`. Hypersim: use verified bounded plan plus all assets. Preserve targets. |
| Hypersim hash/order/count mismatch | Match original view plan, preprocessing and selected camera NPZ. |
| Missing bounded Hypersim image | Prepare thirty extra inputs with original exposures and export the six cameras per scene. |
| Same Gaussian count with support | Expected: only six primaries generate Gaussians. |
| CSV memory far smaller than JSON | Expected unit difference: GiB vs bytes. |
| Audit discrepancy | Compare named JSON/CSV/reference values; do not alter recorded metrics merely to match rounded poster labels. |

CPU checks, source inspection and metric reconciliation do not replace a full
GPU/data/Slurm reproduction.
