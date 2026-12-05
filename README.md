# Primary-only depth attention: trajectory and support-view experiment

This experiment is included in `main`. Its earlier development branch was `experiment/primary-only-depth-attention`

This project compares the original bounded FPS input selection with six primary
views spaced along the camera trajectory, and tests whether twelve nearby support
views help those same primaries reconstruct held-out images. It evaluates a frozen
DepthSplat checkpoint; the experiment does not train new parameters.
We hypothesized that spreading primary views across the full camera trajectory would capture viewpoints outside the original sampler’s window, while two nearby supports per primary could improve local depth evidence without generating additional Gaussians.

- [INSTRUCTIONS.md](INSTRUCTIONS.md): environment, data preparation, commands,
  every project-specific tool/job, model changes and output files.
- [Poster metrics check](results/POSTER_METRICS_CHECK.md): numerical reconciliation
  of the supplied poster, JSON results and CSV tables.
- [Upstream README](UPSTREAM_README.md), [datasets](DATASETS.md), [model zoo](MODEL_ZOO.md).

## Experiments in this repository

- **This branch (`main`):** original bounded FPS, uniform primaries, and uniform primaries with twelve supports across three datasets.
- **[Focused secondary diagnostics](https://github.com/simomarra/depthsplat_Group_project/tree/feature/focused-secondary-diagnostics):** two hybrids on ten DL3DV scenes that separate the effects of secondary depth and confidence from secondary-enhanced features. Its internal reference uses six uniform primaries.

## The three reported conditions

| Table/poster label | JSON condition | Inputs and selection |
| --- | --- | --- |
| Bounded FPS | `boundedv2_primary_only` | Six primaries, original `boundedv2_360` test window (rows 0–50), FPS over camera positions. |
| Uniform | `uniform_primary_only` | Six primaries at approximately equal cumulative travel distances along the full input trajectory. |
| Uniform + 12 support | `uniform_support` | The same six primaries plus two distinct local support images per primary. |

Every condition emits Gaussians for six primaries only: at 256 × 448 and one
Gaussian per pixel this is 688,128 Gaussians. The three conditions share ten held-out
target images per scene. A default runner invocation produces the two Uniform
conditions. Bounded FPS is a **separate run**, using `--bounded-baseline-targets`
to reuse the paired run's exact targets.

If bounded inputs overlap held-out targets, the controlled baseline can rerun FPS
with those targets removed from the first-51-frame candidate pool. The summaries
record one adjusted DL3DV scene and four Hypersim scenes; evaluation targets stay fixed.

## What “primary-only attention” means

The multiview feature/depth pipeline still processes all 18 loaded images.
`regress_with_primary_attention` groups primaries for joint **depth-regressor**
attention, processes secondary depth regression per image, then restores the
attention view count. Primary results alone enter the Gaussian prediction branch.

Supports are not removed from the multiview feature transformer, and their depth
computation is not skipped. The no-role six-view path retains the original forward
behavior. See the [code map](INSTRUCTIONS.md#7-model-and-sampling-code).

## Recorded quality means

Unweighted mean over ten scenes per dataset; each scene score averages ten target
images. Higher PSNR/SSIM and lower LPIPS are better.

| Dataset | Condition | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: |
| DL3DV | Bounded FPS | 14.72 | 0.460 | 0.434 |
| DL3DV | Uniform | 17.35 | 0.527 | 0.370 |
| DL3DV | Uniform + 12 support | 16.00 | 0.516 | 0.389 |
| Hypersim | Bounded FPS | 15.88 | 0.553 | 0.434 |
| Hypersim | Uniform | 16.38 | 0.581 | 0.406 |
| Hypersim | Uniform + 12 support | 15.23 | 0.555 | 0.426 |
| RealEstate10K | Bounded FPS | 19.34 | 0.675 | 0.346 |
| RealEstate10K | Uniform | 23.85 | 0.855 | 0.164 |
| RealEstate10K | Uniform + 12 support | 20.20 | 0.768 | 0.268 |

All 27 numbers match the supplied poster's printed quality means at its rounding
precision. Uniform has the best quality means across all three datasets; adding
support worsens those means and increases mean encoder time and peak allocated
memory. These are sample means, not a significance claim.

## Use the code

Follow [INSTRUCTIONS.md](INSTRUCTIONS.md). Inference needs a compatible Linux/CUDA
environment, the full Gaussian reconstruction checkpoint, its resolved model config
and prepared data. The committed `reproducibility/resolved_config.yaml` records
the configuration; adapt its machine paths. Checkpoints, images, prepared Hypersim
camera files and original run directories are not bundled.

For a prepared DL3DV scene, inspect a plan first:

```bash
python tools/run_one_scene_comparison.py \
  --config reproducibility/resolved_config.yaml \
  --dataset-root /data/dl3dv_converted --scene SCENE_ID \
  --out /outputs/new_plan --plan-only
```

Replace the example paths and scene. For inference, use a **different** new output
directory, remove `--plan-only` and add
`--checkpoint /models/depthsplat-full.pth --save-gaussians` inside a GPU allocation.
Planning avoids model construction/inference but still requires data and the
imported DepthSplat dependencies.

## Read and verify results

`results/*_three_conditions_metrics.json` contains the per-scene source summaries.
`per_scene_metrics.csv` has 90 scene/condition rows; `dataset_means.csv` has 72 rows
of means/minima/maxima/counts across eight metrics.

**Memory units:** JSON `_bytes` values are bytes. In both CSVs, those columns already
contain **GiB**, converted with `/ 1024**3`, despite retaining `_bytes` names.
Do not convert them again. Timing is in seconds, with CSV render time per target.
The poster prints quality means, not numerical timing/memory values.

```bash
# Numerical audit; standard library only, no data/checkpoint/GPU needed
python tools/check_results.py
# Also verify the supplied poster and its embedded chart fingerprints
python tools/check_results.py --poster /path/to/DepthSplat_Poster_85x120_No_CVPR_Updated.pptx

# Existing CPU checks (NumPy; PyTorch for tensor-routing coverage)
python tools/test_selection_protocol.py
python tools/test_primary_support.py
```

The audit reconciles 720 per-scene CSV values, 72 aggregate rows and all 27 poster
mean labels. Full reconstruction, original image scoring and Slurm execution were
not rerun in this documentation/audit pass. The poster and existing metrics were preserved.
