# Focused secondary-view diagnostics for DepthSplat

This branch reproduces two **inference-only** tests of how twelve secondary views affect DepthSplat. Each test keeps six uniformly selected primary views and the same ten held-out targets for each of ten DL3DV scenes. The model weights are frozen; each reconstruction still generates Gaussians from the six primaries only.

The two hybrids combine outputs from a six-primary pass and a six-primary-plus-twelve-secondary pass:

| Condition | Features used for Gaussian prediction | Depth and confidence |
| --- | --- | --- |
| `baseline_internal` | Six-primary pass | Six-primary pass |
| `secondary_depth_confidence` | Six-primary pass | Pass with secondaries |
| `secondary_features_only` | Pass with secondaries | Six-primary pass |

`baseline_internal` is **uniform primaries**, not the original bounded FPS sampler. The secondary views are assigned two per primary and do not generate Gaussians themselves.

## Recorded results

These are unweighted means of ten scene-level values; each scene uses the same ten held-out targets across conditions. Higher PSNR/SSIM and lower LPIPS are better.

| Condition | Scenes | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| Uniform primaries (`baseline_internal`) | 10 | 17.347 | 0.5264 | 0.3705 |
| Secondary depth + confidence | 10 | 16.580 | 0.5320 | 0.3749 |
| Secondary features only | 10 | 16.907 | 0.5153 | 0.3806 |

The [per-scene results](results/all_scenes_metrics.json) and [dataset means](results/condition_means.csv) come from completed HPC job 788125. The CSV name `uniform_primaries` refers to `baseline_internal` in the per-scene JSON.

## Setup and reproduction

Follow [main's setup instructions](https://github.com/simomarra/depthsplat_Group_project/blob/main/INSTRUCTIONS.md) for the DepthSplat environment, DL3DV checkpoint, and converted dataset. Then follow the [focused diagnostic instructions](DIAGNOSTICS_INSTRUCTIONS.md) to set account-specific HPC paths and submit `jobs/run_dl3dv_focused_ten.sbatch` from this repository's root. The scene and view selections are frozen in [`reproducibility/dl3dv_focused_frozen_uniform/`](reproducibility/dl3dv_focused_frozen_uniform/).

## Code map

| Location | Role |
| --- | --- |
| [`src/model/encoder/`](src/model/encoder/) | DepthSplat encoder, primary-only depth-regressor attention, and primary/secondary routing. |
| [`tools/run_one_scene_comparison.py`](tools/run_one_scene_comparison.py) | Exports exact paired inputs and ordinary six-view/eighteen-view passes. |
| [`diagnostics/`](diagnostics/) | Defines the two hybrids, combines cached pass outputs, verifies input alignment, renders, and scores targets. |
| [`jobs/run_dl3dv_focused_ten.sbatch`](jobs/run_dl3dv_focused_ten.sbatch) | Runs the ten frozen scenes on the HPC. |
| [`reproducibility/`](reproducibility/) | Saved configuration and frozen scene selections. |
| [`results/`](results/) | Recorded per-scene metrics and dataset means. |

No additional model training is performed for these diagnostics. Raw DL3DV scenes, the pretrained checkpoint, and full render/target arrays are not stored in this repository.
