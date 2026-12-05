# Focused DL3DV secondary diagnostics

This experiment evaluates two inference-only hybrids on ten DL3DV scenes:

- `secondary_depth_confidence`: primary features with depth and confidence from the pass using twelve secondaries.
- `secondary_features_only`: secondary-enhanced features with depth and confidence from the six-primary pass.

`baseline_internal` is the six-uniform-primary reference, not the original bounded FPS sampler. All conditions score the same ten frozen targets per scene. No weights are trained.

## Inputs

Follow the dataset setup instructions on main for the DepthSplat environment, DL3DV checkpoint, and converted DL3DV scenes. The ten frozen selections are in `reproducibility/dl3dv_focused_frozen_uniform/`. The exact run configuration is `reproducibility/dl3dv_focused_resolved_config.yaml`.

## Run on the HPC

Change the account-specific `/home/3274075/...` paths in `jobs/run_dl3dv_focused_ten.sbatch` if using another account. Submit the job from this repository's root with `sbatch jobs/run_dl3dv_focused_ten.sbatch`.

The job writes `all_scenes_metrics.json` under `DepthSplat_view_selection/outputs/dl3dv_focused_two_JOBID/`. Recorded scene-level results from job 788125 are in results/all_scenes_metrics.json, and their unweighted means are in results/condition_means.csv. Full provenance remains in the HPC job output.
