# Diagnostics code, results and poster review

Review date: 2026-12-05. Source branch snapshot: `9bb1141`.

## Result checks

- `scene_averages.csv`: **22 aggregate rows** across four historical source runs.
- `per_target.csv`: **160 rows**, grouped into twenty sets of eight target scores.
- All **60 available PSNR/SSIM/LPIPS scene-mean cells** recompute exactly from
  the per-target CSV at Python floating-point precision (maximum difference 0).
- Every available target list matches its committed scene plan.
- Two `full_support_existing` ordinary controls have only aggregate scores.
  Their absent per-target files are explicitly recorded in `provenance.json`.
- Duplicate baselines/controls across source runs are intentionally preserved,
  including small rerun differences. Do not pool all rows as independent scenes.
- `hybrid_support_features` correctly maps to `secondary_features_depth`.
  Historical CNN/mono/MV feature controls also use support depth; they are not
  baseline-depth features-only measurements.

The original raw HPC JSON files are not tracked here. Their recorded SHA-256
values establish the archive's stated provenance but cannot be independently
reverified without those source files. This pass checks the committed CSVs
against each other and the frozen plans, not a new image-scoring run.

## Poster comparison

Poster: `DepthSplat_Poster_85x120_No_CVPR_Updated.pptx`, the supplied single-slide
poster. SHA-256: `ca685f898d33d575622fbaded1fda26691f24024733f7e0d47c7e2088da75da7`.

The diagnostic diagram is embedded as `ppt/media/image9.png`, SHA-256
`f07c8c9d499a3803efdea3458de715484dcfeccc3199edc095de29f62b581dae`. It was visually inspected.

| Poster item | Branch condition/evidence | Verdict |
| --- | --- | --- |
| Hybrid 1: Secondary depth + confidence | `secondary_depth_confidence`: baseline features, support depth/confidence. Historical scene-1 measurement exists. | Source routing matches the diagram. |
| Hybrid 2: Secondary-enhanced features | `secondary_features_only`: support features, baseline depth/confidence. | Implemented, but no completed measurement is committed. |
| Only six primaries generate Gaussians | Role routing and intervention sink checks keep primary RGB/cameras and 688,128 Gaussians. | Consistent with the diagram; full GPU checks still need execution. |
| Support can reduce reconstruction quality | All four archived FPS/Uniform pairs lose PSNR/SSIM and gain LPIPS with full support. | Consistent direction for these two scenes. |
| Ten-scene means for DL3DV, Hypersim and RealEstate10K | This branch has two exploratory DL3DV scenes, eight targets each, saved-loop FPS/Uniform and all-view depth attention. | Not the same sample/protocol; no numerical equality claim is possible. |
| Attention dilution / conflicting evidence | Interventions show where changing depth/confidence/features changes output quality. | Plausible explanations, not proven mechanisms from these archived scores alone. |

The supplied poster has no printed table of diagnostic hybrid scores. Its
quality charts and the 402-frame trajectory illustrations are not a numerical
reference for this branch's two 410/396-frame scene catalogues. The poster's
Hybrid 2 must not be assigned the historical `hybrid_support_features` score:
that measured condition also changed depth.

## Code review

Inspected the exported input contract, source table, cached-predictor
substitution, Gaussian-regressor/head/adapter hooks, saved-plan mapping,
common-mask reprojection, feature statistics and plotting entry points.
The diagnostic branch retains its all-view attention model; it does not inherit
the primary-only depth-regressor intervention from the other branch.

Two reproducible tooling issues were addressed:

1. `diagnostics.plot_renderings` wrote Unicode arrows using the Windows default
   encoding. The existing plotting smoke test failed with `UnicodeEncodeError`.
   The Markdown report now explicitly uses UTF-8; the same smoke test passes.
2. The inherited `tools/compare_first_loop.py` and `tools/plot_saved_selection.py`
   imported a missing `compare_primary_selection` module. Restored the shared
   plotting helper and its two headless regression checks from the previously
   reviewed all-view branch update. Diagnostic inference/model behavior is unchanged.

## Checks and limitations

- 25 diagnostic CPU tests: 24 initially passed; the plotting smoke test passed
  after the UTF-8 fix. It exercises rendering panels, confidence/features and
  reprojection on temporary synthetic inputs, which are not experiment results.
- 38 existing sampler/plan/role tests passed, including all tensor checks.
- Two restored selection plotting checks passed. Total: **65 CPU tests passed**,
  with no skipped tensor checks.
- Tracked Python source parsed successfully; Slurm syntax and CLI help were checked.
- Local environment: Python 3.12, PyTorch 2.15.0+cpu; CUDA unavailable.
  Hydra/OmegaConf, checkpoint, converted scene data and original run arrays are
  also unavailable here. This is not a reproduction of the recorded CUDA environment.

The new six-condition GPU run and its equivalence/sink checks remain pending.
Run the export followed by `diagnostics.run` on the original environment, then
require `status.json = complete` and inspect `checks.json` before interpreting
new-condition results. Cached intervention timings are not inference benchmarks.

The existing historical metrics, representative measured figure and poster were
not edited. Generated smoke-test data/figures remain temporary.

## Result file fingerprints

| File in `diagnostics/results/legacy/` | SHA-256 |
| --- | --- |
| `scene_averages.csv` | `f275a5731e3ddd7f4f5fbadb6568f03a855879ba368a40b047db25ed04898d9b` |
| `per_target.csv` | `9646014cb8f96dbc56e9ad200e895c4056e896a0aa6e716f1bbf03c25d8f0853` |
| `provenance.json` | `688d9eba5a1cae2d5f0bd6562067df6a55bbc3d7af5bcb68ff7a900d5dfd22b6` |
