# Fixed-primary support-view diagnostics

Branch: `feature/focused-secondary-diagnostics`.

[Experiment](#1-understand-the-experiment) · [Results](#3-what-the-recorded-results-say) ·
[Run it](#5-run-the-code) · [Code map](#6-code-map) · [Validation](#8-validation-and-limits)

This branch asks: **when twelve support images change a reconstruction, is the
change coming from depth, matching confidence, or image features?** It keeps the
six primary photographs fixed and swaps selected outputs between two forward
passes of the same frozen DepthSplat model.

The code uses **all-view depth attention**, inherited from
`experiment/all-view-depth-attention` (`f5c3721`). It is a different experiment
from the primary-only-depth-attention branch. No new weights are trained.

## 1. Understand the experiment

- **Primary images:** six inputs that generate the final 3D Gaussians.
- **Support/secondary images:** twelve additional photographs, two assigned to
  each primary. They contribute to feature/depth computation but emit no Gaussians.
- **Baseline pass (B):** model outputs using the six primaries alone.
- **Support pass (S):** outputs using those same six primaries plus twelve supports,
  gathered back into the original primary order.
- **Targets:** eight held-out images used only to score/render the result.

Within each comparison, primary RGB, order, cameras, bounds, preprocessing,
checkpoint and targets are unchanged. Only the selected model outputs change.
There are always 688,128 Gaussians (6 × 256 × 448), but support still increases
computation. FPS and Uniform are separate paired experiments with different primaries.

The two committed plans use exact inspected selections **within a saved first
loop**, mapped by source filename ID. Their FPS control is FPS within that loop;
it is not the poster's first-51-frame bounded FPS baseline. Do not mix those labels.

## 2. What the six conditions mean

“Features” means the CNN, monocular and multiview feature groups supplied to the
ordinary feature upsampler. “Confidence” is the maximum softmax probability over
depth candidates; it measures probability sharpness, not verified accuracy.

| Condition | Features | Depth | Confidence | Completed historical measurement? |
| --- | --- | --- | --- | --- |
| `baseline` | B | B | B | Yes |
| `secondary_depth_only` | B | S | B | Yes |
| `secondary_depth_confidence` | B | S | S | Yes |
| `secondary_features_only` | S | B | B | **No; new controlled condition** |
| `secondary_features_depth` | S | S | B | Yes |
| `full_secondary` | S | S | S | Yes |

`--feature-ablations` adds six group controls:

| Condition | Feature group from S | Depth | Confidence |
| --- | --- | --- | --- |
| `secondary_cnn_features_only` | CNN only | B | B |
| `secondary_mono_features_only` | Monocular only | B | B |
| `secondary_mv_features_only` | Multiview only | B | B |
| `secondary_depth_cnn_features` | CNN only | S | B |
| `secondary_depth_mono_features` | Monocular only | S | B |
| `secondary_depth_mv_features` | Multiview only | S | B |

Unlisted feature groups stay B. The last three correspond to measured historical
`hybrid_support_cnn/mono/mv` interventions; the first three have no completed
measurements in the committed archive. Historical `hybrid_support_features`
used **both support features and support depth**. It must not be relabelled
as `secondary_features_only`.

The runner caches B/S predictor outputs and sends each combination through the
normal Gaussian branch. The chosen depth also positions Gaussians; confidence
feeds both Gaussian prediction modules. Mixed conditions can intentionally pair
a depth with confidence from a different pass. They are diagnostic interventions,
not separately trained models or inference speed benchmarks.

## 3. What the recorded results say

The files in [diagnostics/results/legacy](diagnostics/results/legacy) contain
historical measured results, not a completed run of the new six-condition suite.
Scores below are rounded to five decimals; raw CSV precision is preserved.
Higher PSNR/SSIM and lower LPIPS are better.

### Ordinary six-view versus eighteen-view runs

| Scene | Primary selection | Pass | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | FPS within saved loop | 6 primaries | 20.34405 | 0.61898 | 0.24431 |
| 1 | FPS within saved loop | 6 primaries + 12 supports | 14.54756 | 0.51284 | 0.34680 |
| 1 | Uniform | 6 primaries | 19.83903 | 0.59300 | 0.26047 |
| 1 | Uniform | 6 primaries + 12 supports | 14.63031 | 0.49606 | 0.37127 |
| 2 | FPS within saved loop | 6 primaries | 19.21536 | 0.58891 | 0.30137 |
| 2 | FPS within saved loop | 6 primaries + 12 supports | 12.72580 | 0.49281 | 0.39751 |
| 2 | Uniform | 6 primaries | 19.30195 | 0.61776 | 0.28560 |
| 2 | Uniform | 6 primaries + 12 supports | 13.37574 | 0.53193 | 0.37025 |

In all four pairs, adding supports lowers PSNR/SSIM and raises LPIPS. This
supports the poster's qualitative concern that support images can harm quality.
It does not establish that Uniform always beats FPS on these two scenes.

### Scene 1 Uniform: measured component substitutions

Source run: `ablation_uniform_scene1_772082`.

| Condition | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Baseline (B/B/B) | 19.83722 | 0.59305 | 0.26052 |
| Support depth only | 19.77439 | 0.61760 | 0.25891 |
| Support features + depth | 18.20561 | 0.58219 | 0.29308 |
| Support depth + confidence | 15.85313 | 0.54952 | 0.32463 |
| Full support | 14.63180 | 0.49631 | 0.37120 |

Depth alone changes quality only slightly: PSNR falls by about 0.063 dB while
SSIM and LPIPS improve. Depth plus support confidence is substantially worse.
Support features plus support depth also reduce quality. These observations
locate useful intervention points; they do not prove a universal cause such as
attention dilution.

### Scene 1 Uniform: measured feature-group substitutions

These three historical rows all retain **support depth and baseline confidence**:

| Condition | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: |
| Support CNN + support depth | 19.77443 | 0.61761 | 0.25891 |
| Support monocular + support depth | 19.77439 | 0.61760 | 0.25891 |
| Support multiview + support depth | 18.20559 | 0.58219 | 0.29308 |

CNN/monocular substitutions are almost identical to the depth-only result;
the multiview substitution is almost identical to the all-features-plus-depth
result. This is evidence from one scene, not a general feature ranking.

The archive has 22 aggregate rows across four source runs and 160 per-target
rows. Twenty aggregate rows recompute exactly from eight targets each. Two
`full_support_existing` controls have aggregate scores only, explicitly listed
in [provenance.json](diagnostics/results/legacy/provenance.json). Baselines and
controls repeated across runs are retained separately; do not average all 22
rows as though they were independent scenes.

## 4. How this relates to the poster

The supplied poster's **Hybrid 1: Secondary depth + confidence** matches
`secondary_depth_confidence`. Its **Hybrid 2: Secondary-enhanced features**
uses baseline depth/confidence and matches `secondary_features_only`, whose
measurement is still pending here. The measured `hybrid_support_features` row
is a different combination because it also uses support depth.

The poster's numerical evaluation charts average ten scenes per dataset across
DL3DV, Hypersim and RealEstate10K. This branch stores two exploratory DL3DV
scenes with eight targets each and all-view attention. Its tables cannot be
used to reproduce or numerically validate those poster means. The poster has
no printed diagnostic-hybrid metric table to compare directly.

See [diagnostics/REVIEW.md](diagnostics/REVIEW.md) for the numerical checks,
poster mapping, code review and remaining GPU-validation requirements.

## 5. Run the code

### Environment and data

Follow the [upstream installation](README.md#installation) or use the original
working DepthSplat environment. The recorded GPU setup was Python 3.10.22,
PyTorch 2.4.0+cu124, CUDA 12.4 and an A100 MIG 4g.40gb, with the rasterizer,
xformers, DINOv2 and LPIPS caches. `requirements.txt` is not an exact lockfile.
CPU tests/plots need NumPy, Matplotlib and Pillow; tensor tests also use PyTorch.

The checkpoint is
`depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth`, SHA-256
`02c7b19d8d038f71b512ef434d42b49698c3288d8ed65b748c04bd43d298f37a`.
Loading is strict. Data/checkpoints/original run arrays are not bundled.

The converted DL3DV root needs `test/index.json`, full scene chunks and matching
source frame IDs. The generated config expects original images at **540 × 960**
before preprocessing to 256 × 448. Do not substitute the 270 × 480 configuration
from another branch. It uses Base/vitb, two scales, 128 initial depth candidates,
two matching sources, near 0.5/far 200, and no baseline rescaling.

| Scene | Full scene ID | Catalogue frames | Exact target rows |
| --- | --- | ---: | --- |
| 1 | `0bfdd020cf475b9c68e4b469d1d1a2d0cad303eefe8b78fb2307855afdaac8be` | 410 | 17, 35, 52, 70, 87, 105, 122, 140 |
| 2 | `ff592398657b3dfe94153332861985194a3e3c9d199c4a3a27a0ce4038e81ade` | 396 | 23, 46, 70, 93, 116, 139, 163, 186 |

The plan filenames are the full scene IDs under `diagnostics/plans/`. Rows refer
to the saved catalogue and are mapped by filename ID to converted dataset rows.

### Step A: export exact baseline/support inputs

Run from the repository root in an isolated checkout. Replace example paths;
use your cluster's GPU allocation or the supplied Slurm launchers.

```bash
conda activate depthsplat
export SUITE_REPO="$PWD"
export DATA_ROOT=/data/dl3dv_960p_test_subset
export CHECKPOINT=/models/depthsplat-gs-base-dl3dv-256x448-randview2-6-02c7b19d.pth
export SCENE=0bfdd020cf475b9c68e4b469d1d1a2d0cad303eefe8b78fb2307855afdaac8be
python -m diagnostics.make_config --dataset-root "$DATA_ROOT" \
  --checkpoint "$CHECKPOINT" --out diagnostics/local_config.yaml
sbatch diagnostics/jobs/infer.sbatch \
  --config diagnostics/local_config.yaml --dataset-root "$DATA_ROOT" \
  --checkpoint "$CHECKPOINT" --scene "$SCENE" \
  --selection-plan "diagnostics/plans/$SCENE.json" \
  --out outputs/focused_export_scene1
```

Adapt `#SBATCH` settings and module names first. Launchers inherit the activated
environment; optional `DIAG_ENV=/path/to/env` activates their recorded module setup.
Model computation belongs in a GPU allocation, not on a cluster login node.

The export evaluates FPS baseline/support and Uniform baseline/support, and
writes exact preprocessed `diagnostic_inputs.npz` files. Existing original
exports can be reused only if they also contain `environment.json`,
`selection.json` and `resolved_config.yaml`. Never guess missing preprocessing.
Use a new output directory; do not overwrite original experiments.

### Step B: run the interventions after export completes

```bash
export EXPORTED="$PWD/outputs/focused_export_scene1"
sbatch diagnostics/jobs/run_suite.sbatch \
  --run "$EXPORTED" --method trajectory --checkpoint "$CHECKPOINT" \
  --out outputs/focused_scene1_uniform --feature-ablations
```

`trajectory` means Uniform. Use `--method fps` with another output directory
for FPS primaries. For scene 2, change `SCENE`, its plan and both output paths.
Without `--feature-ablations`, the six main conditions run. Use `--conditions`
to select a subset; baseline is always included. The six-panel rendering plot
requires all six main conditions.

### Step C: inspect only completed outputs

Check `status.json` is `complete`, then read `checks.json` and `summary.json`.
Output includes per-target CSV/JSON, renders, selected depth arrays,
`inspection.npz` and checkpoint/input/source fingerprints. The runtime verifies
fixed inputs, assigned neighbors, exported depths, selected features/depth/
confidence at every Gaussian-branch entry, Gaussian counts, baseline equivalence
and full-support equivalence. A failed check is not a completed experiment.

```bash
python -m diagnostics.plot_renderings --run outputs/focused_scene1_uniform \
  --out outputs/focused_scene1_uniform/figures/renderings \
  --targets 35 70 --crop 144 64 160 160
python -m diagnostics.inspect --run outputs/focused_scene1_uniform \
  --out outputs/focused_scene1_uniform/figures/inputs --primaries 0 101
python -m diagnostics.reproject --run "$EXPORTED" --method trajectory \
  --out outputs/focused_scene1_uniform/figures/reprojection \
  --targets 35 70 --primaries 0 37
```

Plot defaults show one target/primary. `--all-figures` shows every panel;
numerical tables still cover all targets/primaries. Crops are x,y,width,height
in saved pixels and are shared across conditions. Keep large generated outputs
outside Git.

To regenerate the **historical** five-condition figure without GPU/data:

```bash
python -m diagnostics.plot_legacy --out outputs/legacy_per_target.png
```

That figure is not a completed six-condition result.

## 6. Code map

| File(s) | What they do |
| --- | --- |
| `diagnostics/infer.py` → `tools/run_one_scene_comparison.py` | Ordinary four-condition inference/export using the existing model, strict checkpoint loading, metrics and exact preprocessed input arrays. |
| `diagnostics/run.py` | Recomputes and caches B/S predictor outputs, swaps them, checks every destination in the Gaussian branch, renders and scores each condition. Cached timings are not full-inference benchmarks. |
| `diagnostics/conditions.py` | Defines all twelve feature/depth/confidence source combinations; `mix_results` selects whole tensors without mutating inputs. |
| `diagnostics/io.py` | JSON/CSV/NPZ I/O, hashes, input-shape/order/camera/bound checks, disjoint roles and target leakage checks. |
| `diagnostics/make_config.py` | Composes the recorded Base/vitb DL3DV architecture and 960p preprocessing config from repository Hydra configs. |
| `diagnostics/plans/*.json` | Two exact filename catalogues, primary/support selections and target lists; mappings tolerate converted-row permutations. |
| `diagnostics/jobs/infer.sbatch`, `run_suite.sbatch` | GPU export/intervention launchers; adapt cluster paths/settings and set `SUITE_REPO`. |
| `diagnostics/plot_renderings.py` | GT plus six condition renders, identical crops, common-scale PNG RGB errors, per-target plots and scene tables. |
| `diagnostics/inspect.py`, `feature_maps.py` | Confidence distributions/maps and feature RMS, relative differences and cosine similarity before/after feature upsampling. |
| `diagnostics/reproject.py`, `reprojection.py` | NumPy primary-depth/RGB projection with nearest-pixel z-buffering, identity checks, coverage and common-mask photometric errors. |
| `diagnostics/plot_legacy.py` | Draws the measured historical five-condition scene-1 plot from tracked CSVs. |
| `diagnostics/import_legacy.py` | Reimports small tables from the original HPC runs, checks available target means and records missing controls/source hashes. Needs original archived JSON files. |
| `diagnostics/source_audit.json` | Base commit, original archive/script fingerprints and retained source dependencies. |
| `diagnostics/results/legacy/*` | Historical tables, provenance, representative plot and result-specific README; no raw data/model arrays. |
| `diagnostics/tests/test_plans.py` | Tests exact frozen plans and reversed converted-row mapping. |
| `diagnostics/tests/test_suite.py` | Tests intervention routing, alignment/leakage checks, reprojection and feature-map math. |
| `diagnostics/tests/test_plots.py` | Runs all three analysis commands on temporary synthetic inputs; synthetic scores are not research results. |
| `diagnostics/VALIDATION.md`, `REVIEW.md` | Historical validation record and current review, including what still needs GPU validation. |
| `src/model/encoder/encoder_depthsplat.py` | Ordinary feature upsampling and Gaussian prediction; routes only primary depth/features to Gaussian heads. |
| `src/model/encoder/primary_support.py` | Validates roles, assigns each primary two supports, excludes self-neighbors and selects primary outputs. |
| `src/model/encoder/unimatch/*` | CNN/monocular/multiview features, candidate-depth matching and **all-view** depth attention on this branch. |
| `src/model/encoder/encoder_depthsplat_reference.py` | Original no-role forward used for baseline equivalence. |
| `src/model/decoder/*`, `src/evaluation/metrics.py` | Gaussian rendering and PSNR/SSIM/LPIPS scoring. |
| `tools/saved_loop_plan.py`, `selection_protocol.py`, `src/dataset/view_sampler/*` | Filename-based plan validation, trajectory/FPS/support selection and original samplers. |
| `tools/compare_first_loop.py`, `plot_saved_selection.py`, `compare_primary_selection.py` | Inherited selection inspection/plotting helpers; these are not the diagnostic render/feature/reprojection analyses above. |
| `tools/test_*.py` | Existing sampler, saved-plan, role-routing and plotting checks. |
| `config/`, `src/main.py`, `scripts/`, `README.md`, `DATASETS.md`, `MODEL_ZOO.md` | Retained upstream model/training/inference configuration and general usage; the controlled diagnostic workflow uses the commands above. |

## 7. Read the diagnostics carefully

- **RGB error maps:** channel-mean absolute errors from saved, quantized PNGs.
  Tabulated PSNR/SSIM/LPIPS use unquantized model tensors.
- **Confidence:** a sharper probability distribution is not proof of correct depth.
  Histograms use shared bins/axes and density normalization.
- **Features:** magnitude is channel RMS, relative change is normalized by the
  baseline map RMS, and cosine compares vector direction. Zero-vector cosines
  are undefined/grey. Display scales clip at the stage-wide 99th percentile;
  the numerical tables are unclipped. These are activation diagnostics, not
  reconstruction errors.
- **Reprojection:** compares projected primary RGB against a target on pixels
  covered by both methods. Coverage is reported separately. Grey means unscored.
  There is no target-depth visibility test; occlusion, sparse sampling and
  viewpoint-dependent appearance limit interpretation as a depth-quality proxy.

## 8. Validation and limits

```bash
python -m unittest discover -s diagnostics/tests -v
python -m unittest discover -s tools -p 'test_*.py' -v
```

The review reconciled all 160 available per-target scores with their 20 scene
means and confirmed the poster-condition mapping. CPU tests and plotting checks
are described in [REVIEW.md](diagnostics/REVIEW.md). The report writer now uses
UTF-8 so arrows work on Windows, and the inherited missing selection-plot helper
has been restored.

Full CUDA inference and the new six-condition equivalence checks remain pending:
this machine lacks CUDA, the full Hydra/model environment, checkpoint and data.
Do not invent values for the unmeasured features-only conditions or infer
general performance from two exploratory scenes.
