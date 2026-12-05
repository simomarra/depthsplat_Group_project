# Poster and results metrics check

Initial poster review: 2026-12-05; initial source/results snapshot: `fe09f82`. The fingerprints below identify the result files checked in this report.

**Result: PASS.** 27 poster quality mean labels compared; 720 per-scene CSV values and 72 aggregate rows checked against the three JSON result files.

## Poster source and method

Source: `DepthSplat_Poster_85x120_No_CVPR_Updated.pptx` (one-slide poster supplied by the user).

SHA-256: `ca685f898d33d575622fbaded1fda26691f24024733f7e0d47c7e2088da75da7`.

The Experimental Evaluation plots are embedded PNGs, not editable PowerPoint tables. Their 27 printed mean labels were visually read from `ppt/media/image7.png` and `ppt/media/image8.png`; both carry the same labels. `poster_reference.json` retains that transcription and the source/chart hashes.

The supplied PPTX and both embedded chart hashes were verified in this run.

Each dataset has ten scenes. PSNR is compared at two decimals; SSIM and LPIPS at three. Means are the unweighted arithmetic mean of the ten per-scene scores. Each scene score was already averaged over ten targets by the inference runner. This is mean per-target PSNR, not PSNR computed from a pooled pixel MSE.

## Quality values

| Dataset | Condition | Metric | Recomputed JSON mean | Poster label | Match |
| --- | --- | --- | ---: | ---: | --- |
| DL3DV | Bounded FPS | psnr | 14.715749846 | 14.72 | Yes |
| DL3DV | Uniform | psnr | 17.349556122 | 17.35 | Yes |
| DL3DV | Uniform + 12 support | psnr | 15.999781713 | 16.00 | Yes |
| DL3DV | Bounded FPS | ssim | 0.460312172 | 0.460 | Yes |
| DL3DV | Uniform | ssim | 0.526688596 | 0.527 | Yes |
| DL3DV | Uniform + 12 support | ssim | 0.516210506 | 0.516 | Yes |
| DL3DV | Bounded FPS | lpips | 0.433888174 | 0.434 | Yes |
| DL3DV | Uniform | lpips | 0.370442764 | 0.370 | Yes |
| DL3DV | Uniform + 12 support | lpips | 0.388590854 | 0.389 | Yes |
| Hypersim | Bounded FPS | psnr | 15.881239896 | 15.88 | Yes |
| Hypersim | Uniform | psnr | 16.379659290 | 16.38 | Yes |
| Hypersim | Uniform + 12 support | psnr | 15.226639047 | 15.23 | Yes |
| Hypersim | Bounded FPS | ssim | 0.552860476 | 0.553 | Yes |
| Hypersim | Uniform | ssim | 0.581373871 | 0.581 | Yes |
| Hypersim | Uniform + 12 support | ssim | 0.554802334 | 0.555 | Yes |
| Hypersim | Bounded FPS | lpips | 0.434233100 | 0.434 | Yes |
| Hypersim | Uniform | lpips | 0.405697810 | 0.406 | Yes |
| Hypersim | Uniform + 12 support | lpips | 0.426001390 | 0.426 | Yes |
| RealEstate10K | Bounded FPS | psnr | 19.335170212 | 19.34 | Yes |
| RealEstate10K | Uniform | psnr | 23.848803482 | 23.85 | Yes |
| RealEstate10K | Uniform + 12 support | psnr | 20.202326670 | 20.20 | Yes |
| RealEstate10K | Bounded FPS | ssim | 0.675265214 | 0.675 | Yes |
| RealEstate10K | Uniform | ssim | 0.855089577 | 0.855 | Yes |
| RealEstate10K | Uniform + 12 support | ssim | 0.767972675 | 0.768 | Yes |
| RealEstate10K | Bounded FPS | lpips | 0.345790748 | 0.346 | Yes |
| RealEstate10K | Uniform | lpips | 0.164305366 | 0.164 | Yes |
| RealEstate10K | Uniform + 12 support | lpips | 0.267916861 | 0.268 | Yes |

## Table consistency and units

- The three JSON files contain 30 unique dataset/scene pairs and 90 scene/condition records.
- The CSV audit covers eight metrics per record (720 values) and mean/minimum/maximum plus counts and units for 72 aggregate rows.
- All three conditions use the same ten target indices and frame keys within each scene. All records report six primaries and 688,128 Gaussians; only support records load twelve secondaries.
- JSON `peak_allocated_bytes` and `peak_reserved_bytes` are bytes. In **both CSVs**, columns retaining those `_bytes` names have already been divided by `1024**3` and contain **GiB**. `dataset_means.csv` labels this correctly in its unit column; `per_scene_metrics.csv` has no unit column. Do not divide CSV memory values a second time.
- Encoder/preprocessing times are seconds per scene; render time is seconds per target. The JSON render total divided by ten is checked too.

## Interpretation and limits

Uniform has the best dataset mean PSNR, SSIM and LPIPS of the three conditions on all datasets. Adding support worsens all three quality means relative to Uniform and increases encoder time and peak allocated memory. This supports the poster's directional findings for these samples; it is not a significance test.

The poster does not print numerical timing or GPU-memory tables, so those CSV values are verified against JSON only. Unlabelled scatter points have no recoverable exact numeric data in the PPTX; their per-scene values are reconciled between CSV and JSON, not decoded pixel by pixel from the chart. The committed results do not include original per-target scoring files, rendered/ground-truth image pairs or complete runtime provenance, so this audit does not independently rescore images or re-run GPU inference. The supplied poster and existing metrics files were not edited.

Bounded input overlap adjustments recorded in the JSON summaries:

- DL3DV: `cd9c981eeb4a9091547af19181b382698e9d9eee0a838c7c9783a8a268af6aee`.
- Hypersim: `ai_021_001`, `ai_041_003`, `ai_006_006`, `ai_013_010`.
- RealEstate10K: none recorded.

## Repeat the check

```bash
python tools/check_results.py
python tools/check_results.py --poster /path/to/DepthSplat_Poster_85x120_No_CVPR_Updated.pptx
```

Only the Python standard library is required. Exit code 0 means the checks passed; exit code 1 means a discrepancy was found. `--report PATH` writes an audit report without changing source tables.

## Result file fingerprints

| File | SHA-256 |
| --- | --- |
| `dl3dv_three_conditions_metrics.json` | `ee49fbdd25bf8422929261d133e32db79f35ca671b681a3b03285b61c1ea42a8` |
| `hypersim_three_conditions_metrics.json` | `d643cea84865d4f8fa20c992c7aa53d6642a5d9c1563973be1a4e35dec8cd58a` |
| `re10k_three_conditions_metrics.json` | `25d6f27f0e0880526df04abd831a85d2f08b8d3c685678960d3f01d9e475d950` |
| `dataset_means.csv` | `75abe20da9d9eda8114f5b24358f45374ac88206f30680ee4bda8efb63729311` |
| `per_scene_metrics.csv` | `03b95d0e3ac243dea8e2751f8fe572001200e3b347003faf4e65325a4e973e52` |
