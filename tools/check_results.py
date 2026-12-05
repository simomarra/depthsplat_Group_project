"""Reconcile committed result tables and the inspected poster mean labels.

Uses Python's standard library only; does not run inference or modify inputs.
Run python tools/check_results.py --help for optional report/poster arguments.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    'DL3DV': 'dl3dv_three_conditions_metrics.json',
    'Hypersim': 'hypersim_three_conditions_metrics.json',
    'RealEstate10K': 're10k_three_conditions_metrics.json',
}
CONDITIONS = {
    'Bounded FPS': 'boundedv2_primary_only',
    'Uniform': 'uniform_primary_only',
    'Uniform + 12 support': 'uniform_support',
}
METRICS = {
    'psnr': 'dB', 'ssim': '', 'lpips': '',
    'encoder_seconds': 's / scene',
    'render_seconds_per_target': 's / target',
    'preprocess_and_transfer_seconds': 's / scene',
    'peak_allocated_bytes': 'GiB', 'peak_reserved_bytes': 'GiB',
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as source:
        return list(csv.DictReader(source))


def audit(results, poster=None):
    errors = []
    counts = {'scene_conditions': 0, 'per_scene_values': 0,
              'aggregate_rows': 0, 'poster_labels': 0}

    def check(ok, message):
        if not ok:
            errors.append(message)

    def equal(value, expected, label):
        try:
            check(math.isfinite(float(value)) and math.isclose(
                float(value), expected, rel_tol=1e-12, abs_tol=1e-12),
                f'{label}: got {value}, expected {expected:.16g}')
        except (ValueError, TypeError):
            errors.append(f'{label}: invalid numeric value {value!r}')

    reference = json.loads((results / 'poster_reference.json').read_text(encoding='utf-8'))
    per_scene = read_csv(results / 'per_scene_metrics.csv')
    means = read_csv(results / 'dataset_means.csv')
    scene_lookup = {}
    mean_lookup = {}
    for row in per_scene:
        key = row['dataset'], row['scene'], row['condition']
        check(key not in scene_lookup, f'Duplicate per-scene row: {key}')
        scene_lookup[key] = row
    for row in means:
        key = row['dataset'], row['condition'], row['metric']
        check(key not in mean_lookup, f'Duplicate aggregate row: {key}')
        mean_lookup[key] = row
    check(len(per_scene) == 90, f'Expected 90 per-scene CSV rows, got {len(per_scene)}')
    check(len(means) == 72, f'Expected 72 aggregate CSV rows, got {len(means)}')

    samples = {}
    source_files = {}
    adjustments = {}
    expected_scene_keys = set()
    expected_mean_keys = set()
    for dataset, filename in DATASETS.items():
        source_files[filename] = sha256(results / filename)
        scenes = json.loads((results / filename).read_text(encoding='utf-8'))
        check(len(scenes) == 10, f'{dataset}: expected 10 scenes, got {len(scenes)}')
        scene_ids = [scene['scene'] for scene in scenes]
        check(len(set(scene_ids)) == len(scene_ids), f'{dataset}: repeated scene IDs')
        adjustments[dataset] = [scene['scene'] for scene in scenes
                                if scene.get('bounded_context_adjustment', 'none') != 'none']
        for scene in scenes:
            target_keys = None
            target_indices = None
            for label, condition in CONDITIONS.items():
                value = scene[condition]
                key = dataset, scene['scene'], label
                expected_scene_keys.add(key)
                counts['scene_conditions'] += 1
                check(value['condition'] == condition, f'{key}: incorrect condition field')
                check(value['primary_count'] == 6, f'{key}: expected six primaries')
                check(value['secondary_count'] == (12 if condition == 'uniform_support' else 0),
                      f'{key}: incorrect support count')
                check(value['gaussian_count'] == 688128, f'{key}: expected 6 x 256 x 448 Gaussians')
                indices, keys = value['target_indices'], value['target_frame_keys']
                check(len(indices) == len(set(indices)) == 10, f'{key}: targets must be ten unique rows')
                check(len(keys) == len(set(keys)) == 10, f'{key}: target frame keys must be ten unique values')
                if target_keys is None:
                    target_keys, target_indices = keys, indices
                else:
                    check(keys == target_keys, f'{key}: target frame keys differ between conditions')
                    # Hypersim bounded loading can append rows. Frame keys are
                    # the authoritative cross-run identity, with indices checked too.
                    check(indices == target_indices, f'{key}: target indices differ between conditions')
                equal(value['render_seconds_per_target'], value['render_seconds'] / 10,
                      f'{key}: render time / target')
                table_row = scene_lookup.get(key)
                check(table_row is not None, f'Missing per-scene CSV row: {key}')
                for metric in METRICS:
                    raw = value[metric]
                    check(type(raw) in (float, int) and math.isfinite(raw),
                          f'{key}: nonfinite/non-numeric {metric}')
                    scaled = raw / 1024**3 if metric.endswith('_bytes') else raw
                    samples.setdefault((dataset, label, metric), []).append(scaled)
                    if table_row is not None:
                        equal(table_row[metric], scaled, f'{key}: CSV {metric}')
                        counts['per_scene_values'] += 1
        for label in CONDITIONS:
            for metric, unit in METRICS.items():
                key = dataset, label, metric
                expected_mean_keys.add(key)
                row = mean_lookup.get(key)
                check(row is not None, f'Missing aggregate row: {key}')
                values = samples[key]
                if row is not None:
                    check(row['unit'] == unit, f'{key}: incorrect unit {row["unit"]!r}')
                    equal(row['scenes'], len(values), f'{key}: scene count')
                    for column, expected in (('mean', statistics.fmean(values)),
                                             ('minimum', min(values)), ('maximum', max(values))):
                        equal(row[column], expected, f'{key}: {column}')
                    counts['aggregate_rows'] += 1
    check(set(scene_lookup) == expected_scene_keys, 'Unexpected or missing per-scene dataset/scene/condition keys')
    check(set(mean_lookup) == expected_mean_keys, 'Unexpected or missing aggregate dataset/condition/metric keys')

    comparison = []
    for dataset, metrics in reference['means'].items():
        for metric, labels in metrics.items():
            precision = reference['precision'][metric]
            for condition, shown in zip(reference['condition_order'], labels):
                computed = statistics.fmean(samples[dataset, condition, metric])
                rounded = f'{computed:.{precision}f}'
                check(rounded == shown, f'Poster {dataset}/{condition}/{metric}: {shown}, recomputed {rounded}')
                comparison.append((dataset, condition, metric, computed, shown, rounded == shown))
                counts['poster_labels'] += 1
    check(counts['poster_labels'] == 27, 'Poster reference must contain all 27 quality mean labels')
    if poster is not None:
        check(sha256(poster) == reference['source_sha256'], 'Poster file SHA-256 differs from inspected reference')
        with zipfile.ZipFile(poster) as archive:
            for member, expected in reference['chart_members'].items():
                check(hashlib.sha256(archive.read(member)).hexdigest() == expected,
                      f'Poster embedded chart differs: {member}')
    for filename in ('dataset_means.csv', 'per_scene_metrics.csv'):
        source_files[filename] = sha256(results / filename)
    return errors, counts, comparison, source_files, adjustments, reference


def report(path, result, poster_checked):
    errors, counts, comparison, hashes, adjustments, reference = result
    lines = [
        '# Poster and results metrics check', '',
        'Initial poster review: 2026-12-05; initial source/results snapshot: `fe09f82`. '
        'The fingerprints below identify the result files checked in this report.', '',
        f'**Result: {"PASS" if not errors else "FAIL"}.** '
        f'{counts["poster_labels"]} poster quality mean labels compared; '
        f'{counts["per_scene_values"]} per-scene CSV values and '
        f'{counts["aggregate_rows"]} aggregate rows checked against the three JSON result files.', '',
        '## Poster source and method', '',
        f'Source: `{reference["source_file"]}` (one-slide poster supplied by the user).', '',
        f'SHA-256: `{reference["source_sha256"]}`.', '',
        'The Experimental Evaluation plots are embedded PNGs, not editable PowerPoint tables. '
        'Their 27 printed mean labels were visually read from `ppt/media/image7.png` and '
        '`ppt/media/image8.png`; both carry the same labels. '
        '`poster_reference.json` retains that transcription and the source/chart hashes.', '',
        ('The supplied PPTX and both embedded chart hashes were verified in this run.' if poster_checked else
         'This run used the retained poster transcription; pass `--poster PATH` to verify the original PPTX hashes.'), '',
        'Each dataset has ten scenes. PSNR is compared at two decimals; SSIM and LPIPS at three. '
        'Means are the unweighted arithmetic mean of the ten per-scene scores. '
        'Each scene score was already averaged over ten targets by the inference runner. '
        'This is mean per-target PSNR, not PSNR computed from a pooled pixel MSE.', '',
        '## Quality values', '',
        '| Dataset | Condition | Metric | Recomputed JSON mean | Poster label | Match |',
        '| --- | --- | --- | ---: | ---: | --- |',
    ]
    for dataset, condition, metric, computed, shown, ok in comparison:
        lines.append(f'| {dataset} | {condition} | {metric} | {computed:.9f} | {shown} | {"Yes" if ok else "NO"} |')
    lines += ['', '## Table consistency and units', '',
              '- The three JSON files contain 30 unique dataset/scene pairs and 90 scene/condition records.',
              '- The CSV audit covers eight metrics per record (720 values) and mean/minimum/maximum plus counts and units for 72 aggregate rows.',
              '- All three conditions use the same ten target indices and frame keys within each scene. All records report six primaries and 688,128 Gaussians; only support records load twelve secondaries.',
              '- JSON `peak_allocated_bytes` and `peak_reserved_bytes` are bytes. In **both CSVs**, columns retaining those `_bytes` names have already been divided by `1024**3` and contain **GiB**. `dataset_means.csv` labels this correctly in its unit column; `per_scene_metrics.csv` has no unit column. Do not divide CSV memory values a second time.',
              '- Encoder/preprocessing times are seconds per scene; render time is seconds per target. The JSON render total divided by ten is checked too.', '',
              '## Interpretation and limits', '',
              'Uniform has the best dataset mean PSNR, SSIM and LPIPS of the three conditions on all datasets. '
              'Adding support worsens all three quality means relative to Uniform and increases encoder time and peak allocated memory. '
              'This supports the poster\'s directional findings for these samples; it is not a significance test.', '',
              'The poster does not print numerical timing or GPU-memory tables, so those CSV values are verified against JSON only. '
              'Unlabelled scatter points have no recoverable exact numeric data in the PPTX; their per-scene values are reconciled between CSV and JSON, not decoded pixel by pixel from the chart. '
              'The committed results do not include original per-target scoring files, rendered/ground-truth image pairs or complete runtime provenance, so this audit does not independently rescore images or re-run GPU inference. '
              'The supplied poster and existing metrics files were not edited.', '',
              'Bounded input overlap adjustments recorded in the JSON summaries:', '']
    for dataset, scenes in adjustments.items():
        lines.append(f'- {dataset}: ' + (', '.join(f'`{scene}`' for scene in scenes) if scenes else 'none recorded') + '.')
    lines += ['', '## Repeat the check', '', '```bash',
              'python tools/check_results.py',
              'python tools/check_results.py --poster /path/to/DepthSplat_Poster_85x120_No_CVPR_Updated.pptx',
              '```', '', 'Only the Python standard library is required. Exit code 0 means the checks passed; '
              'exit code 1 means a discrepancy was found. `--report PATH` writes an audit report without changing source tables.', '',
              '## Result file fingerprints', '', '| File | SHA-256 |', '| --- | --- |']
    lines += [f'| `{name}` | `{digest}` |' for name, digest in hashes.items()]
    if errors:
        lines += ['', '## Discrepancies', ''] + ['- ' + error for error in errors]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    parser.add_argument('--poster', type=Path, help='Optional original PPTX for exact source/chart hash verification')
    parser.add_argument('--report', type=Path, help='Optional Markdown report destination')
    args = parser.parse_args()
    try:
        result = audit(args.results_dir, args.poster)
        if args.report:
            report(args.report, result, args.poster is not None)
    except (OSError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as error:
        print(f'FAIL: invalid/missing audit input: {error}')
        return 1
    errors, counts = result[:2]
    for error in errors:
        print('FAIL:', error)
    print(('FAIL' if errors else 'PASS'), json.dumps(counts))
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
