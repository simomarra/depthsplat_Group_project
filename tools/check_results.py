"""Check the committed ten-scene focused diagnostic summaries (standard library only).

This verifies saved aggregate tables and frozen scene selections. It cannot
recompute image metrics without the original rendered images and targets.
"""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = {
    "uniform_primaries": ("baseline_internal", "baseline"),
    "secondary_depth_confidence": ("secondary_depth_confidence", "secondary_depth_confidence"),
    "secondary_features_only": ("secondary_features_only", "secondary_features_only"),
}
METRICS = {"psnr_db": "psnr", "ssim": "ssim", "lpips": "lpips"}
GAUSSIANS = 6 * 256 * 448


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(value, label):
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}: expected a number") from error
    require(math.isfinite(result), f"{label}: expected a finite number")
    return result


def check(results_dir, selection_dir):
    results = json.loads((results_dir / "all_scenes_metrics.json").read_text())
    frozen = json.loads((selection_dir / "all_scenes_metrics.json").read_text())
    require(isinstance(results, list) and len(results) == 10,
            "Expected ten focused scene summaries")
    require(isinstance(frozen, list) and len(frozen) == 10,
            "Expected ten source scene summaries")
    scene_ids = [row["scene"] for row in results]
    require(len(set(scene_ids)) == 10, "Duplicate focused scene ID")
    require(set(scene_ids) == {row["scene"] for row in frozen},
            "Focused scenes differ from the frozen source")

    samples = {condition: {metric: [] for metric in METRICS}
               for condition in CONDITIONS}
    for row in results:
        scene = row["scene"]
        require(set(row) == {"scene", *[keys[0] for keys in CONDITIONS.values()]},
                f"{scene}: unexpected or missing conditions")
        selection = json.loads((selection_dir / scene / "selection.json").read_text())
        require(selection["scene"] == scene, f"{scene}: selection belongs to another scene")
        method = selection["methods"]["trajectory"]
        primaries = method["primary"]
        supports = [index for pair in method["secondary"] for index in pair]
        targets = selection["target_indices"]
        require(len(primaries) == 6 and len(method["secondary"]) == 6 and
                all(len(pair) == 2 for pair in method["secondary"]) and
                len(supports) == 12 and len(targets) == 10 and
                len(set(primaries + supports + targets)) == 28,
                f"{scene}: expected disjoint 6 primary, 12 secondary, 10 target views")
        for condition, (key, saved_name) in CONDITIONS.items():
            value = row[key]
            require(value["scene"] == scene and value["condition"] == saved_name and
                    value["method"] == "trajectory" and value["targets"] == 10 and
                    value["gaussian_count"] == GAUSSIANS,
                    f"{scene}/{key}: incorrect condition or run metadata")
            for column, source_key in METRICS.items():
                samples[condition][column].append(
                    number(value[source_key], f"{scene}/{key}/{source_key}"))

    with (results_dir / "condition_means.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    require(len(rows) == 3 and {row["condition"] for row in rows} == set(CONDITIONS),
            "Expected exactly three distinct condition mean rows")
    for row in rows:
        condition = row["condition"]
        require(int(row["scenes"]) == 10, f"{condition}: expected ten scenes")
        for column in METRICS:
            mean = fmean(samples[condition][column])
            recorded = number(row[column], f"{condition}/{column}")
            require(abs(recorded - mean) <= 0.000000500001,
                    f"{condition}/{column}: CSV {recorded} differs from mean {mean}")
    return len(scene_ids), len(scene_ids) * len(CONDITIONS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--selection-dir", type=Path,
                        default=ROOT / "reproducibility/dl3dv_focused_frozen_uniform")
    args = parser.parse_args()
    try:
        scenes, rows = check(args.results_dir, args.selection_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAIL: {error}")
        return 1
    print(f"PASS: {scenes} frozen scenes; {rows} condition summaries; three CSV means verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
