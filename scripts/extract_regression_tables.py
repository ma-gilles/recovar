#!/usr/bin/env python3
"""Extract quality and performance regression tables from long-test results.

Usage:
    python scripts/extract_regression_tables.py [DIR ...]

Compares current scores against tests/baselines/ and prints markdown tables
suitable for pasting into a PR description.

Each DIR is searched for the outputs of a long-test run: the ``all_scores.json``
files of the metrics tests (under the pytest base directory) and the
``perf__*.json`` records the performance checks write when
``RECOVAR_PERF_RECORD_DIR`` is set. ``scripts/run_tests_parallel.sh`` puts the
first under its runtime root and the second under its results directory, so
pass both. With no DIR, ``<repo>/.tmp`` and ``<repo>/.test_results`` (the
defaults of that script) are searched.
"""

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "tests"))

from helpers.perf_regression import (  # noqa: E402
    _load_multi_hw,
    group_perf_records,
    load_perf_records,
    metric_changes,
)


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _pct_change(baseline, current):
    if baseline == 0:
        return 0.0
    return (current - baseline) / abs(baseline) * 100


def _fmt_change(pct, higher_is_better=True):
    if abs(pct) < 0.01:
        return "0.0%"
    arrow = "↑" if pct > 0 else "↓"
    good = (pct > 0 and higher_is_better) or (pct < 0 and not higher_is_better)
    return f"{pct:+.2f}% {arrow}"


def quality_table(current_scores_path, baseline_scores_path, label):
    """Generate quality comparison table."""
    if not os.path.exists(current_scores_path) or not os.path.exists(baseline_scores_path):
        return f"### {label} Quality — files not found\n"

    cur = _load_json(current_scores_path)
    base = _load_json(baseline_scores_path)

    # Metrics where higher is better
    higher_better = {
        "svd_relative_variance",
        "noise_correlation",
        "mean_fsc",
        "variance_fsc",
        "variance_fourier_fsc",
        "variance_spatial_fsc",
    }
    # Metrics where lower is better
    lower_better = {
        "contrast_abs_error",
        "embedding_squared_error",
        "noise_max_relative_error",
        "noise_mean_relative_error",
        "noise_median_relative_error",
    }

    lines = [f"### {label} Quality"]
    lines.append("| Metric | Baseline | Current | Change | Status |")
    lines.append("|--------|----------|---------|--------|--------|")

    for k in sorted(base.keys()):
        b = base[k]
        c = cur.get(k)
        if not isinstance(b, (int, float)) or not isinstance(c, (int, float)):
            continue
        pct = _pct_change(b, c)

        hib = any(h in k for h in higher_better)
        lib = any(h in k for h in lower_better)

        # Determine if change is better or worse
        if abs(pct) < 0.01:
            direction = "same"
        elif hib:
            direction = "better" if pct > 0 else "worse"
        elif lib:
            direction = "better" if pct < 0 else "worse"
        else:
            direction = f"{pct:+.2f}%"

        if direction == "same":
            change_str = "0.0% (same)"
        elif direction in ("better", "worse"):
            change_str = f"{pct:+.2f}% ({direction})"
        else:
            change_str = direction

        if direction == "worse" and abs(pct) > 5:
            status = "**REGRESSED**"
        else:
            status = "OK"

        lines.append(f"| {k} | {b:.6f} | {c:.6f} | {change_str} | {status} |")

    return "\n".join(lines)


def _current_gpu_name(cur_data):
    """Best-effort GPU name from a current perf record."""
    hw = cur_data.get("hardware") if isinstance(cur_data, dict) else None
    if isinstance(hw, dict) and hw.get("gpu_name"):
        return hw["gpu_name"]
    stages = cur_data.get("stages") if isinstance(cur_data, dict) else None
    if isinstance(stages, dict) and stages.get("gpu_name"):
        return stages["gpu_name"]
    return None


def _select_baseline_record(base, current_gpu_name=None):
    """Pick the baseline matching the current GPU when available."""
    if not isinstance(base, dict):
        return {}
    if "stages" in base:
        return base
    if current_gpu_name and current_gpu_name in base:
        return base[current_gpu_name]
    for preferred in ("NVIDIA H100 80GB HBM3", "NVIDIA A100-SXM4-80GB"):
        if preferred in base:
            return base[preferred]
    for value in base.values():
        if isinstance(value, dict) and "stages" in value:
            return value
    return {}


def perf_table(baseline_perf_path, current_perf_path, label):
    """Generate performance comparison table with actual timings.

    ``current_perf_path`` is the path of a saved perf record, or the record itself.
    """
    if not os.path.exists(baseline_perf_path):
        return f"### {label} Performance — baseline not found\n"

    base = _load_json(baseline_perf_path)

    # Load current perf record (saved by the test)
    cur_data = {}
    cur_stages = {}
    if isinstance(current_perf_path, dict):
        cur_data = current_perf_path
    elif current_perf_path and os.path.exists(current_perf_path):
        cur_data = _load_json(current_perf_path)
    if cur_data:
        # The record may be nested under a GPU key or flat
        if "stages" in cur_data:
            cur_stages = cur_data["stages"]
        else:
            for v in cur_data.values():
                if isinstance(v, dict) and "stages" in v:
                    cur_stages = v["stages"]
                    break

    current_gpu = _current_gpu_name(cur_data)
    hw = _select_baseline_record(base, current_gpu)
    base_stages = hw.get("stages", {})

    lines = [f"### {label} Performance"]
    lines.append("| Stage | Metric | Baseline | Current | Change | Status |")
    lines.append("|-------|--------|----------|---------|--------|--------|")

    for stage_name, b_stage in base_stages.items():
        if not isinstance(b_stage, dict):
            continue
        c_stage = cur_stages.get(stage_name, {})
        if not isinstance(c_stage, dict):
            c_stage = {}
        # The same rule as the warning of the test itself (tests/helpers/perf_regression.py).
        flagged = {c["metric"]: c["regressed"] for c in metric_changes(c_stage, b_stage)}

        for metric, base_key, unit, lower_better, rule_name in [
            ("wall_time", "wall_seconds", "s", True, "wall_time"),
            ("GPU_memory", "peak_gpu_memory_gb", "GB", True, "GPU memory"),
            ("CPU_memory", "peak_cpu_memory_gb", "GB", True, "CPU memory"),
        ]:
            base_val = b_stage.get(base_key)
            cur_val = c_stage.get(base_key)
            if base_val is None:
                continue

            if cur_val is not None:
                pct = _pct_change(base_val, cur_val)
                if abs(pct) < 0.01:
                    change_str = "0.0% (same)"
                elif lower_better:
                    direction = "better" if pct < 0 else "worse"
                    change_str = f"{pct:+.1f}% ({direction})"
                else:
                    change_str = f"{pct:+.1f}%"
                status = "**REGRESSED**" if flagged.get(rule_name) else "OK"
                lines.append(
                    f"| {stage_name} | {metric} | {base_val:.1f}{unit} | {cur_val:.1f}{unit} | {change_str} | {status} |"
                )
            else:
                lines.append(f"| {stage_name} | {metric} | {base_val:.1f}{unit} | — | — | — |")

    return "\n".join(lines)


_METRICS_TEST_LABELS = {
    "run_test_all_metrics/long_generated/perf_baseline_spa.json": "SPA",
    "run_test_all_metrics/long_generated/perf_baseline_cryo_et.json": "Cryo-ET",
}


def _latest_stages(records):
    """One record from the records of one baseline and GPU: each stage from the latest run holding it."""
    merged = {}
    for record in records:
        merged.update({k: v for k, v in record.get("stages", {}).items() if isinstance(v, dict)})
    return {**records[-1], "stages": merged}


def other_perf_table(current_by_baseline, baselines_root, gpu_name):
    """One row per stage for the performance checks that have no table of their own."""
    lines = [f"### Other long tests: performance ({gpu_name})"]
    lines.append("| Test | Stage | Wall time | GPU memory | CPU memory | Status |")
    lines.append("|------|-------|-----------|------------|------------|--------|")
    for baseline_rel, current in sorted(current_by_baseline.items()):
        base_stages = _load_multi_hw(str(Path(baselines_root) / baseline_rel)).get(gpu_name, {}).get("stages", {})
        test = baseline_rel.removesuffix(".json").replace("perf_baseline_", "").replace("/perf_baseline", "")
        for stage_name, c_stage in current["stages"].items():
            b_stage = base_stages.get(stage_name)
            if not isinstance(b_stage, dict):
                cells = [f"{c_stage.get(k, 0):.1f}{u}" for k, u in _STAGE_CELLS]
                lines.append(f"| {test} | {stage_name} | {' | '.join(cells)} | no baseline |")
                continue
            changes = {c["unit"] + c["metric"]: c for c in metric_changes(c_stage, b_stage)}
            cells = []
            regressed = False
            for c in changes.values():
                cell = f"{c['baseline']:.1f} → {c['current']:.1f}{c['unit']}"
                if c["change"] is not None and abs(c["change"]) >= 0.0005:
                    cell += f" ({c['change'] * 100:+.1f}%)"
                cells.append(cell)
                regressed = regressed or c["regressed"]
            status = "**REGRESSED**" if regressed else "OK"
            lines.append(f"| {test} | {stage_name} | {' | '.join(cells)} | {status} |")
    return "\n".join(lines)


_STAGE_CELLS = [("wall_seconds", "s"), ("peak_gpu_memory_gb", "GB"), ("peak_cpu_memory_gb", "GB")]


def _find(search_dirs, patterns):
    """Files under the search directories matching a pattern, oldest first.

    The shallow patterns come first: a recursive search of a pytest base directory is slow.
    """
    found = []
    for base in search_dirs:
        for pattern in patterns:
            matches = list(Path(base).glob(pattern))
            if matches:
                found.extend(matches)
                break
    return sorted(found, key=lambda p: p.stat().st_mtime)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dirs", nargs="*", type=Path, help="directories holding the outputs of a long-test run")
    args = parser.parse_args(argv)

    repo_root = _REPO_ROOT
    baselines = repo_root / "tests" / "baselines"
    search_dirs = args.dirs or [repo_root / ".tmp", repo_root / ".test_results"]

    # Quality tables from all_scores.json
    spa_tail = "test_run_test_all_metrics_regr*/current/test_dataset/metrics_plot/all_scores.json"
    et_tail = "test_run_test_all_metrics_cryo*/current_cryo_et/test_dataset/metrics_plot/all_scores.json"
    spa_scores = _find(search_dirs, [f"*/pytest/{spa_tail}", f"**/{spa_tail}"])
    et_scores = _find(search_dirs, [f"*/pytest/{et_tail}", f"**/{et_tail}"])
    spa_baseline = baselines / "run_test_all_metrics" / "long_generated" / "all_scores.json"
    et_baseline = baselines / "run_test_all_metrics" / "long_generated" / "all_scores_cryo_et.json"

    print("## Regression Tables\n")

    if spa_scores:
        print(quality_table(str(spa_scores[-1]), str(spa_baseline), "SPA"))
        print()

    if et_scores:
        print(quality_table(str(et_scores[-1]), str(et_baseline), "Cryo-ET"))
        print()

    # Perf tables from the records of the performance checks, one current record per baseline and GPU.
    grouped = group_perf_records(load_perf_records(search_dirs))
    gpu_names = sorted({gpu for by_gpu in grouped.values() for gpu in by_gpu})
    if not gpu_names:
        # Runs made before the records existed: the metrics tests saved their own record.
        for label, rel, name in [
            ("SPA", "perf_baseline_spa.json", "current_perf_record_spa.json"),
            ("Cryo-ET", "perf_baseline_cryo_et.json", "current_perf_record_cryo_et.json"),
        ]:
            saved = _find(search_dirs, [f"*/pytest/*/*/{name}", f"**/{name}"])
            base_path = baselines / "run_test_all_metrics" / "long_generated" / rel
            print(perf_table(str(base_path), str(saved[-1]) if saved else None, label))
            print()
        return

    for gpu_name in gpu_names:
        suffix = f" ({gpu_name})" if len(gpu_names) > 1 else ""
        current = {rel: _latest_stages(by_gpu[gpu_name]) for rel, by_gpu in grouped.items() if gpu_name in by_gpu}
        for rel, label in _METRICS_TEST_LABELS.items():
            if rel in current:
                print(perf_table(str(baselines / rel), current.pop(rel), label + suffix))
                print()
        if current:
            print(other_perf_table(current, baselines, gpu_name))
            print()


if __name__ == "__main__":
    main()
