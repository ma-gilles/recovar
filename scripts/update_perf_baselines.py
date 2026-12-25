#!/usr/bin/env python3
"""Rewrite the performance baselines from the records of several test runs.

Usage:
    python scripts/update_perf_baselines.py [--min-runs N] [--dry-run] RECORD_DIR [RECORD_DIR ...]

A long-test run with ``RECOVAR_PERF_RECORD_DIR`` set (``scripts/run_tests_parallel.sh`` sets it)
writes one record per performance check. This script groups the records by baseline file and GPU
model and writes, for each stage, the median over the runs. Entries of other GPU models are kept.
A baseline is rewritten only if every one of its stages has at least ``--min-runs`` runs (3 by
default): one run is not a baseline, because the same code varies by 10-20% from node to node.

Stages that the old entry holds and no record has are dropped, and listed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "tests"))

from helpers.perf_regression import (  # noqa: E402
    _load_multi_hw,
    group_perf_records,
    load_perf_records,
    median_perf_record,
)


def plan_updates(records: list[dict], baseline_root: Path, min_runs: int) -> tuple[list[dict], list[str]]:
    """Return the entries to write and the reasons for the ones left alone."""
    updates = []
    skipped = []
    for baseline_rel, by_gpu in sorted(group_perf_records(records).items()):
        path = baseline_root / baseline_rel
        existing = _load_multi_hw(str(path))
        for gpu_name, gpu_records in sorted(by_gpu.items()):
            entry = median_perf_record(gpu_records)
            few = {name: s["n_runs"] for name, s in entry["stages"].items() if s["n_runs"] < min_runs}
            if few:
                skipped.append(f"{baseline_rel} [{gpu_name}]: fewer than {min_runs} runs for {few}")
                continue
            old_stages = existing.get(gpu_name, {}).get("stages", {})
            dropped = sorted(k for k, v in old_stages.items() if isinstance(v, dict) and k not in entry["stages"])
            updates.append(
                {
                    "path": path,
                    "baseline": baseline_rel,
                    "gpu_name": gpu_name,
                    "entry": entry,
                    "old_stages": old_stages,
                    "dropped": dropped,
                }
            )
    return updates, skipped


def describe(update: dict) -> list[str]:
    lines = [f"{update['baseline']} [{update['gpu_name']}]"]
    for name, stage in update["entry"]["stages"].items():
        old = update["old_stages"].get(name, {})
        old_wall = f"{old['wall_seconds']:.1f}s" if isinstance(old, dict) and "wall_seconds" in old else "none"
        lines.append(
            f"    {name:36s} wall {old_wall:>9s} -> {stage['wall_seconds']:8.1f}s "
            f"(runs {stage['n_runs']}, {stage['wall_seconds_min']:.1f}-{stage['wall_seconds_max']:.1f}s)  "
            f"gpu {stage['peak_gpu_memory_gb']:5.1f}GB  cpu {stage['peak_cpu_memory_gb']:5.1f}GB"
        )
    for name in update["dropped"]:
        lines.append(f"    {name:36s} dropped: no record holds this stage")
    return lines


def write_updates(updates: list[dict]) -> None:
    by_path: dict = {}
    for update in updates:
        by_path.setdefault(update["path"], []).append(update)
    for path, path_updates in by_path.items():
        data = _load_multi_hw(str(path))
        for update in path_updates:
            data[update["gpu_name"]] = update["entry"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
            f.write("\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("record_dirs", nargs="+", type=Path, help="directories holding perf__*.json records")
    parser.add_argument("--min-runs", type=int, default=3, help="runs each stage needs (default 3)")
    parser.add_argument("--dry-run", action="store_true", help="print what would change, write nothing")
    parser.add_argument(
        "--baseline-root", type=Path, default=_REPO_ROOT / "tests" / "baselines", help=argparse.SUPPRESS
    )
    args = parser.parse_args(argv)

    records = load_perf_records(args.record_dirs)
    if not records:
        print(f"No perf__*.json records under {[str(d) for d in args.record_dirs]}", file=sys.stderr)
        return 1
    updates, skipped = plan_updates(records, args.baseline_root, args.min_runs)
    for update in updates:
        print("\n".join(describe(update)))
    for reason in skipped:
        print(f"NOT UPDATED  {reason}")
    if not args.dry_run:
        write_updates(updates)
        print(f"Wrote {len(updates)} baseline entries from {len(records)} records.")
    return 1 if skipped else 0


if __name__ == "__main__":
    sys.exit(main())
