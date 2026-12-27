"""Performance baseline tracking for long/isolated tests.

Saves timing, GPU memory, hardware info, and code version to separate
perf baseline files.  Tests WARN (not fail) on performance regressions.

The measuring itself (``perf_snapshot``, ``stage_perf``, ``run_tracked_subprocess``) is in
``recovar/perf_tracking.py``, which says what each number means; this module holds the
records, the baselines and the comparison.

Quality baselines (all_scores*.json) are from OLD code and never auto-updated.
Perf baselines (perf_baseline*.json) are from NEW code and can be regenerated.
"""

import json
import logging
import os
import platform
import re
import subprocess
import time
import warnings
from pathlib import Path

from recovar.perf_tracking import perf_snapshot, run_tracked_subprocess, stage_perf  # noqa: F401

logger = logging.getLogger(__name__)

# Regression thresholds — warn if exceeded (same GPU model assumed). They come from eighteen runs
# of the long suite on unchanged code (2026-12-25 to 12-26, nine per GPU model):
# - Memory peaks repeat within 0.1% on the GPU and within 5% on the host.
# - Wall time of a stage longer than 30 s repeats within 10% on a quiet node; shorter stages vary
#   by more. A100 nodes stayed inside 10% and 30 s in every run. H100 nodes were 15 to 32% slower
#   on several stages at once in three of nine runs (two on della-h19g2, one with two of these
#   jobs on one node), so a wall-time warning on an H100 that covers many stages calls for a
#   rerun before it is believed.
WALL_TIME_TOL = 0.15  # 15% slower
GPU_MEMORY_TOL = 0.10  # 10% more GPU memory
CPU_MEMORY_TOL = 0.10  # 10% more CPU memory
WALL_TIME_MIN_DELTA_S = 30.0  # and at least this many seconds slower

# Directory that receives one JSON file per performance check (see ``write_perf_record``).
PERF_RECORD_DIR_ENV = "RECOVAR_PERF_RECORD_DIR"
_BASELINE_ROOT = Path(__file__).resolve().parents[1] / "baselines"


def get_code_version():
    """Return git commit hash and dirty flag."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], stderr=subprocess.DEVNULL) != 0
        return f"{commit}{'*' if dirty else ''}"
    except Exception:
        return "unknown"


def get_package_versions():
    """Return versions of key packages."""
    versions = {}
    for pkg in ("jax", "jaxlib", "numpy", "scipy", "sklearn"):
        try:
            mod = __import__(pkg)
            versions[pkg] = mod.__version__
        except ImportError:
            versions[pkg] = "not installed"
    return versions


def get_gpu_name():
    """Return GPU device name."""
    try:
        import jax

        devs = jax.devices("gpu")
        if devs:
            return str(devs[0].device_kind)
    except Exception:
        pass
    return "cpu"


def get_hardware_info():
    """Return hardware description."""
    return {
        "gpu_name": get_gpu_name(),
        "cpu": platform.processor() or platform.machine(),
        "hostname": platform.node(),
    }


def build_perf_record(stages: dict) -> dict:
    """Build a complete perf record with metadata.

    Parameters
    ----------
    stages : dict
        Mapping of stage_name → stage_perf dict (from ``stage_perf()``).

    Returns
    -------
    dict with keys: hardware, code_version, package_versions, stages.
    """
    return {
        "hardware": get_hardware_info(),
        "code_version": get_code_version(),
        "package_versions": get_package_versions(),
        "stages": stages,
    }


def save_perf_baseline(perf_record: dict, path: str):
    """Save perf record to multi-hardware JSON file.

    The file is a dict keyed by gpu_name.  Existing entries for other
    hardware are preserved.  The entry of the current hardware is replaced,
    except that stages it holds and this record does not are kept: several
    tests can share one file, each writing its own stage.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    gpu_name = perf_record.get("hardware", {}).get("gpu_name", "unknown")

    # Load existing multi-hardware file (or migrate old single-record format)
    existing = _load_multi_hw(path)
    kept_stages = existing.get(gpu_name, {}).get("stages", {})
    existing[gpu_name] = {**perf_record, "stages": {**kept_stages, **perf_record.get("stages", {})}}

    with open(path, "w") as f:
        json.dump(existing, f, indent=2, default=str)
    logger.info("Perf baseline saved for %s to %s", gpu_name, path)


def _load_multi_hw(path: str) -> dict:
    """Load a multi-hardware baseline file.

    Handles three cases:
      1. File does not exist → empty dict.
      2. Old single-record format (has "hardware" key at top level) →
         migrate to ``{gpu_name: record}`` on the fly.
      3. Already multi-hardware → return as-is.
    """
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        data = json.load(f)
    # Old format: top-level dict has a "hardware" key
    if "hardware" in data:
        gpu_name = data["hardware"].get("gpu_name", "unknown")
        return {gpu_name: data}
    return data


def load_perf_baseline(path: str, gpu_name: str | None = None) -> dict | None:
    """Load perf baseline for a specific GPU, return None if not found.

    Parameters
    ----------
    path : str
        Path to the baseline JSON file.
    gpu_name : str or None
        GPU to look up.  If None, uses the current GPU.
    """
    if gpu_name is None:
        gpu_name = get_gpu_name()
    multi = _load_multi_hw(path)
    return multi.get(gpu_name)


def metric_changes(
    cur_stage: dict,
    bl_stage: dict,
    wall_tol: float = WALL_TIME_TOL,
    gpu_tol: float = GPU_MEMORY_TOL,
    cpu_tol: float = CPU_MEMORY_TOL,
) -> list[dict]:
    """Compare one stage with its baseline, metric by metric.

    Returns one dict per metric the baseline holds: ``metric`` (``wall_time``, ``GPU memory`` or
    ``CPU memory``), ``unit``, ``baseline``, ``current`` (None if this run has no value),
    ``change`` (relative, None if not comparable) and ``regressed``.

    A metric is flagged when it grew by more than its tolerance. Wall time must also have grown by
    more than ``WALL_TIME_MIN_DELTA_S`` seconds, because a stage of a few seconds varies by more
    than the relative tolerance from run to run. Memory is compared only when the baseline is
    large enough to mean something (0.1 GB on the GPU, 0.5 GB on the CPU).
    """
    specs = [
        ("wall_time", "wall_seconds", "s", wall_tol, 0.0, WALL_TIME_MIN_DELTA_S),
        ("GPU memory", "peak_gpu_memory_gb", "GB", gpu_tol, 0.1, 0.0),
        ("CPU memory", "peak_cpu_memory_gb", "GB", cpu_tol, 0.5, 0.0),
    ]
    changes = []
    for metric, key, unit, tol, min_baseline, min_delta in specs:
        baseline = bl_stage.get(key)
        if baseline is None:
            continue
        current = cur_stage.get(key)
        change = None
        regressed = False
        if current is not None and baseline > 0:
            change = (current - baseline) / baseline
            regressed = baseline > min_baseline and change > tol and (current - baseline) > min_delta
        changes.append(
            {
                "metric": metric,
                "unit": unit,
                "tolerance": tol,
                "baseline": baseline,
                "current": current,
                "change": change,
                "regressed": regressed,
            }
        )
    return changes


def compare_perf(
    current: dict,
    baseline: dict,
    wall_tol: float = WALL_TIME_TOL,
    gpu_tol: float = GPU_MEMORY_TOL,
    cpu_tol: float = CPU_MEMORY_TOL,
) -> list[str]:
    """Compare current perf against baseline, return list of warnings.

    Only compares if hardware matches (same GPU).  Returns empty list if
    no regressions detected.  The rule is in ``metric_changes``.
    """
    warns = []

    cur_stages = current.get("stages", {})
    bl_stages = baseline.get("stages", {})

    for stage_name in sorted(set(cur_stages) & set(bl_stages)):
        cur_s = cur_stages[stage_name]
        bl_s = bl_stages[stage_name]

        # Skip non-dict entries (e.g. "gpu_name": "NVIDIA A100...")
        if not isinstance(cur_s, dict) or not isinstance(bl_s, dict):
            continue

        for c in metric_changes(cur_s, bl_s, wall_tol, gpu_tol, cpu_tol):
            if c["regressed"]:
                warns.append(
                    f"{stage_name}: {c['metric']} {c['current']:.1f}{c['unit']} vs {c['baseline']:.1f}{c['unit']} "
                    f"(+{c['change'] * 100:.0f}%, threshold {c['tolerance'] * 100:.0f}%)"
                )

    return warns


def write_perf_record(current: dict, baseline_path: str, test_name: str = "") -> str | None:
    """Write this run's record under ``$RECOVAR_PERF_RECORD_DIR``, if that is set.

    One file per performance check. ``scripts/extract_regression_tables.py`` tabulates these files
    against the baselines, and ``scripts/update_perf_baselines.py`` turns the records of several
    runs into new baselines. Returns the path written, or None.
    """
    record_dir = os.environ.get(PERF_RECORD_DIR_ENV)
    if not record_dir:
        return None
    baseline = Path(baseline_path).resolve()
    try:
        baseline_rel = baseline.relative_to(_BASELINE_ROOT).as_posix()
    except ValueError:
        baseline_rel = baseline.name
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{baseline_rel.removesuffix('.json')}__{test_name}")
    os.makedirs(record_dir, exist_ok=True)
    path = os.path.join(record_dir, f"perf__{slug}__{os.getpid()}_{time.time_ns()}.json")
    with open(path, "w") as f:
        json.dump({"baseline": baseline_rel, "test_name": test_name, "record": current}, f, indent=2, default=str)
    return path


def check_perf_regression(current: dict, baseline_path: str, test_name: str = ""):
    """Compare perf against committed baseline and warn on regression.

    Set PERF_OVERWRITE_BASELINE=1 to explicitly write a baseline.
    """
    cur_gpu = current.get("hardware", {}).get("gpu_name", "unknown")
    write_perf_record(current, baseline_path, test_name)

    overwrite = os.environ.get("PERF_OVERWRITE_BASELINE")
    if overwrite:
        save_perf_baseline(current, baseline_path)
        logger.info("Wrote perf baseline: %s", baseline_path)
        return

    baseline = load_perf_baseline(baseline_path, gpu_name=cur_gpu)

    # Always print current perf for visibility
    cur_stages = current.get("stages", {})
    lines = [f"\n  Perf: {test_name} ({cur_gpu})"]
    for k, v in cur_stages.items():
        if isinstance(v, dict):
            lines.append(
                f"    {k:30s} wall={v.get('wall_seconds', 0):7.0f}s  "
                f"gpu={v.get('peak_gpu_memory_gb', 0):5.1f}GB  "
                f"cpu={v.get('peak_cpu_memory_gb', 0):5.1f}GB"
            )
    print("\n".join(lines))

    if baseline is None:
        print(f"  No baseline for {cur_gpu} — comparison unavailable")
        return

    warns = compare_perf(current, baseline)
    if warns:
        msg = f"PERF REGRESSION in {test_name}:\n" + "\n".join(f"  - {w}" for w in warns)
        print(f"\n  *** {msg}")
        warnings.warn(msg, stacklevel=2)
    else:
        print(
            f"  Perf OK (wall time within {WALL_TIME_TOL * 100:.0f}% or {WALL_TIME_MIN_DELTA_S:.0f} s of baseline, "
            f"memory within {GPU_MEMORY_TOL * 100:.0f}%)"
        )


def load_perf_records(record_dirs) -> list[dict]:
    """Read every record ``write_perf_record`` wrote under the given directories, oldest first."""
    found = []
    for record_dir in record_dirs:
        for path in Path(record_dir).rglob("perf__*.json"):
            with open(path) as f:
                data = json.load(f)
            if not isinstance(data, dict) or "baseline" not in data or "record" not in data:
                continue
            found.append({**data, "path": str(path), "mtime": path.stat().st_mtime})
    return sorted(found, key=lambda r: (r["mtime"], r["path"]))


def _record_stages(record: dict) -> dict:
    return {k: v for k, v in record.get("stages", {}).items() if isinstance(v, dict)}


def group_perf_records(records: list[dict]) -> dict:
    """Group records as ``{baseline file: {gpu name: [record, ...]}}``, keeping their order."""
    grouped: dict = {}
    for entry in records:
        gpu_name = entry["record"].get("hardware", {}).get("gpu_name", "unknown")
        grouped.setdefault(entry["baseline"], {}).setdefault(gpu_name, []).append(entry["record"])
    return grouped


def median_perf_record(records: list[dict]) -> dict:
    """One baseline entry from the records of several runs on one GPU model.

    Each stage gets the median of its wall time and of its two memory peaks over the runs that
    hold it, with the number of runs and the range of the wall time, so a reader can see how much
    the baseline itself varies. The hardware block lists every host the runs used.
    """
    import statistics

    stage_values: dict = {}
    for record in records:
        for name, stage in _record_stages(record).items():
            stage_values.setdefault(name, []).append(stage)
    stages = {}
    for name, values in stage_values.items():
        walls = [v.get("wall_seconds", 0) for v in values]
        stages[name] = {
            "wall_seconds": round(statistics.median(walls), 2),
            "peak_cpu_memory_gb": round(statistics.median(v.get("peak_cpu_memory_gb", 0) for v in values), 3),
            "peak_gpu_memory_gb": round(statistics.median(v.get("peak_gpu_memory_gb", 0) for v in values), 3),
            "n_runs": len(values),
            "wall_seconds_min": round(min(walls), 2),
            "wall_seconds_max": round(max(walls), 2),
        }
        reserved = [v["peak_gpu_reserved_gb"] for v in values if "peak_gpu_reserved_gb" in v]
        if reserved:
            stages[name]["peak_gpu_reserved_gb"] = round(statistics.median(reserved), 3)
        if any(v.get("peak_gpu_memory_sampled") for v in values):
            stages[name]["peak_gpu_memory_sampled"] = True
    last = records[-1]
    hosts = sorted({r.get("hardware", {}).get("hostname", "unknown") for r in records})
    return {
        "hardware": {**last.get("hardware", {}), "hostname": ",".join(hosts)},
        "code_version": ",".join(sorted({str(r.get("code_version", "unknown")) for r in records})),
        "package_versions": last.get("package_versions", {}),
        "stages": stages,
    }
