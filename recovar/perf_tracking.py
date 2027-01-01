"""Wall time and peak memory of a stage, for the performance records of the long tests.

A stage is the code between two ``perf_snapshot()`` calls; ``stage_perf(before, after)`` gives
its wall time, its peak CPU memory and its peak GPU memory. No single source sees a peak, so three
are combined:

- The JAX allocator of this process reports the bytes it has handed out now and their peak since
  the process started. That peak cannot be reset, so it dates a peak only when it grows.
- A sampling thread reads, about ten times a second, the bytes in use on the GPU and the resident
  memory of this process (once a second, of its descendants too). It gives the peak inside a
  stage that an earlier stage has already exceeded, and the CPU peak, which the two ends of a
  stage do not show.
- A child Python process that imports recovar with ``RECOVAR_PERF_REPORT_DIR`` set writes its own
  allocator peak and its peak resident memory when it exits. ``run_tracked_subprocess`` sets the
  variable and collects the reports. Nothing else can see the allocator of another process:
  ``nvidia-smi`` shows the memory the allocator has reserved, which a pipeline that sizes its
  batches to the card fills on any run.

GPU memory therefore means bytes handed out by the JAX allocator. Device memory taken outside it
(by the custom CUDA kernels, say) is in ``peak_gpu_reserved_gb`` only, the ``nvidia-smi`` reading
of the card while a subprocess ran.

This module imports the standard library only, because ``recovar/__init__.py`` imports it.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from typing import Any

PERF_REPORT_DIR_ENV = "RECOVAR_PERF_REPORT_DIR"
_SAMPLE_INTERVAL_S = 0.1
# Listing the descendants reads the whole process table, so it is done less often.
_TREE_SAMPLE_EVERY = 10


def jax_memory_stats() -> dict:
    """Allocator statistics of the first local device, or ``{}``.

    Never initializes a JAX backend: before the first JAX computation, or on a CPU backend, there
    is nothing to report.
    """
    jax = sys.modules.get("jax")
    if jax is None:
        return {}
    try:
        from jax._src import xla_bridge

        if not xla_bridge.backends_are_initialized():
            return {}
        return dict(jax.local_devices()[0].memory_stats() or {})
    except Exception:
        return {}


def process_rss_bytes() -> int:
    """Resident memory of this process, in bytes."""
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss
    except Exception:
        return 0


def process_tree_rss_bytes() -> int:
    """Resident memory of this process and of every live descendant, in bytes."""
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        total = proc.memory_info().rss
        children = proc.children(recursive=True)
    except Exception:
        return 0
    for child in children:
        try:
            total += child.memory_info().rss
        except Exception:  # the child exited between the listing and the read
            continue
    return total


class _StageSampler:
    """Peak of the process-tree memory and of the GPU bytes in use since the last ``take``."""

    def __init__(self, interval_s: float = _SAMPLE_INTERVAL_S):
        self._interval_s = interval_s
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._cpu_peak = 0
        self._gpu_peak = 0

    def _run(self):
        tick = 0
        while True:
            rss = process_tree_rss_bytes() if tick % _TREE_SAMPLE_EVERY == 0 else process_rss_bytes()
            self.observe(rss, jax_memory_stats().get("bytes_in_use", 0))
            tick += 1
            time.sleep(self._interval_s)

    def ensure_started(self):
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="recovar-perf-sampler", daemon=True)
                self._thread.start()

    def observe(self, cpu_bytes: int, gpu_bytes: int):
        with self._lock:
            self._cpu_peak = max(self._cpu_peak, int(cpu_bytes or 0))
            self._gpu_peak = max(self._gpu_peak, int(gpu_bytes or 0))

    def take(self) -> tuple[int, int]:
        """Return the two peaks seen since the last call, and start again from zero."""
        with self._lock:
            peaks = (self._cpu_peak, self._gpu_peak)
            self._cpu_peak = 0
            self._gpu_peak = 0
        return peaks


_SAMPLER = _StageSampler()

# Peaks of the subprocesses run since the last snapshot (see run_tracked_subprocess).
_CHILD_LOCK = threading.Lock()
_CHILD_PEAKS = {"gpu": 0, "cpu": 0, "gpu_reserved": 0}


def _record_child_peaks(gpu: int = 0, cpu: int = 0, gpu_reserved: int = 0) -> None:
    with _CHILD_LOCK:
        _CHILD_PEAKS["gpu"] = max(_CHILD_PEAKS["gpu"], int(gpu or 0))
        _CHILD_PEAKS["cpu"] = max(_CHILD_PEAKS["cpu"], int(cpu or 0))
        _CHILD_PEAKS["gpu_reserved"] = max(_CHILD_PEAKS["gpu_reserved"], int(gpu_reserved or 0))


# Highest memory of this process together with a subprocess it waited for.
_TREE_PEAK = {"cpu": 0, "gpu": 0}


def _note_tree_peak(cpu: int, gpu: int) -> None:
    with _CHILD_LOCK:
        _TREE_PEAK["cpu"] = max(_TREE_PEAK["cpu"], int(cpu or 0))
        _TREE_PEAK["gpu"] = max(_TREE_PEAK["gpu"], int(gpu or 0))


def _take_child_peaks() -> dict:
    with _CHILD_LOCK:
        peaks = dict(_CHILD_PEAKS)
        for key in _CHILD_PEAKS:
            _CHILD_PEAKS[key] = 0
    return peaks


def perf_snapshot() -> dict:
    """Wall clock and memory now, with the peaks seen since the previous snapshot.

    - ``wall_time``: ``time.monotonic()``
    - ``cpu_rss_bytes``: resident memory of this process and its descendants
    - ``gpu_bytes_in_use``, ``gpu_peak_bytes``: the JAX allocator of this process, now and its
      peak since the process started (0 without a GPU backend)
    - ``sampled_cpu_peak_bytes``, ``sampled_gpu_peak_bytes``: peaks the sampling thread saw
    - ``child_gpu_peak_bytes``, ``child_cpu_peak_bytes``: highest memory of this process together
      with a subprocess ``run_tracked_subprocess`` ran
    - ``gpu_reserved_peak_bytes``: highest ``nvidia-smi`` reading of the card while one ran
    """
    _SAMPLER.ensure_started()
    stats = jax_memory_stats()
    rss = process_tree_rss_bytes()
    in_use = int(stats.get("bytes_in_use", 0))
    _SAMPLER.observe(rss, in_use)
    sampled_cpu, sampled_gpu = _SAMPLER.take()
    child = _take_child_peaks()
    return {
        "wall_time": time.monotonic(),
        "cpu_rss_bytes": rss,
        "gpu_bytes_in_use": in_use,
        "gpu_peak_bytes": int(stats.get("peak_bytes_in_use", 0)),
        "sampled_cpu_peak_bytes": sampled_cpu,
        "sampled_gpu_peak_bytes": sampled_gpu,
        "child_gpu_peak_bytes": child["gpu"],
        "child_cpu_peak_bytes": child["cpu"],
        "gpu_reserved_peak_bytes": child["gpu_reserved"],
    }


def stage_perf(before: dict, after: dict, name: str = "") -> dict:
    """Wall time and peak memory of the stage between two snapshots.

    GPU: if the allocator's peak grew during the stage, the new peak happened in it and is exact.
    Otherwise an earlier stage went higher, and the stage peak is the highest of the samples and
    of the two ends. The peaks of the subprocesses the stage ran are then taken into account.

    A peak that comes from the samples is a lower bound: an allocation that lives between two
    samples is missed, and the same stage has read 15, 26 and 31 GB in three runs. Such a stage
    carries ``peak_gpu_memory_sampled: True``.

    ``peak_gpu_reserved_gb`` is present only when a subprocess ran: the highest ``nvidia-smi``
    reading of the card meanwhile.
    """
    wall = after["wall_time"] - before["wall_time"]
    cpu_peak = max(
        before["cpu_rss_bytes"],
        after["cpu_rss_bytes"],
        after.get("sampled_cpu_peak_bytes", 0),
        after.get("child_cpu_peak_bytes", 0),
    )
    if after["gpu_peak_bytes"] > before["gpu_peak_bytes"]:
        gpu_peak = after["gpu_peak_bytes"]
        sampled = False
    else:
        gpu_peak = max(before["gpu_bytes_in_use"], after["gpu_bytes_in_use"], after.get("sampled_gpu_peak_bytes", 0))
        sampled = gpu_peak > after.get("child_gpu_peak_bytes", 0)
    gpu_peak = max(gpu_peak, after.get("child_gpu_peak_bytes", 0))
    perf = {
        "wall_seconds": round(wall, 2),
        "peak_cpu_memory_gb": round(cpu_peak / 1e9, 3),
        "peak_gpu_memory_gb": round(gpu_peak / 1e9, 3),
    }
    if sampled:
        perf["peak_gpu_memory_sampled"] = True
    if after.get("gpu_reserved_peak_bytes", 0):
        perf["peak_gpu_reserved_gb"] = round(after["gpu_reserved_peak_bytes"] / 1e9, 3)
    return perf


# ---------------------------------------------------------------------------
# Subprocesses
# ---------------------------------------------------------------------------


def _write_exit_report(report_dir: str) -> None:
    """Write this process's allocator peak and peak resident memory. Must never raise."""
    try:
        import resource

        # Linux reports ru_maxrss in kilobytes.
        own_cpu_peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        own_gpu_peak = int(jax_memory_stats().get("peak_bytes_in_use", 0))
        report = {
            "pid": os.getpid(),
            "argv": [str(a) for a in sys.argv[:4]],
            "gpu_peak_bytes": own_gpu_peak,
            "cpu_peak_rss_bytes": own_cpu_peak,
            # With the subprocesses this process waited for (see run_tracked_subprocess).
            "tree_gpu_peak_bytes": max(own_gpu_peak, _TREE_PEAK["gpu"]),
            "tree_peak_rss_bytes": max(own_cpu_peak, _TREE_PEAK["cpu"]),
        }
        os.makedirs(report_dir, exist_ok=True)
        tmp_path = os.path.join(report_dir, f".{os.getpid()}.tmp")
        with open(tmp_path, "w") as f:
            json.dump(report, f)
        os.replace(tmp_path, os.path.join(report_dir, f"{os.getpid()}.json"))
    except Exception:
        pass


def install_exit_report() -> None:
    """Report this process's peaks at exit if ``RECOVAR_PERF_REPORT_DIR`` is set.

    Call it after JAX is imported: exit handlers run last-registered first, and JAX's own handler,
    registered when it is imported, drops the backend whose statistics the report reads.
    """
    report_dir = os.environ.get(PERF_REPORT_DIR_ENV)
    if report_dir:
        atexit.register(_write_exit_report, report_dir)


def _forward_exit_reports(reports: list[dict], report_dir: str) -> None:
    """Pass the reports of this process's children on to the process that tracks this one.

    ``run_tracked_subprocess`` gives each child a report directory of its own. A tracked command
    that itself runs tracked commands would otherwise hide their peaks from its own tracker.
    Must never raise.
    """
    try:
        os.makedirs(report_dir, exist_ok=True)
        for report in reports:
            name = f"{int(report['pid'])}.json"
            tmp_path = os.path.join(report_dir, f".{name}.tmp")
            with open(tmp_path, "w") as f:
                json.dump(report, f)
            os.replace(tmp_path, os.path.join(report_dir, name))
    except Exception:
        pass


def read_exit_reports(report_dir: str) -> list[dict]:
    reports: list[dict] = []
    try:
        names = sorted(os.listdir(report_dir))
    except OSError:
        return reports
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(report_dir, name)) as f:
                reports.append(json.load(f))
        except (OSError, ValueError):
            continue
    return reports


def _parse_visible_gpu_indices(env: Mapping[str, str] | None = None) -> list[int] | None:
    env = os.environ if env is None else env
    raw = env.get("CUDA_VISIBLE_DEVICES") or env.get("NVIDIA_VISIBLE_DEVICES")
    if not raw:
        return None

    visible = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if token.lower() in {"none", "void"}:
            return []
        if not token.isdigit():
            return None
        visible.append(int(token))
    return visible


def read_nvidia_smi_gpu_bytes(env: Mapping[str, str] | None = None) -> int:
    """Memory in use on the visible GPU with the most, in bytes, from ``nvidia-smi`` (0 if none)."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return 0

    if result.returncode != 0:
        return 0

    visible = _parse_visible_gpu_indices(env)
    gpu_mib = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            gpu_idx = int(parts[0])
            mem_mib = int(parts[1])
        except ValueError:
            continue
        if visible is None or gpu_idx in visible:
            gpu_mib.append(mem_mib)

    if not gpu_mib:
        return 0
    return max(gpu_mib) * 1024 * 1024


def run_tracked_subprocess(*popenargs, poll_interval_s: float = 1.0, **kwargs):
    """``subprocess.run`` that records the peak memory of the child for the next snapshot.

    The child (and its own Python children) report their allocator peak and peak resident memory
    at exit, through ``RECOVAR_PERF_REPORT_DIR``. The card is polled with ``nvidia-smi`` meanwhile
    for the reserved memory. The result gains ``gpu_peak_bytes``, ``cpu_peak_bytes``,
    ``tree_gpu_peak_bytes``, ``tree_cpu_peak_bytes`` and ``gpu_reserved_peak_bytes``. If this
    process is itself tracked, the reports are passed on.

    The two ``tree`` peaks are the memory this process holds when the child starts plus the
    child's peak: what the two needed together. This process only waits meanwhile, so its own
    memory does not move, and the sum repeats from run to run. Sampling the process tree does not:
    it read 81, 88 and 90 GB of resident memory for the same stage.
    """
    env = dict(kwargs.get("env") or os.environ)
    own_report_dir = os.environ.get(PERF_REPORT_DIR_ENV)
    own_rss = process_rss_bytes()
    own_gpu = int(jax_memory_stats().get("bytes_in_use", 0))
    report_dir = tempfile.mkdtemp(prefix="recovar_perf_")
    env[PERF_REPORT_DIR_ENV] = report_dir
    kwargs["env"] = env

    _SAMPLER.ensure_started()
    stop_event = threading.Event()
    reserved = {"bytes": read_nvidia_smi_gpu_bytes(env)}

    def _poll_reserved():
        while not stop_event.wait(poll_interval_s):
            reserved["bytes"] = max(reserved["bytes"], read_nvidia_smi_gpu_bytes(env))

    poll_thread = threading.Thread(target=_poll_reserved, daemon=True)
    poll_thread.start()
    gpu_peak = cpu_peak = tree_gpu_peak = tree_cpu_peak = 0
    try:
        result = subprocess.run(*popenargs, **kwargs)
    finally:
        stop_event.set()
        poll_thread.join(timeout=max(6.0, 2 * poll_interval_s))
        reports = read_exit_reports(report_dir)
        shutil.rmtree(report_dir, ignore_errors=True)
        if own_report_dir:
            _forward_exit_reports(reports, own_report_dir)
        gpu_peak = max((r.get("tree_gpu_peak_bytes", r.get("gpu_peak_bytes", 0)) for r in reports), default=0)
        cpu_peak = max((r.get("tree_peak_rss_bytes", r.get("cpu_peak_rss_bytes", 0)) for r in reports), default=0)
        tree_gpu_peak = own_gpu + gpu_peak if gpu_peak else 0
        tree_cpu_peak = own_rss + cpu_peak if cpu_peak else 0
        _note_tree_peak(cpu=tree_cpu_peak, gpu=tree_gpu_peak)
        _record_child_peaks(gpu=tree_gpu_peak, cpu=tree_cpu_peak, gpu_reserved=reserved["bytes"])

    peaks: Any = result  # CompletedProcess declares none of these attributes
    peaks.gpu_peak_bytes = gpu_peak
    peaks.cpu_peak_bytes = cpu_peak
    peaks.tree_gpu_peak_bytes = tree_gpu_peak
    peaks.tree_cpu_peak_bytes = tree_cpu_peak
    peaks.gpu_reserved_peak_bytes = reserved["bytes"]
    return result
