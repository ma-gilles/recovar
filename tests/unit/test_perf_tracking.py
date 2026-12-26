import json
import os
import subprocess
import sys

import pytest

from recovar import perf_tracking

pytestmark = pytest.mark.unit

_GB = 10**9


def _snap(wall=0.0, rss=0, in_use=0, peak=0, **extra):
    return {"wall_time": wall, "cpu_rss_bytes": rss, "gpu_bytes_in_use": in_use, "gpu_peak_bytes": peak, **extra}


def test_stage_perf_takes_the_allocator_peak_when_it_grew_in_the_stage():
    perf = perf_tracking.stage_perf(_snap(peak=4 * _GB), _snap(wall=7.5, peak=9 * _GB, sampled_gpu_peak_bytes=8 * _GB))

    assert perf == {"wall_seconds": 7.5, "peak_cpu_memory_gb": 0.0, "peak_gpu_memory_gb": 9.0}


def test_stage_perf_takes_the_sampled_peak_when_an_earlier_stage_went_higher():
    before = _snap(in_use=1 * _GB, peak=40 * _GB)
    after = _snap(in_use=1 * _GB, peak=40 * _GB, sampled_gpu_peak_bytes=6 * _GB)

    perf = perf_tracking.stage_perf(before, after)

    assert perf["peak_gpu_memory_gb"] == 6.0
    assert perf["peak_gpu_memory_sampled"] is True


def test_stage_perf_peak_of_a_subprocess_is_not_a_sampled_one():
    before = _snap(in_use=1 * _GB, peak=40 * _GB)
    after = _snap(in_use=1 * _GB, peak=40 * _GB, sampled_gpu_peak_bytes=2 * _GB, child_gpu_peak_bytes=30 * _GB)

    perf = perf_tracking.stage_perf(before, after)

    assert perf["peak_gpu_memory_gb"] == 30.0
    assert "peak_gpu_memory_sampled" not in perf


def test_stage_perf_cpu_peak_is_not_the_two_ends_only():
    before = _snap(rss=2 * _GB)
    after = _snap(rss=3 * _GB, sampled_cpu_peak_bytes=30 * _GB, child_cpu_peak_bytes=45 * _GB)

    assert perf_tracking.stage_perf(before, after)["peak_cpu_memory_gb"] == 45.0
    assert perf_tracking.stage_perf(before, {**after, "child_cpu_peak_bytes": 0})["peak_cpu_memory_gb"] == 30.0


def test_stage_perf_uses_the_peaks_of_the_subprocesses():
    after = _snap(child_gpu_peak_bytes=38 * _GB, gpu_reserved_peak_bytes=75 * _GB)

    perf = perf_tracking.stage_perf(_snap(), after)

    assert perf["peak_gpu_memory_gb"] == 38.0
    assert perf["peak_gpu_reserved_gb"] == 75.0


def test_sampler_take_returns_the_peaks_and_starts_again():
    sampler = perf_tracking._StageSampler()
    sampler.observe(5, 7)
    sampler.observe(3, 9)

    assert sampler.take() == (5, 9)
    assert sampler.take() == (0, 0)


def test_perf_snapshot_hands_over_the_child_peaks_once(monkeypatch):
    monkeypatch.setattr(
        perf_tracking, "jax_memory_stats", lambda: {"bytes_in_use": 2 * _GB, "peak_bytes_in_use": 5 * _GB}
    )
    perf_tracking._take_child_peaks()
    perf_tracking._record_child_peaks(gpu=6 * _GB, cpu=7 * _GB, gpu_reserved=8 * _GB)
    perf_tracking._record_child_peaks(gpu=4 * _GB)

    first = perf_tracking.perf_snapshot()
    second = perf_tracking.perf_snapshot()

    assert (first["gpu_bytes_in_use"], first["gpu_peak_bytes"]) == (2 * _GB, 5 * _GB)
    assert first["sampled_gpu_peak_bytes"] >= 2 * _GB
    assert first["cpu_rss_bytes"] > 0
    assert (first["child_gpu_peak_bytes"], first["child_cpu_peak_bytes"]) == (6 * _GB, 7 * _GB)
    assert first["gpu_reserved_peak_bytes"] == 8 * _GB
    assert (second["child_gpu_peak_bytes"], second["gpu_reserved_peak_bytes"]) == (0, 0)


def test_jax_memory_stats_does_not_start_a_backend(monkeypatch):
    monkeypatch.delitem(sys.modules, "jax", raising=False)

    assert perf_tracking.jax_memory_stats() == {}
    assert "jax" not in sys.modules


def test_exit_report_is_written_and_read_back(tmp_path, monkeypatch):
    monkeypatch.setattr(perf_tracking, "jax_memory_stats", lambda: {"peak_bytes_in_use": 3 * _GB})

    perf_tracking._write_exit_report(str(tmp_path / "reports"))
    (tmp_path / "reports" / "broken.json").write_text("{")

    (report,) = perf_tracking.read_exit_reports(str(tmp_path / "reports"))
    assert report["pid"] == os.getpid()
    assert report["gpu_peak_bytes"] == 3 * _GB
    assert report["cpu_peak_rss_bytes"] > 10**7


def test_exit_report_never_raises(tmp_path):
    blocker = tmp_path / "a_file"
    blocker.write_text("")

    perf_tracking._write_exit_report(str(blocker / "below_a_file"))

    assert perf_tracking.read_exit_reports(str(blocker / "below_a_file")) == []


def test_install_exit_report_only_when_asked(monkeypatch):
    registered = []
    monkeypatch.setattr(perf_tracking.atexit, "register", lambda fn, *args: registered.append((fn, args)))

    monkeypatch.delenv(perf_tracking.PERF_REPORT_DIR_ENV, raising=False)
    perf_tracking.install_exit_report()
    assert registered == []

    monkeypatch.setenv(perf_tracking.PERF_REPORT_DIR_ENV, "/some/dir")
    perf_tracking.install_exit_report()
    assert registered == [(perf_tracking._write_exit_report, ("/some/dir",))]


def test_run_tracked_subprocess_collects_the_report_of_a_real_child(monkeypatch):
    """A child that imports recovar reports its own peak memory; the parent cannot see it otherwise."""
    monkeypatch.setattr(perf_tracking, "read_nvidia_smi_gpu_bytes", lambda env=None: 5 * _GB)
    seen = {}
    real_run = subprocess.run

    def _run(*args, **kwargs):
        seen["report_dir"] = kwargs["env"][perf_tracking.PERF_REPORT_DIR_ENV]
        return real_run(*args, **kwargs)

    monkeypatch.setattr(perf_tracking.subprocess, "run", _run)
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""}
    code = "import recovar, numpy; x = numpy.ones(60_000_000); print(x.sum())"
    perf_tracking._take_child_peaks()

    result = perf_tracking.run_tracked_subprocess([sys.executable, "-c", code], env=env, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert result.cpu_peak_bytes > 480_000_000  # the 60M float64 array alone
    assert result.gpu_peak_bytes == 0
    assert result.gpu_reserved_peak_bytes == 5 * _GB
    assert not os.path.exists(seen["report_dir"])
    assert result.tree_cpu_peak_bytes > result.cpu_peak_bytes
    assert perf_tracking._take_child_peaks() == {
        "gpu": 0,
        "cpu": result.tree_cpu_peak_bytes,
        "gpu_reserved": 5 * _GB,
    }


def test_run_tracked_subprocess_passes_the_reports_on_when_it_is_tracked_itself(tmp_path, monkeypatch):
    """A tracked command that runs tracked commands must not hide their peaks from its own tracker."""
    monkeypatch.setattr(perf_tracking, "read_nvidia_smi_gpu_bytes", lambda env=None: 0)
    outer_dir = tmp_path / "outer"
    monkeypatch.setenv(perf_tracking.PERF_REPORT_DIR_ENV, str(outer_dir))

    def _run(*_args, **kwargs):
        inner_dir = kwargs["env"][perf_tracking.PERF_REPORT_DIR_ENV]
        assert inner_dir != str(outer_dir)
        report = {"pid": 4242, "gpu_peak_bytes": 31 * _GB, "cpu_peak_rss_bytes": 9 * _GB}
        with open(os.path.join(inner_dir, "4242.json"), "w") as f:
            json.dump(report, f)
        return subprocess.CompletedProcess(args=[], returncode=0)

    monkeypatch.setattr(perf_tracking.subprocess, "run", _run)
    perf_tracking._take_child_peaks()

    result = perf_tracking.run_tracked_subprocess(["a-command"])

    assert result.gpu_peak_bytes == 31 * _GB
    assert result.cpu_peak_bytes == 9 * _GB
    (passed_on,) = perf_tracking.read_exit_reports(str(outer_dir))
    assert (passed_on["pid"], passed_on["gpu_peak_bytes"], passed_on["cpu_peak_rss_bytes"]) == (4242, 31 * _GB, 9 * _GB)
    perf_tracking._take_child_peaks()


def test_peak_of_a_process_and_the_child_it_waits_for_is_their_sum(tmp_path, monkeypatch):
    """The waiting process keeps its memory while the child runs, and reports the sum when it exits."""
    monkeypatch.setattr(perf_tracking, "read_nvidia_smi_gpu_bytes", lambda env=None: 0)
    monkeypatch.setattr(perf_tracking, "process_rss_bytes", lambda: 13 * _GB)
    monkeypatch.setattr(
        perf_tracking, "jax_memory_stats", lambda: {"bytes_in_use": 2 * _GB, "peak_bytes_in_use": 5 * _GB}
    )
    monkeypatch.setitem(perf_tracking._TREE_PEAK, "cpu", 0)
    monkeypatch.setitem(perf_tracking._TREE_PEAK, "gpu", 0)

    def _run(*_args, **kwargs):
        inner_dir = kwargs["env"][perf_tracking.PERF_REPORT_DIR_ENV]
        # The child itself waited for a grandchild: its tree peaks are above its own peaks.
        report = {
            "pid": 4243,
            "gpu_peak_bytes": 4 * _GB,
            "tree_gpu_peak_bytes": 40 * _GB,
            "cpu_peak_rss_bytes": 20 * _GB,
            "tree_peak_rss_bytes": 74 * _GB,
        }
        with open(os.path.join(inner_dir, "4243.json"), "w") as f:
            json.dump(report, f)
        return subprocess.CompletedProcess(args=[], returncode=0)

    monkeypatch.setattr(perf_tracking.subprocess, "run", _run)
    perf_tracking._take_child_peaks()

    result = perf_tracking.run_tracked_subprocess(["a-command"])

    assert (result.cpu_peak_bytes, result.tree_cpu_peak_bytes) == (74 * _GB, 87 * _GB)
    assert (result.gpu_peak_bytes, result.tree_gpu_peak_bytes) == (40 * _GB, 42 * _GB)
    peaks = perf_tracking._take_child_peaks()
    assert (peaks["cpu"], peaks["gpu"]) == (87 * _GB, 42 * _GB)
    perf_tracking._write_exit_report(str(tmp_path / "reports"))
    (report,) = perf_tracking.read_exit_reports(str(tmp_path / "reports"))
    assert (report["tree_peak_rss_bytes"], report["tree_gpu_peak_bytes"]) == (87 * _GB, 42 * _GB)
    assert report["cpu_peak_rss_bytes"] < 87 * _GB
    assert report["gpu_peak_bytes"] == 5 * _GB


def test_exit_report_of_a_child_that_fails(tmp_path):
    env = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
        perf_tracking.PERF_REPORT_DIR_ENV: str(tmp_path),
    }

    result = subprocess.run([sys.executable, "-c", "import recovar; raise SystemExit(3)"], env=env, capture_output=True)

    assert result.returncode == 3
    (report,) = [json.loads(p.read_text()) for p in tmp_path.glob("*.json")]
    assert report["cpu_peak_rss_bytes"] > 0
