import subprocess
import sys
from types import SimpleNamespace

import pytest

from helpers import perf_regression

pytestmark = pytest.mark.unit

_GB = 1024**3


def test_run_tracked_subprocess_records_polled_peak(monkeypatch):
    recorded = []

    monkeypatch.setattr(perf_regression, "_read_nvidia_smi_gpu_bytes", lambda env=None: 5 * _GB)
    monkeypatch.setattr(perf_regression, "_record_tracked_gpu_peak_bytes", lambda peak: recorded.append(peak))
    monkeypatch.setattr(
        perf_regression.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="ok", stderr=""),
    )

    result = perf_regression.run_tracked_subprocess(["echo", "hi"], capture_output=True, text=True)

    assert recorded == [5 * _GB]
    assert result.stdout == "ok"
    assert result.gpu_peak_bytes == 5 * _GB


def test_perf_snapshot_consumes_tracked_gpu_peak(monkeypatch):
    class _FakeDevice:
        @staticmethod
        def memory_stats():
            return {}

    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(local_devices=lambda: [_FakeDevice()]))
    monkeypatch.setattr(perf_regression, "_read_nvidia_smi_gpu_bytes", lambda env=None: 1 * _GB)

    perf_regression._record_tracked_gpu_peak_bytes(6 * _GB)
    first = perf_regression.perf_snapshot()
    second = perf_regression.perf_snapshot()

    assert first["tracked_gpu_peak_bytes"] == 6 * _GB
    assert second["tracked_gpu_peak_bytes"] == 1 * _GB


def test_stage_perf_uses_tracked_gpu_peak_bytes():
    before = {
        "wall_time": 0.0,
        "cpu_rss_bytes": 100,
        "gpu_bytes_in_use": 0,
        "gpu_peak_bytes": 0,
    }
    after = {
        "wall_time": 2.0,
        "cpu_rss_bytes": 200,
        "gpu_bytes_in_use": 1 * _GB,
        "gpu_peak_bytes": 0,
        "tracked_gpu_peak_bytes": 6 * _GB,
    }

    perf = perf_regression.stage_perf(before, after)

    assert perf["wall_seconds"] == 2.0
    assert perf["peak_cpu_memory_gb"] == pytest.approx(0.0)
    assert perf["peak_gpu_memory_gb"] == pytest.approx(round((6 * _GB) / 1e9, 3))


def test_run_tracked_subprocess_records_child_cpu_peak(monkeypatch):
    monkeypatch.setattr(perf_regression, "_read_nvidia_smi_gpu_bytes", lambda env=None: 0)
    monkeypatch.setattr(perf_regression, "_read_children_rss_bytes", lambda: 3 * _GB)

    def _slow_run(*args, **kwargs):
        import time

        time.sleep(0.2)
        return subprocess.CompletedProcess(args[0], 0, stdout="ok", stderr="")

    monkeypatch.setattr(perf_regression.subprocess, "run", _slow_run)
    perf_regression._consume_tracked_cpu_peak_bytes()

    result = perf_regression.run_tracked_subprocess(["echo", "hi"], poll_interval_s=0.02)

    assert result.cpu_peak_bytes == 3 * _GB
    assert perf_regression._consume_tracked_cpu_peak_bytes() == 3 * _GB
    assert perf_regression._consume_tracked_cpu_peak_bytes() == 0


def test_stage_perf_adds_child_cpu_peak_to_the_test_process():
    before = {"wall_time": 0.0, "cpu_rss_bytes": 1 * 10**9, "gpu_bytes_in_use": 0, "gpu_peak_bytes": 0}
    after = {
        "wall_time": 1.0,
        "cpu_rss_bytes": 2 * 10**9,
        "gpu_bytes_in_use": 0,
        "gpu_peak_bytes": 0,
        "tracked_cpu_peak_bytes": 40 * 10**9,
    }

    assert perf_regression.stage_perf(before, after)["peak_cpu_memory_gb"] == pytest.approx(42.0)


def _record(stages, gpu_name="GPU A", code_version="abc"):
    return {"hardware": {"gpu_name": gpu_name}, "code_version": code_version, "stages": stages}


def test_save_perf_baseline_keeps_the_stages_of_other_tests(tmp_path):
    path = str(tmp_path / "perf_baseline.json")
    stage = {"wall_seconds": 1.0, "peak_cpu_memory_gb": 1.0, "peak_gpu_memory_gb": 1.0}

    perf_regression.save_perf_baseline(_record({"compute_mean": stage}), path)
    perf_regression.save_perf_baseline(
        _record({"estimate_noise": {**stage, "wall_seconds": 2.0}}, code_version="def"), path
    )
    perf_regression.save_perf_baseline(_record({"compute_mean": stage}, gpu_name="GPU B"), path)

    saved = perf_regression._load_multi_hw(path)
    assert set(saved) == {"GPU A", "GPU B"}
    assert set(saved["GPU A"]["stages"]) == {"compute_mean", "estimate_noise"}
    assert saved["GPU A"]["stages"]["estimate_noise"]["wall_seconds"] == 2.0
    assert saved["GPU A"]["code_version"] == "def"
    assert set(saved["GPU B"]["stages"]) == {"compute_mean"}


def test_check_perf_regression_writes_a_record_when_asked(tmp_path, monkeypatch):
    import json

    record_dir = tmp_path / "records"
    monkeypatch.setenv(perf_regression.PERF_RECORD_DIR_ENV, str(record_dir))
    monkeypatch.delenv("PERF_OVERWRITE_BASELINE", raising=False)
    baseline_path = perf_regression._BASELINE_ROOT / "some_test" / "perf_baseline_spa.json"
    current = _record({"pipeline": {"wall_seconds": 5.0, "peak_cpu_memory_gb": 1.0, "peak_gpu_memory_gb": 1.0}})

    perf_regression.check_perf_regression(current, str(baseline_path), "test name/with spaces")

    (written,) = record_dir.iterdir()
    saved = json.loads(written.read_text())
    assert saved["baseline"] == "some_test/perf_baseline_spa.json"
    assert saved["test_name"] == "test name/with spaces"
    assert saved["record"] == current
    assert " " not in written.name and "/" not in written.name


def test_check_perf_regression_writes_no_record_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv(perf_regression.PERF_RECORD_DIR_ENV, raising=False)
    monkeypatch.delenv("PERF_OVERWRITE_BASELINE", raising=False)
    current = _record({"pipeline": {"wall_seconds": 5.0}})

    assert perf_regression.write_perf_record(current, str(tmp_path / "perf_baseline.json"), "t") is None
    assert list(tmp_path.iterdir()) == []
