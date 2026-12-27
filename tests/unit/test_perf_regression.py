import pytest

from helpers import perf_regression

pytestmark = pytest.mark.unit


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


def _stage(wall, gpu=10.0, cpu=10.0):
    return {"wall_seconds": wall, "peak_gpu_memory_gb": gpu, "peak_cpu_memory_gb": cpu}


def test_metric_changes_flags_growth_beyond_the_tolerance():
    changes = {c["metric"]: c for c in perf_regression.metric_changes(_stage(150.0, 10.5, 20.0), _stage(100.0))}

    assert changes["wall_time"]["regressed"]
    assert changes["wall_time"]["change"] == pytest.approx(0.5)
    assert not changes["GPU memory"]["regressed"]
    assert changes["CPU memory"]["regressed"]


def test_metric_changes_ignores_a_short_stage_that_is_a_few_seconds_slower(monkeypatch):
    monkeypatch.setattr(perf_regression, "WALL_TIME_MIN_DELTA_S", 5.0)

    (short,) = [c for c in perf_regression.metric_changes(_stage(3.0), _stage(1.5)) if c["metric"] == "wall_time"]
    (long,) = [c for c in perf_regression.metric_changes(_stage(300.0), _stage(150.0)) if c["metric"] == "wall_time"]

    assert not short["regressed"]
    assert long["regressed"]


def test_median_perf_record_keeps_the_sampled_mark():
    records = [
        {"hardware": {"gpu_name": "GPU A"}, "stages": {"metrics": dict(_stage(20.0, gpu), **mark)}}
        for gpu, mark in [(15.0, {"peak_gpu_memory_sampled": True}), (26.4, {}), (15.0, {})]
    ]

    assert perf_regression.median_perf_record(records)["stages"]["metrics"]["peak_gpu_memory_sampled"] is True


def test_metric_changes_does_not_compare_memory_with_an_empty_baseline():
    changes = {c["metric"]: c for c in perf_regression.metric_changes(_stage(1.0, 70.0, 40.0), _stage(1.0, 0.0, 0.4))}

    assert not changes["GPU memory"]["regressed"]
    assert not changes["CPU memory"]["regressed"]


def test_compare_perf_reports_the_flagged_metrics():
    current = {"stages": {"pipeline": _stage(150.0), "gpu_name": "not a stage"}}
    baseline = {"stages": {"pipeline": _stage(100.0), "gpu_name": "not a stage"}}

    (warning,) = perf_regression.compare_perf(current, baseline)

    assert warning.startswith("pipeline: wall_time 150.0s vs 100.0s (+50%")


def test_median_perf_record_takes_the_median_of_each_stage():
    records = [
        {"hardware": {"gpu_name": "GPU A", "hostname": f"node{i}"}, "code_version": "abc", "stages": stages}
        for i, stages in enumerate(
            [
                {"pipeline": _stage(100.0, 40.0, 30.0), "gpu_name": "GPU A"},
                {"pipeline": _stage(130.0, 42.0, 31.0), "metrics": _stage(20.0)},
                {"pipeline": _stage(110.0, 41.0, 35.0), "metrics": _stage(22.0)},
            ]
        )
    ]

    entry = perf_regression.median_perf_record(records)

    assert entry["hardware"] == {"gpu_name": "GPU A", "hostname": "node0,node1,node2"}
    assert entry["code_version"] == "abc"
    assert entry["stages"]["pipeline"] == {
        "wall_seconds": 110.0,
        "peak_cpu_memory_gb": 31.0,
        "peak_gpu_memory_gb": 41.0,
        "n_runs": 3,
        "wall_seconds_min": 100.0,
        "wall_seconds_max": 130.0,
    }
    assert entry["stages"]["metrics"]["n_runs"] == 2
    assert entry["stages"]["metrics"]["wall_seconds"] == 21.0
    assert "gpu_name" not in entry["stages"]


def test_load_and_group_perf_records(tmp_path, monkeypatch):
    monkeypatch.delenv("PERF_OVERWRITE_BASELINE", raising=False)
    baseline_path = perf_regression._BASELINE_ROOT / "some_test" / "perf_baseline.json"
    for run, gpu_name in enumerate(["GPU A", "GPU A", "GPU B"]):
        monkeypatch.setenv(perf_regression.PERF_RECORD_DIR_ENV, str(tmp_path / f"run{run}"))
        perf_regression.write_perf_record(_record({"pipeline": _stage(100.0 + run)}, gpu_name), str(baseline_path), "t")
    (tmp_path / "run0" / "perf__not_a_record.json").write_text("[]")

    grouped = perf_regression.group_perf_records(perf_regression.load_perf_records([tmp_path]))

    assert set(grouped) == {"some_test/perf_baseline.json"}
    by_gpu = grouped["some_test/perf_baseline.json"]
    assert [r["stages"]["pipeline"]["wall_seconds"] for r in by_gpu["GPU A"]] == [100.0, 101.0]
    assert len(by_gpu["GPU B"]) == 1
