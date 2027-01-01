import importlib.util
import json
from pathlib import Path

import pytest
from helpers import perf_regression

pytestmark = pytest.mark.unit

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "update_perf_baselines.py"
_SPEC = importlib.util.spec_from_file_location("update_perf_baselines", _SCRIPT_PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
update_perf_baselines = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(update_perf_baselines)


def _stage(wall):
    return {"wall_seconds": wall, "peak_gpu_memory_gb": 40.0, "peak_cpu_memory_gb": 30.0}


def _write_records(record_dir, baseline_rel, gpu_name, stage_name, walls):
    record_dir.mkdir(parents=True, exist_ok=True)
    for i, wall in enumerate(walls):
        record = {"hardware": {"gpu_name": gpu_name, "hostname": f"n{i}"}, "stages": {stage_name: _stage(wall)}}
        data = {"baseline": baseline_rel, "test_name": stage_name, "record": record}
        (record_dir / f"perf__{stage_name}__{gpu_name.replace(' ', '_')}_{i}.json").write_text(json.dumps(data))


def test_update_writes_medians_and_keeps_other_gpus(tmp_path):
    baseline_root = tmp_path / "baselines"
    path = baseline_root / "t" / "perf_baseline.json"
    path.parent.mkdir(parents=True)
    old = {
        "GPU A": {"hardware": {"gpu_name": "GPU A"}, "stages": {"pipeline": _stage(50.0), "retired": _stage(1.0)}},
        "GPU B": {"hardware": {"gpu_name": "GPU B"}, "stages": {"pipeline": _stage(70.0)}},
    }
    path.write_text(json.dumps(old))
    records = tmp_path / "records"
    _write_records(records, "t/perf_baseline.json", "GPU A", "pipeline", [100.0, 130.0, 110.0])
    _write_records(records, "t/perf_baseline.json", "GPU A", "metrics", [20.0, 21.0, 25.0])

    rc = update_perf_baselines.main([str(records), "--baseline-root", str(baseline_root)])

    saved = perf_regression._load_multi_hw(str(path))
    assert rc == 0
    assert saved["GPU B"] == old["GPU B"]
    assert set(saved["GPU A"]["stages"]) == {"pipeline", "metrics"}
    assert saved["GPU A"]["stages"]["pipeline"]["wall_seconds"] == 110.0
    assert saved["GPU A"]["stages"]["metrics"]["wall_seconds"] == 21.0


def test_update_refuses_a_baseline_with_too_few_runs(tmp_path, capsys):
    baseline_root = tmp_path / "baselines"
    records = tmp_path / "records"
    _write_records(records, "t/perf_baseline.json", "GPU A", "pipeline", [100.0, 130.0])

    rc = update_perf_baselines.main([str(records), "--baseline-root", str(baseline_root)])

    assert rc == 1
    assert not (baseline_root / "t" / "perf_baseline.json").exists()
    assert "NOT UPDATED  t/perf_baseline.json [GPU A]" in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path):
    baseline_root = tmp_path / "baselines"
    records = tmp_path / "records"
    _write_records(records, "t/perf_baseline.json", "GPU A", "pipeline", [100.0, 130.0, 110.0])

    rc = update_perf_baselines.main([str(records), "--dry-run", "--baseline-root", str(baseline_root)])

    assert rc == 0
    assert not baseline_root.exists()
