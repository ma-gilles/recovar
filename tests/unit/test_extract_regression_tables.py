import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "extract_regression_tables.py"
_SPEC = importlib.util.spec_from_file_location("extract_regression_tables", _SCRIPT_PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
extract_regression_tables = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(extract_regression_tables)


def _write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_perf_table_uses_current_gpu_baseline(tmp_path):
    baseline = {
        "NVIDIA H100 80GB HBM3": {
            "stages": {
                "pipeline": {
                    "wall_seconds": 100.0,
                    "peak_gpu_memory_gb": 10.0,
                    "peak_cpu_memory_gb": 10.0,
                }
            }
        },
        "NVIDIA A100-SXM4-80GB": {
            "stages": {
                "pipeline": {
                    "wall_seconds": 200.0,
                    "peak_gpu_memory_gb": 10.0,
                    "peak_cpu_memory_gb": 10.0,
                }
            }
        },
    }
    current = {
        "hardware": {"gpu_name": "NVIDIA A100-SXM4-80GB"},
        "stages": {
            "pipeline": {
                "wall_seconds": 205.0,
                "peak_gpu_memory_gb": 10.0,
                "peak_cpu_memory_gb": 10.0,
            }
        },
    }
    baseline_path = tmp_path / "baseline.json"
    current_path = tmp_path / "current.json"
    _write_json(baseline_path, baseline)
    _write_json(current_path, current)

    table = extract_regression_tables.perf_table(str(baseline_path), str(current_path), "SPA")

    assert "| pipeline | wall_time | 200.0s | 205.0s | +2.5% (worse) | OK |" in table
    assert "**REGRESSED**" not in table


def test_perf_table_falls_back_when_current_gpu_is_unknown(tmp_path):
    baseline = {
        "NVIDIA H100 80GB HBM3": {
            "stages": {
                "pipeline": {
                    "wall_seconds": 100.0,
                    "peak_gpu_memory_gb": 10.0,
                    "peak_cpu_memory_gb": 10.0,
                }
            }
        }
    }
    current = {
        "hardware": {"gpu_name": "Unknown GPU"},
        "stages": {
            "pipeline": {
                "wall_seconds": 105.0,
                "peak_gpu_memory_gb": 10.0,
                "peak_cpu_memory_gb": 10.0,
            }
        },
    }
    baseline_path = tmp_path / "baseline.json"
    current_path = tmp_path / "current.json"
    _write_json(baseline_path, baseline)
    _write_json(current_path, current)

    table = extract_regression_tables.perf_table(str(baseline_path), str(current_path), "SPA")

    assert "| pipeline | wall_time | 100.0s | 105.0s | +5.0% (worse) | OK |" in table


def test_perf_table_does_not_flag_tiny_gpu_memory_baseline(tmp_path):
    baseline = {
        "stages": {
            "metrics": {
                "wall_seconds": 10.0,
                "peak_gpu_memory_gb": 0.08,
                "peak_cpu_memory_gb": 1.0,
            }
        }
    }
    current = {
        "stages": {
            "metrics": {
                "wall_seconds": 10.0,
                "peak_gpu_memory_gb": 0.14,
                "peak_cpu_memory_gb": 1.0,
            }
        },
    }
    baseline_path = tmp_path / "baseline.json"
    current_path = tmp_path / "current.json"
    _write_json(baseline_path, baseline)
    _write_json(current_path, current)

    table = extract_regression_tables.perf_table(str(baseline_path), str(current_path), "SPA")

    assert "| metrics | GPU_memory | 0.1GB | 0.1GB | +75.0% (worse) | OK |" in table


def _perf_stage(wall, gpu=40.0, cpu=30.0):
    return {"wall_seconds": wall, "peak_gpu_memory_gb": gpu, "peak_cpu_memory_gb": cpu}


def test_perf_table_lists_every_baseline_stage_and_accepts_a_record(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    _write_json(
        baseline_path, {"GPU A": {"stages": {"make_dataset": _perf_stage(30.0), "pipeline": _perf_stage(100.0)}}}
    )
    current = {
        "hardware": {"gpu_name": "GPU A"},
        "stages": {"make_dataset": _perf_stage(31.0), "pipeline": _perf_stage(150.0)},
    }

    table = extract_regression_tables.perf_table(str(baseline_path), current, "ET")

    assert "| make_dataset | wall_time | 30.0s | 31.0s | +3.3% (worse) | OK |" in table
    assert "| pipeline | wall_time | 100.0s | 150.0s | +50.0% (worse) | **REGRESSED** |" in table


def test_main_tabulates_the_records_of_the_given_directories(tmp_path, capsys, monkeypatch):
    baselines = extract_regression_tables._REPO_ROOT / "tests" / "baselines"
    rel = "pipeline_with_indices/perf_baseline_spa.json"
    gpu_name, entry = next(iter(json.loads((baselines / rel).read_text()).items()))
    stage_name, stage = next(iter(entry["stages"].items()))
    slower = {**stage, "wall_seconds": stage["wall_seconds"] * 2 + 100}
    record = {"hardware": {"gpu_name": gpu_name}, "stages": {stage_name: slower, "new_stage": _perf_stage(1.0)}}
    record_dir = tmp_path / "results" / "perf_records"
    record_dir.mkdir(parents=True)
    _write_json(record_dir / "perf__x__1.json", {"baseline": rel, "test_name": "x", "record": record})

    extract_regression_tables.main([str(tmp_path / "results"), str(tmp_path / "missing")])

    out = capsys.readouterr().out
    assert f"### Other long tests: performance ({gpu_name})" in out
    (row,) = [line for line in out.splitlines() if f"| {stage_name} |" in line]
    assert row.startswith("| pipeline_with_indices/spa |")
    assert row.endswith("| **REGRESSED** |")
    assert "| new_stage | 1.0s | 40.0GB | 30.0GB | no baseline |" in out
