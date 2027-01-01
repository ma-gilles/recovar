"""
Tiny end-to-end test of the outlier pipeline with the default estimator.

One run on 800 images at 32^3 with 15% outliers: simulate the data set, run
``pipeline_with_outliers`` with the default estimator (PPCA), and require that the outliers are
found (recall) without flagging many clean images (precision).

This replaces a test that ran the pipeline twice and required the second run to score within 10% of
the first. Both runs used the same code, so that test could not catch a change that worsens the
detection, and it failed by chance: with the covariance estimator in about a third of runs, with the
default estimator in an estimated 2% (the junk detection sometimes flags one more cluster of mostly
clean images: 100 clusters on 800 images are 8 images each, scored from their 50 nearest images).

The limits are absolute. Over 26 runs with the default estimator (A100 and H100) the recall was
0.992-1.000 and the precision 0.706-0.795; the covariance estimator gives 0.52-0.58 and 0.52-0.57
on the same data.

Activation (same gate as the metrics tiny regression test):
  RUN_TINY_METRICS_INTEGRATION=1 pytest ... --run-integration --run-slow --run-gpu

Optional env vars:
  TINY_OUTLIERS_GRID_SIZE      (default 32)
  TINY_OUTLIERS_N_IMAGES       (default 800)
  TINY_OUTLIERS_PERCENT        (default 0.15)
  TINY_OUTLIERS_K_ROUNDS       (default 1)
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path

import mrcfile
import numpy as np
import pytest
from conftest import gpu_subprocess_env

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.gpu, pytest.mark.io, pytest.mark.tiny_metrics]

_GRID = int(os.environ.get("TINY_OUTLIERS_GRID_SIZE", "32"))
_N_IMAGES = int(os.environ.get("TINY_OUTLIERS_N_IMAGES", "800"))
_PCT = float(os.environ.get("TINY_OUTLIERS_PERCENT", "0.15"))
_K = int(os.environ.get("TINY_OUTLIERS_K_ROUNDS", "1"))
_PARTICLES_PER_CLUSTER = int(os.environ.get("TINY_OUTLIERS_PARTICLES_PER_CLUSTER", "50"))
_N_VOLS = 12
# Lowest values allowed in round 1; see the module docstring for the values the pipeline gives.
_MIN_RECALL = 0.95
_MIN_PRECISION = 0.65


# ---------------------------------------------------------------------------
# Volume helpers (same as tiny integration test)
# ---------------------------------------------------------------------------


def _make_volume(idx: int, n_vols: int, grid: int) -> np.ndarray:
    x = np.linspace(-1.0, 1.0, grid, dtype=np.float32)
    xx, yy, zz = np.meshgrid(x, x, x, indexing="ij")
    t = 2.0 * np.pi * idx / max(n_vols, 1)
    vol = (
        np.exp(
            -((xx - 0.3 * np.cos(t)) ** 2 + (yy - 0.25 * np.sin(t)) ** 2 + (zz - 0.2 * np.cos(2 * t)) ** 2)
            / (2 * 0.18**2)
        )
        + 0.7
        * np.exp(
            -((xx + 0.25 * np.sin(1.3 * t)) ** 2 + (yy - 0.2 * np.cos(1.1 * t)) ** 2 + (zz + 0.2 * np.sin(t)) ** 2)
            / (2 * 0.16**2)
        )
    ).astype(np.float32)
    vol -= vol.mean()
    nrm = np.linalg.norm(vol.ravel())
    if nrm > 0:
        vol /= nrm
    return vol


def _write_volumes(prefix: Path, n_vols: int = _N_VOLS, grid: int = _GRID) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for i in range(n_vols):
        with mrcfile.new(f"{prefix}{i:04d}.mrc", overwrite=True) as m:
            m.set_data(_make_volume(i, n_vols, grid))
            m.voxel_size = 4.25


# ---------------------------------------------------------------------------
# Pipeline runner + metric extractor
# ---------------------------------------------------------------------------


def _run_and_score(output_dir: Path, volumes_prefix: Path, env: dict[str, str]) -> dict:
    """Simulate the data set, run the outlier pipeline and return its detection scores."""
    from recovar.commands.run_test_outliers_pipeline import create_outlier_volume

    output_dir.mkdir(parents=True, exist_ok=True)
    outlier_vol = output_dir / "outlier_volume.mrc"
    create_outlier_volume(str(outlier_vol), grid_size=_GRID)

    make_cmd = [
        sys.executable,
        "-m",
        "recovar.command_line",
        "make_test_dataset",
        str(output_dir),
        "--n-images",
        str(_N_IMAGES),
        "--outlier-file-input",
        str(outlier_vol),
        "--percent-outliers",
        str(_PCT),
        "--grid-size",
        str(_GRID),
        "--volume-input",
        str(volumes_prefix),
        "--seed",
        "42",
    ]
    subprocess.run(make_cmd, check=True, env=env)

    # Compute GT union mask from the volume MRC files
    from recovar import utils as recovar_utils
    from recovar.core import mask as mask_mod

    vol_files = sorted(volumes_prefix.parent.glob(f"{volumes_prefix.name}*.mrc"))
    vols = [recovar_utils.load_mrc(str(f)) for f in vol_files]
    volume_shape = (_GRID, _GRID, _GRID)
    gt_union_soft_mask, _ = mask_mod.make_union_gt_mask(vols, volume_shape)
    gt_mask_mrc = str(output_dir / "gt_union_mask.mrc")
    recovar_utils.write_mrc(gt_mask_mrc, gt_union_soft_mask)

    dataset_dir = output_dir / "test_dataset"
    pipeline_out = dataset_dir / "pipeline_outliers_output"
    particles = str(dataset_dir / f"particles.{_GRID}.mrcs")

    pipe_cmd = [
        sys.executable,
        "-m",
        "recovar.command_line",
        "pipeline_with_outliers",
        particles,
        "--poses",
        str(dataset_dir / "poses.pkl"),
        "--ctf",
        str(dataset_dir / "ctf.pkl"),
        "--correct-contrast",
        "-o",
        str(pipeline_out),
        "--mask",
        gt_mask_mrc,
        "--lazy",
        "--zdim",
        "4",
        "--k-rounds",
        str(_K),
        "--use-contrast-detection",
        "--use-junk-detection",
        "--save-pipeline-indices",
        "--particles-per-cluster",
        str(_PARTICLES_PER_CLUSTER),
    ]
    subprocess.run(pipe_cmd, check=True, env=env)

    # Compute detection metrics from ground truth
    sim_info_path = dataset_dir / "simulation_info.pkl"
    with open(sim_info_path, "rb") as sim_stream:
        sim_info = pickle.load(sim_stream)

    assign = np.asarray(sim_info["image_assignment"])
    n_total = int(assign.size)
    true_out = set(int(i) for i in np.where(assign < 0)[0])
    scores: dict = {"total_images": float(n_total), "true_outlier_count": float(len(true_out))}

    for r in range(1, _K + 1):
        fp = pipeline_out / f"inliers_round_{r}.pkl"
        if not fp.exists():
            continue
        with open(fp, "rb") as fh:
            inliers = np.asarray(pickle.load(fh), dtype=np.int64)
        det_out = set(int(i) for i in np.setdiff1d(np.arange(n_total), inliers))
        tp = len(det_out & true_out)
        fp_count = len(det_out - true_out)
        fn = len(true_out - det_out)
        prec = tp / max(tp + fp_count, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        scores[f"outlier_recall_round_{r}"] = rec
        scores[f"outlier_precision_round_{r}"] = prec
        scores[f"outlier_f1_round_{r}"] = f1
        scores[f"inlier_count_round_{r}"] = float(len(inliers))
        scores[f"outlier_count_round_{r}"] = float(len(det_out))

    return scores


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------


def test_outliers_pipeline_tiny_default_estimator_finds_the_outliers(tmp_path):
    """The default pipeline finds the simulated outliers of a tiny data set and keeps the clean images."""
    vols_prefix = tmp_path / "vol"
    _write_volumes(vols_prefix, n_vols=_N_VOLS, grid=_GRID)
    scores = _run_and_score(output_dir=tmp_path / "run", volumes_prefix=vols_prefix, env=gpu_subprocess_env())

    print(f"\nTiny outlier detection, default estimator (grid={_GRID}, n={_N_IMAGES}):")
    for key in sorted(scores):
        print(f"  {key:32s} {scores[key]:.4f}")

    assert "outlier_recall_round_1" in scores, f"round 1 wrote no inliers file; scores: {scores}"
    recall = scores["outlier_recall_round_1"]
    precision = scores["outlier_precision_round_1"]
    assert recall >= _MIN_RECALL, f"round-1 recall {recall:.3f} is below {_MIN_RECALL}"
    assert precision >= _MIN_PRECISION, f"round-1 precision {precision:.3f} is below {_MIN_PRECISION}"
