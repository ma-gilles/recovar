"""Contrast do-over (``--correct-contrast``) with ``--shared_contrast_across_tilts`` on tilt series.

The first pass estimates one contrast per tilt-series particle; the do-over pass
used to switch the contrast option back to per-image ``"contrast"`` and then
multiplied its per-image estimates by the per-particle first-pass contrasts
(``(n_images,) * (n_particles,)`` -> broadcast error on real data).
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

from helpers import tiny_synthetic

from recovar import core
from recovar.commands import pipeline
from recovar.data_io import cryoem_dataset as dataset
from recovar.heterogeneity import embedding

pytestmark = pytest.mark.unit

GRID_SIZE = 8
N_TILTS = 3
N_IMAGES = 24


@pytest.fixture(scope="module")
def tiny_tilt_dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("contrast_repeat_tilt")
    files = tiny_synthetic.make_tiny_tilt_loader_files_from_simulator(
        out, grid_size=GRID_SIZE, n_images=N_IMAGES, n_tilts=N_TILTS, n_volumes=2
    )
    cryo = dataset.load_dataset(
        particles_file=files["particles_star"],
        poses_file=files["poses_pkl"],
        ctf_file=files["ctf_pkl"],
        datadir=str(Path(files["particles_star"]).parent),
        lazy=False,
        tilt_series=True,
        tilt_series_ctf="relion5",
    )
    cryo.set_radial_noise_model(np.ones(cryo.grid_size // 2 + 1, dtype=np.float32))
    return cryo


def _embed(cryo, contrast_option, basis_size=2):
    rng = np.random.default_rng(0)
    vs = cryo.volume_size
    mean = (rng.standard_normal(vs) + 1j * rng.standard_normal(vs)).astype(np.complex64)
    u = (rng.standard_normal((vs, basis_size)) + 1j * rng.standard_normal((vs, basis_size))).astype(np.complex64)
    s = np.array([2.0, 1.0], dtype=np.float32)[:basis_size]
    _, _, contrasts, _ = embedding.get_per_image_embedding(
        mean,
        u,
        s,
        basis_size,
        cryo,
        np.ones(vs, dtype=np.float32),
        1.0,
        contrast_option=contrast_option,
        compute_covariances=False,
    )
    return np.asarray(contrasts)


def test_repeat_contrast_option_keeps_shared_parameterisation():
    assert pipeline._repeat_contrast_option(True) == "contrast_shared"
    assert pipeline._repeat_contrast_option(False) == "contrast"


def test_shared_contrast_repeat_shapes_match_on_tilt_series(tiny_tilt_dataset):
    cryo = tiny_tilt_dataset
    n_particles = len(cryo.tilt_particles)
    assert cryo.n_images == N_IMAGES and n_particles == N_IMAGES // N_TILTS

    # First pass: options.contrast = "contrast_qr" + "_shared" -> one contrast per particle.
    first_pass = _embed(cryo, "contrast_qr_shared")
    assert first_pass.shape == (n_particles,)
    first_pass = first_pass / np.mean(first_pass)

    # The pre-fix do-over option ("contrast") yields per-image contrasts: this is the crash.
    per_image = _embed(cryo, "contrast")
    assert per_image.shape == (cryo.n_images,)
    with pytest.raises(ValueError):
        _ = per_image * first_pass
    with pytest.raises(ValueError, match="per-particle"):
        pipeline._combine_repeat_contrasts({4: per_image}, first_pass)

    # Fixed do-over: same per-particle parameterisation, so the product is defined.
    original_contrast = np.array(cryo.CTF_params[:, core.CTFParamIndex.CONTRAST])
    cryo.set_contrasts(first_pass)
    try:
        second = _embed(cryo, pipeline._repeat_contrast_option(True))
    finally:
        cryo.CTF_params[:, core.CTFParamIndex.CONTRAST] = original_contrast
        cryo._invalidate_halfset_cache()
    assert second.shape == (n_particles,)
    combined = pipeline._combine_repeat_contrasts({4: second}, first_pass)
    np.testing.assert_allclose(combined[4], second * first_pass)


def test_combine_repeat_contrasts_per_image_spa():
    est = {2: np.array([1.0, 2.0, 3.0]), 4: np.array([2.0, 2.0, 2.0])}
    first = np.array([0.5, 1.0, 1.5])
    out = pipeline._combine_repeat_contrasts(est, first)
    np.testing.assert_allclose(out[2], [0.5, 2.0, 4.5])
    np.testing.assert_allclose(out[4], [1.0, 2.0, 3.0])
