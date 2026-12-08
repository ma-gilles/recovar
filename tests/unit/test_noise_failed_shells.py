"""Replacement of failed outside-mask noise shells in ``pipeline._estimate_noise``.

The outside-mask estimator returns radial profiles that oscillate in sign when the solvent mask nearly fills a small
box. Replacing only the negative shells (formerly with ``image_PS / 10``) left alternate shells ten times too low.
"""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("jax")

from recovar.commands import pipeline

pytestmark = pytest.mark.unit

# Radial profiles measured on 32-pixel cryo-ET site images whose solvent mask fills the box (Dogic microtubule
# sites, 2026-12): the outside-mask estimate oscillates in sign, the inside-mask bound and the image power do not.
IMAGE_PS = np.array([9.7e10, 3.0e6, 2.7e6, 2.2e6, 1.8e6, 1.8e6, 1.2e6, 9.4e5], np.float32)
UPPER = np.array([7.0e10, -2.3e7, 1.2e7, 3.0e6, 1.9e6, 1.8e6, 1.2e6, 9.0e5], np.float32)
OUTSIDE = np.array([1.0e11, -8.1e8, 1.1e8, -1.5e7, 9.4e6, -3.7e6, 7.6e6, -3.5e6], np.float32)
EXPECTED = np.concatenate([[UPPER[0]], [IMAGE_PS[1]], np.minimum(UPPER[2:], IMAGE_PS[2:])]).astype(np.float32)


def _resolve(*args):
    return pipeline._resolve_failed_noise_shells(*args)


def _check_replaced_profile(out, image_ps=IMAGE_PS):
    assert np.all(out > 0)
    # never the old fallback of a tenth of the image power, and never above the image power
    assert np.all(out[1:] > 0.4 * image_ps[1:])
    assert np.all(out[1:] <= image_ps[1:])


def _run_estimate_noise(monkeypatch, outside, upper, image_ps, noise_model):
    """Run the real ``_estimate_noise`` with the estimators replaced by fixed profiles."""
    from recovar.reconstruction import noise

    if noise_model == "radial":

        def fake_outside(dataset, mask, batch_size, return_grouped=False):
            return outside, None, image_ps, None, np.atleast_2d(outside), np.atleast_2d(image_ps)

        monkeypatch.setattr(noise, "estimate_radial_noise_statistic_from_outside_mask", fake_outside)
        monkeypatch.setattr(
            noise, "estimate_radial_noise_upper_bound_from_inside_mask_v2", lambda *a, **k: (upper, None, None)
        )
    else:

        def fake_fit(dataset, mask, mean, subset, batch_size, invert_mask, disc_type="linear_interp"):
            return (outside, image_ps) if invert_mask else (upper, image_ps)

        monkeypatch.setattr(noise, "fit_noise_model_to_images", fake_fit)

    args = SimpleNamespace(new_noise_est=False, premultiplied_ctf=False, mask="sphere")
    ds = SimpleNamespace(grid_size=2 * outside.shape[-1])
    means = SimpleNamespace(combined=None)
    result = pipeline._estimate_noise(ds, means, None, 8, args, noise_model)
    return np.asarray(result["noise_var_used"])


def test_estimate_noise_replaces_oscillating_outside_mask_estimate(monkeypatch):
    out = _run_estimate_noise(monkeypatch, OUTSIDE, UPPER, IMAGE_PS, "radial")
    _check_replaced_profile(out)
    np.testing.assert_array_equal(out, EXPECTED)


def test_estimate_noise_per_tilt_replaces_each_failed_profile_only(monkeypatch):
    healthy = np.array([8.0e10, 2.0e6, 1.5e6, 1.2e6, 1.0e6, 9.0e5, 8.0e5, 7.0e5], np.float32)
    outside = np.stack([OUTSIDE, healthy])
    upper = np.stack([UPPER, healthy * 2])
    image_ps = np.stack([IMAGE_PS, healthy * 3])
    out = _run_estimate_noise(monkeypatch, outside, upper, image_ps, "radial_per_tilt")
    assert out.shape == outside.shape
    _check_replaced_profile(out[0])
    np.testing.assert_array_equal(out[0], EXPECTED)
    np.testing.assert_array_equal(out[1], healthy)


def test_healthy_estimate_is_unchanged():
    noise = np.array([5.0, 4.0, 3.0, 2.0], np.float32)
    out = _resolve(noise, noise * 2, noise * 3)
    assert out.dtype == noise.dtype
    np.testing.assert_array_equal(out, noise)


def test_oscillating_estimate_is_replaced_in_every_shell_above_dc():
    capped = np.where(OUTSIDE > UPPER, UPPER, OUTSIDE)  # what the pipeline passes in
    out = _resolve(capped, UPPER, IMAGE_PS)
    assert out.dtype == capped.dtype
    _check_replaced_profile(out)
    # DC shell was positive: kept
    assert out[0] == capped[0]
    # shell 1: the bound is negative as well -> image power; other shells: bound capped by the image power
    assert out[1] == IMAGE_PS[1]
    np.testing.assert_array_equal(out[2:], np.minimum(UPPER[2:], IMAGE_PS[2:]))


def test_negative_dc_only_touches_the_dc_shell():
    noise = np.array([-3.0, 4.0, 3.0, 2.0], np.float32)
    upper = np.array([-1.0, 9.0, 9.0, 9.0], np.float32)
    ps = np.array([1e-4, 5.0, 4.0, 3.0], np.float32)
    out = _resolve(noise, upper, ps)
    np.testing.assert_array_equal(out[1:], noise[1:])
    assert out[0] == ps[0]


def test_nan_shell_counts_as_failed():
    noise = np.array([5.0, np.nan, 3.0], np.float32)
    out = _resolve(noise, np.array([6.0, 4.0, 3.5], np.float32), np.array([7.0, 4.5, 3.2], np.float32))
    np.testing.assert_allclose(out, [5.0, 4.0, 3.2])


def test_one_dimensional_bound_broadcasts_over_profiles():
    noise = np.stack([np.array([5.0, -1.0, 3.0], np.float32), np.array([5.0, 4.0, 3.0], np.float32)])
    out = _resolve(noise, np.array([6.0, 4.0, 3.5], np.float32), np.array([7.0, 4.5, 3.2], np.float32))
    np.testing.assert_allclose(out, [[5.0, 4.0, 3.2], [5.0, 4.0, 3.0]])
