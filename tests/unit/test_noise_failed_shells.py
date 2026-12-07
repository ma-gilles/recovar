"""The pipeline's replacement of failed outside-mask noise shells (_resolve_failed_noise_shells)."""

import numpy as np

from recovar.commands.pipeline import _resolve_failed_noise_shells

# Radial profiles measured on 32-pixel cryo-ET site images whose solvent mask fills the box (Dogic microtubule
# sites, 2026-12): the outside-mask estimate oscillates in sign, the inside-mask bound and the image power do not.
IMAGE_PS = np.array([9.7e10, 3.0e6, 2.7e6, 2.2e6, 1.8e6, 1.8e6, 1.2e6, 9.4e5], np.float32)
UPPER = np.array([7.0e10, -2.3e7, 1.2e7, 3.0e6, 1.9e6, 1.8e6, 1.2e6, 9.0e5], np.float32)
OUTSIDE = np.array([1.0e11, -8.1e8, 1.1e8, -1.5e7, 9.4e6, -3.7e6, 7.6e6, -3.5e6], np.float32)


def test_healthy_estimate_is_unchanged():
    noise = np.array([5.0, 4.0, 3.0, 2.0], np.float32)
    out = _resolve_failed_noise_shells(noise, noise * 2, noise * 3)
    assert out.dtype == noise.dtype
    np.testing.assert_array_equal(out, noise)


def test_oscillating_estimate_is_replaced_in_every_shell_above_dc():
    capped = np.where(OUTSIDE > UPPER, UPPER, OUTSIDE)  # what the pipeline passes in
    out = _resolve_failed_noise_shells(capped, UPPER, IMAGE_PS)
    assert out.dtype == capped.dtype
    assert np.all(out > 0)
    # DC shell was positive: kept
    assert out[0] == capped[0]
    # shell 1: the bound is negative as well -> image power; other shells: bound capped by the image power
    assert out[1] == IMAGE_PS[1]
    np.testing.assert_array_equal(out[2:], np.minimum(UPPER[2:], IMAGE_PS[2:]))
    # never the old fallback of a tenth of the image power, and never above the image power
    assert np.all(out[1:] > 0.4 * IMAGE_PS[1:])
    assert np.all(out[1:] <= IMAGE_PS[1:])


def test_negative_dc_only_touches_the_dc_shell():
    noise = np.array([-3.0, 4.0, 3.0, 2.0], np.float32)
    upper = np.array([-1.0, 9.0, 9.0, 9.0], np.float32)
    ps = np.array([1e-4, 5.0, 4.0, 3.0], np.float32)
    out = _resolve_failed_noise_shells(noise, upper, ps)
    np.testing.assert_array_equal(out[1:], noise[1:])
    assert out[0] == ps[0]


def test_nan_shell_counts_as_failed():
    noise = np.array([5.0, np.nan, 3.0], np.float32)
    out = _resolve_failed_noise_shells(noise, np.array([6.0, 4.0, 3.5], np.float32), np.array([7.0, 4.5, 3.2], np.float32))
    np.testing.assert_allclose(out, [5.0, 4.0, 3.2])
