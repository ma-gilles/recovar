# Dependency-gated imports follow pytest.importorskip.
# ruff: noqa: E402
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from recovar.heterogeneity import adaptive_kernel_discretization as akd
from recovar.heterogeneity import ppca

pytestmark = pytest.mark.unit


def test_batch_vec_and_unvec_roundtrip_real():
    x = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3)
    v = akd.batch_vec(x)
    x_rt = akd.batch_unvec(v)
    assert v.shape == (2, 9)
    assert x_rt.shape == x.shape
    assert np.allclose(x_rt, x)


def test_batch_vec_and_unvec_roundtrip_complex():
    rng = np.random.default_rng(0)
    xr = rng.normal(size=(4, 2, 2)).astype(np.float32)
    xi = rng.normal(size=(4, 2, 2)).astype(np.float32)
    x = xr + 1j * xi
    v = akd.batch_vec(x)
    x_rt = akd.batch_unvec(v)
    assert v.shape == (4, 4)
    assert x_rt.shape == x.shape
    assert np.allclose(x_rt, x)


# ---------------------------------------------------------------------------
# ppca module tests — M_step_batch, M_step (EM requires full dataset)
# ---------------------------------------------------------------------------


def test_M_step_batch_runs_and_accumulates():
    """Verify M_step_batch runs without shape errors and accumulates non-trivially."""
    from recovar import core

    rng = np.random.default_rng(10)
    grid_size = 4
    image_shape = (grid_size, grid_size)
    volume_shape = (grid_size, grid_size, grid_size)
    volume_size = int(np.prod(volume_shape))
    n_images = 3
    basis_size = 2
    voxel_size = 1.0

    n_pixels = int(np.prod(image_shape))
    images = (rng.normal(size=(n_images, n_pixels)) + 1j * rng.normal(size=(n_images, n_pixels))).astype(np.complex64)
    # Realistic CTF params: DFU, DFV, DFANG, VOLT, CS, W, PHASE_SHIFT, BFACTOR, CONTRAST
    CTF_params = np.zeros((n_images, 9), dtype=np.float32)
    CTF_params[:, 0] = 15000.0  # DFU (Angstrom)
    CTF_params[:, 1] = 15000.0  # DFV (Angstrom)
    CTF_params[:, 3] = 300.0  # VOLT (kV)
    CTF_params[:, 4] = 2.7  # CS (mm)
    CTF_params[:, 5] = 0.1  # W (amplitude contrast)
    CTF_params[:, 8] = 1.0  # CONTRAST
    rotation_matrices = np.tile(np.eye(3, dtype=np.float32), (n_images, 1, 1))
    translations = np.zeros((n_images, 2), dtype=np.float32)
    noise_variance = np.ones((n_images, n_pixels), dtype=np.float32)

    latent_means = rng.normal(size=(n_images, basis_size)).astype(np.float32)
    latent_covs = np.tile(np.eye(basis_size, dtype=np.float32), (n_images, 1, 1)) * 0.1

    lhs = jnp.zeros((volume_size, basis_size * basis_size), dtype=np.complex64)
    rhs = jnp.zeros((volume_size, basis_size), dtype=np.complex64)

    lhs_out, rhs_out = ppca.M_step_batch(
        images,
        lhs,
        rhs,
        latent_means,
        latent_covs,
        CTF_params,
        rotation_matrices,
        translations,
        image_shape,
        volume_shape,
        grid_size,
        voxel_size,
        noise_variance,
        core.CTFEvaluator(),
    )

    assert lhs_out.shape == (volume_size, basis_size * basis_size)
    assert rhs_out.shape == (volume_size, basis_size)
    assert np.all(np.isfinite(np.asarray(lhs_out)))
    assert np.all(np.isfinite(np.asarray(rhs_out)))
    # At least some voxels should have non-zero accumulations
    assert np.any(np.asarray(lhs_out) != 0)
    assert np.any(np.asarray(rhs_out) != 0)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# E_M_step_batch_half equivalence tests
# ---------------------------------------------------------------------------


def _make_em_step_test_data(rng, grid_size=8, n_images=5, basis_size=3, float_dtype=np.float32):
    """Build inputs for E_M_step_batch / E_M_step_batch_half comparison."""
    import recovar.core.fourier_transform_utils as ftu
    from recovar import core

    complex_dtype = np.complex64 if float_dtype == np.float32 else np.complex128

    image_shape = (grid_size, grid_size)
    volume_shape = (grid_size, grid_size, grid_size)
    volume_size = int(np.prod(volume_shape))
    half_volume_shape = ftu.volume_shape_to_half_volume_shape(volume_shape)
    half_volume_size = int(np.prod(half_volume_shape))
    n_pixels = int(np.prod(image_shape))
    half_image_shape = ftu.image_shape_to_half_image_shape(image_shape)
    half_image_size = int(np.prod(half_image_shape))
    voxel_size = 1.0

    # Random Hermitian-symmetric images (real in real space)
    real_imgs = rng.normal(size=(n_images, grid_size, grid_size)).astype(float_dtype)
    images_full = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(real_imgs), norm="backward"), axes=(-2, -1))
    images_full = images_full.reshape(n_images, n_pixels).astype(complex_dtype)

    # Convert to half
    images_half = np.asarray(ftu.full_image_to_half_image(jnp.array(images_full), image_shape))

    # Random mean volume (Hermitian symmetric)
    real_vol = rng.normal(size=volume_shape).astype(float_dtype)
    mean_full = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(real_vol), norm="backward"))
    mean_full = mean_full.reshape(volume_size).astype(complex_dtype)

    # Random W volumes (Hermitian symmetric)
    W_real = rng.normal(size=(basis_size, *volume_shape)).astype(float_dtype)
    W_full_list = []
    for k in range(basis_size):
        wk = np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(W_real[k]), norm="backward"))
        W_full_list.append(wk.reshape(volume_size).astype(complex_dtype))
    W_full = np.stack(W_full_list, axis=1)  # (volume_size, basis_size)

    W_half = np.asarray(
        ftu.full_volume_to_half_volume(jnp.array(W_full.T), volume_shape).T
    )  # (half_volume_size, basis_size)

    # CTF params
    CTF_params = np.zeros((n_images, 9), dtype=float_dtype)
    CTF_params[:, 0] = 15000.0 + rng.uniform(-2000, 2000, n_images)
    CTF_params[:, 1] = 15000.0 + rng.uniform(-2000, 2000, n_images)
    CTF_params[:, 3] = 300.0
    CTF_params[:, 4] = 2.7
    CTF_params[:, 5] = 0.1
    CTF_params[:, 8] = 1.0

    # Random rotations (use small perturbations from identity)
    rotation_matrices = np.tile(np.eye(3, dtype=float_dtype), (n_images, 1, 1))
    for i in range(n_images):
        angle = rng.uniform(-0.3, 0.3)
        c, s = np.cos(angle), np.sin(angle)
        rotation_matrices[i, 0, 0] = c
        rotation_matrices[i, 0, 1] = -s
        rotation_matrices[i, 1, 0] = s
        rotation_matrices[i, 1, 1] = c

    translations = rng.uniform(-0.5, 0.5, (n_images, 2)).astype(float_dtype)

    # Use per-image (not per-pixel) noise variance so it is trivially
    # Hermitian-symmetric — required by the rfft-weighted inner products.
    nv_per_image = (1.0 + 0.5 * rng.uniform(size=(n_images, 1))).astype(float_dtype)
    noise_variance = np.broadcast_to(nv_per_image, (n_images, n_pixels)).copy()
    noise_variance_half = np.broadcast_to(nv_per_image, (n_images, half_image_size)).copy()

    ctf_evaluator = core.CTFEvaluator()

    return dict(
        images_full=images_full,
        images_half=images_half,
        mean_full=mean_full,
        W_full=W_full,
        W_half=W_half,
        CTF_params=CTF_params,
        rotation_matrices=rotation_matrices,
        translations=translations,
        noise_variance=noise_variance,
        noise_variance_half=noise_variance_half,
        ctf_evaluator=ctf_evaluator,
        image_shape=image_shape,
        volume_shape=volume_shape,
        volume_size=volume_size,
        half_volume_size=half_volume_size,
        grid_size=grid_size,
        voxel_size=voxel_size,
        n_images=n_images,
        basis_size=basis_size,
        float_dtype=float_dtype,
        complex_dtype=complex_dtype,
    )


def test_rfft_weights_shape_and_values():
    """Verify linalg.rfft2_hermitian_weights has correct shape and DC/Nyquist = 1."""
    from recovar.core.linalg import rfft2_hermitian_weights

    # Even grid — returns sqrt(w), so values are {1, sqrt(2)}
    sw = np.asarray(rfft2_hermitian_weights((8, 8)))
    assert sw.shape == (8 * 5,)
    w = sw**2  # recover raw weights
    w2d = w.reshape(8, 5)
    np.testing.assert_allclose(w2d[:, 0], 1.0)  # DC column
    np.testing.assert_allclose(w2d[:, -1], 1.0)  # Nyquist column
    np.testing.assert_allclose(w2d[:, 1:-1], 2.0)

    # Odd grid
    sw_odd = np.asarray(rfft2_hermitian_weights((7, 7)))
    assert sw_odd.shape == (7 * 4,)
    w_odd = sw_odd**2
    w_odd_2d = w_odd.reshape(7, 4)
    np.testing.assert_allclose(w_odd_2d[:, 0], 1.0)
    np.testing.assert_allclose(w_odd_2d[:, 1:], 2.0)


def test_rfft_weights_inner_product_equivalence():
    """Verify weighted half-image dot product matches full-image dot product."""
    import recovar.core.fourier_transform_utils as ftu

    rng = np.random.default_rng(42)
    grid_size = 8
    image_shape = (grid_size, grid_size)
    n_pixels = grid_size * grid_size

    # Hermitian-symmetric vectors (from real signals)
    x_real = rng.normal(size=(grid_size, grid_size)).astype(np.float32)
    y_real = rng.normal(size=(grid_size, grid_size)).astype(np.float32)
    x_full = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x_real))).reshape(n_pixels).astype(np.complex64)
    y_full = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(y_real))).reshape(n_pixels).astype(np.complex64)

    x_half = np.asarray(ftu.full_image_to_half_image(jnp.array(x_full), image_shape))
    y_half = np.asarray(ftu.full_image_to_half_image(jnp.array(y_full), image_shape))

    from recovar.core.linalg import half_spectrum_last_axis_weights

    w_1d = np.asarray(half_spectrum_last_axis_weights(image_shape[1]))
    rfft_w = np.tile(w_1d, (image_shape[0], 1)).reshape(-1)

    dot_full = np.sum(np.conj(x_full) * y_full).real
    dot_half = np.sum(rfft_w * (np.conj(x_half) * y_half).real)

    np.testing.assert_allclose(dot_half, dot_full, rtol=1e-5)


def test_unpack_tri_to_full_roundtrip():
    """Verify packing to upper-tri and unpacking recovers the original."""
    from recovar.ppca.ppca import unpack_tri_to_full

    rng = np.random.default_rng(99)
    q = 4
    n = 10
    # Symmetric matrices
    A = rng.normal(size=(n, q, q)).astype(np.float32)
    A = (A + A.transpose(0, 2, 1)) / 2
    tri_i, tri_j = np.triu_indices(q)
    packed = A[:, tri_i, tri_j]
    recovered = np.asarray(unpack_tri_to_full(jnp.array(packed), q))
    np.testing.assert_allclose(recovered, A, atol=1e-6)


@pytest.mark.gpu
def test_E_M_step_batch_half_shapes(gpu_device):
    """Verify shapes through the CUDA per-image backprojection path."""
    assert jax.devices()[0] == gpu_device, "Run this native test with a GPU default backend"
    from recovar.ppca.ppca import E_M_step_batch_half, _tri_size

    rng = np.random.default_rng(123)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=4, basis_size=2)
    tri_sz = _tri_size(d["basis_size"])

    lhs_init = jnp.zeros((d["half_volume_size"], tri_sz), dtype=np.float32)
    rhs_init = jnp.zeros((d["half_volume_size"], d["basis_size"]), dtype=np.complex64)

    lhs, rhs, ez, smz, ll, ll_pi, _mc, _mll, _rp, _nb = E_M_step_batch_half(
        d["images_half"],
        lhs_init,
        rhs_init,
        d["mean_full"],
        d["W_half"],
        d["CTF_params"],
        d["rotation_matrices"],
        d["translations"],
        d["image_shape"],
        d["volume_shape"],
        d["grid_size"],
        d["voxel_size"],
        d["noise_variance_half"],
        d["ctf_evaluator"],
        compute_ll=True,
    )

    assert lhs.shape == (d["half_volume_size"], tri_sz)
    assert rhs.shape == (d["half_volume_size"], d["basis_size"])
    assert ez.shape == (d["n_images"], d["basis_size"])
    assert smz.shape == (d["n_images"], d["basis_size"], d["basis_size"])
    assert ll.shape == ()
    assert np.all(np.isfinite(np.asarray(lhs)))
    assert np.all(np.isfinite(np.asarray(rhs)))
    assert np.all(np.isfinite(np.asarray(ez)))
    assert np.all(np.isfinite(np.asarray(ll)))


def test_prepare_mean_estimate_for_slicing_cubic_matches_explicit_coefficients():
    """Cubic mean preparation must match an explicit spline prefilter."""
    from recovar import core
    from recovar.ppca.ppca import _prepare_mean_estimate_for_slicing

    rng = np.random.default_rng(124)
    grid_size = 8
    image_shape = (grid_size, grid_size)
    volume_shape = (grid_size, grid_size, grid_size)

    real_vol = rng.normal(size=volume_shape).astype(np.float32)
    mean_full = (
        np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(real_vol), norm="backward")).reshape(-1).astype(np.complex64)
    )
    rotations = np.tile(np.eye(3, dtype=np.float32), (1, 1, 1))

    prepared = _prepare_mean_estimate_for_slicing(
        jnp.array(mean_full),
        jnp.array(mean_full),
        volume_shape,
        "cubic",
    )
    manual = core.precompute_cubic_coefficients(jnp.array(mean_full), volume_shape)
    np.testing.assert_allclose(np.asarray(prepared), np.asarray(manual), atol=1e-6, rtol=1e-6)

    prepared_proj = np.asarray(
        core.slice_volume(prepared, rotations, image_shape, volume_shape, "cubic", half_image=True)
    )
    manual_proj = np.asarray(core.slice_volume(manual, rotations, image_shape, volume_shape, "cubic", half_image=True))
    raw_proj = np.asarray(
        core.slice_volume(jnp.array(mean_full), rotations, image_shape, volume_shape, "cubic", half_image=True)
    )

    np.testing.assert_allclose(prepared_proj, manual_proj, atol=1e-5, rtol=1e-5)
    assert not np.allclose(raw_proj, prepared_proj, atol=1e-2, rtol=1e-2)


def test_prepare_mean_estimate_for_slicing_keeps_precomputed_cubic_coefficients():
    """Passing precomputed cubic coefficients must remain a no-op."""
    from recovar import core
    from recovar.ppca.ppca import _prepare_mean_estimate_for_slicing

    rng = np.random.default_rng(125)
    volume_shape = (8, 8, 8)
    real_vol = rng.normal(size=volume_shape).astype(np.float32)
    mean_full = (
        np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(real_vol), norm="backward")).reshape(-1).astype(np.complex64)
    )

    coeffs = core.precompute_cubic_coefficients(jnp.array(mean_full), volume_shape)
    prepared = _prepare_mean_estimate_for_slicing(coeffs, None, volume_shape, "cubic")
    np.testing.assert_allclose(np.asarray(prepared), np.asarray(coeffs), atol=1e-6, rtol=1e-6)


@pytest.mark.gpu
def test_E_M_step_batch_half_contrast_rhs_uses_basis_adjoint(monkeypatch, gpu_device):
    """Contrast RHS backprojection must use the basis adjoint exactly once."""
    assert jax.devices()[0] == gpu_device, "Run this native test with a GPU default backend"
    import recovar.core.fourier_transform_utils as ftu
    from recovar import core
    from recovar.ppca import ppca as ppca_mod

    rng = np.random.default_rng(126)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=3, basis_size=1)
    tri_sz = ppca_mod._tri_size(d["basis_size"])
    mean_coeffs = core.precompute_cubic_coefficients(jnp.array(d["mean_full"]), d["volume_shape"])

    calls = []

    def fake_batch_adjoint_slice_volume(
        slices,
        rotation_matrices,
        image_shape,
        volume_shape,
        disc_type,
        half_image=False,
        half_volume=False,
        max_r=None,
    ):
        del rotation_matrices, image_shape, max_r
        calls.append((disc_type, half_image, half_volume))
        out_shape = ftu.volume_shape_to_half_volume_shape(volume_shape) if half_volume else volume_shape
        out_size = int(np.prod(out_shape))
        return jnp.zeros((slices.shape[0], out_size), dtype=slices.dtype)

    monkeypatch.setattr(ppca_mod.core, "batch_adjoint_slice_volume", fake_batch_adjoint_slice_volume)

    ppca_mod.E_M_step_batch_half(
        d["images_half"],
        jnp.zeros((d["half_volume_size"], tri_sz), dtype=np.float32),
        jnp.zeros((d["half_volume_size"], d["basis_size"]), dtype=np.complex64),
        mean_coeffs,
        d["W_half"],
        d["CTF_params"],
        d["rotation_matrices"],
        d["translations"],
        d["image_shape"],
        d["volume_shape"],
        d["grid_size"],
        d["voxel_size"],
        d["noise_variance_half"],
        d["ctf_evaluator"],
        compute_ll=False,
        disc_type_mean="cubic",
        disc_type="linear_interp",
        compute_stats=True,
        contrast_mode="marginalize",
        contrast_grid=jnp.array(np.linspace(0.5, 1.5, 5), dtype=np.float32),
        eigenvalues=jnp.ones(d["basis_size"], dtype=np.float32),
        contrast_mean=1.0,
        contrast_variance=0.3**2,
    )

    assert calls == [("linear_interp", True, True)]


@pytest.mark.parametrize("assignment", [None, np.array([0, 0, 1, 1, 1])])
def test_posteriors_rotate_into_the_orthonormalised_basis(assignment):
    """``W z`` must equal ``U diag(sqrt(s)) z'`` for the posteriors the EM returns."""
    from recovar.core import fourier_transform_utils as ftu
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(7)
    volume_shape = (6, 6, 6)
    q = 5
    W_real = rng.standard_normal((q, *volume_shape)).astype(np.float32)
    W_half = np.asarray(ftu.get_dft3_real(jnp.asarray(W_real))).reshape(q, -1).T
    if assignment is None:
        U_real, eigenvalues, Vt = ppca_impl._orthonormalize_W_to_basis(W_half, volume_shape)
    else:
        U_real, eigenvalues, Vt = ppca_impl._orthonormalize_W_to_basis_multimask(W_half, volume_shape, assignment)
        assert np.all(Vt[:2, 2:] == 0) and np.all(Vt[2:, :2] == 0)

    z = rng.standard_normal((4, q)).astype(np.float32)
    second = np.einsum("ni,nj->nij", z, z) + np.eye(q, dtype=np.float32)[None]
    z_rot, second_rot = ppca_impl._rotate_posteriors_to_basis(z, second, Vt)

    scaled_basis = U_real.reshape(q, -1).T * np.sqrt(eigenvalues)[None, :]
    loadings = W_real.reshape(q, -1).T
    np.testing.assert_allclose(scaled_basis @ z_rot.T, loadings @ z.T, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.einsum("va,nab,wb->nvw", scaled_basis[:20], second_rot, scaled_basis[:20]),
        np.einsum("va,nab,wb->nvw", loadings[:20], second, loadings[:20]),
        rtol=1e-3,
        atol=1e-3,
    )


def test_E_M_step_batch_half_returns_latent_second_moment_under_contrast(monkeypatch):
    """With a contrast model the returned second moment is E[z z^T | y], not E[c^2 z z^T | y]."""
    from recovar.ppca import contrast_posterior
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(56)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=3, basis_size=2)
    n, q = 3, 2
    latent = jnp.asarray(np.tile(2.0 * np.eye(q, dtype=np.float32), (n, 1, 1)))
    weighted = jnp.asarray(np.tile(5.0 * np.eye(q, dtype=np.float32), (n, 1, 1)))

    def fake_solve(**_kwargs):
        zeros = jnp.zeros((n, q), dtype=jnp.float32)
        return contrast_posterior.LatentPosteriorResult(
            mean_z=zeros,
            cov_z=latent,
            second_moment_z=latent,
            mean_c=jnp.ones(n),
            second_moment_c=jnp.ones(n),
            mean_cz=zeros,
            mean_c2z=zeros,
            second_moment_czz=weighted,
            contrast_nodes=jnp.ones(1),
            contrast_weights_posterior=jnp.ones((n, 1)),
            best_contrast=jnp.ones(n),
            profile_scores=None,
            marginal_ll=jnp.zeros(n),
        )

    monkeypatch.setattr(contrast_posterior, "solve_latent_posterior", fake_solve)
    tri_sz = ppca_impl._tri_size(q)
    out = ppca_impl.E_M_step_batch_half(
        d["images_half"],
        jnp.zeros((d["half_volume_size"], tri_sz), dtype=np.float32),
        jnp.zeros((d["half_volume_size"], q), dtype=np.complex64),
        d["mean_full"],
        d["W_half"],
        d["CTF_params"],
        d["rotation_matrices"],
        d["translations"],
        d["image_shape"],
        d["volume_shape"],
        d["grid_size"],
        d["voxel_size"],
        d["noise_variance_half"],
        d["ctf_evaluator"],
        compute_ll=True,
        compute_stats=False,
        contrast_mode="marginalize",
        contrast_grid=jnp.ones(1),
        contrast_weights=jnp.ones(1),
    )
    np.testing.assert_array_equal(np.asarray(out[3]), np.asarray(latent))


def test_E_M_step_batch_half_no_stats():
    """Verify compute_stats=False skips LHS/RHS accumulation."""
    from recovar.ppca.ppca import E_M_step_batch_half, _tri_size

    rng = np.random.default_rng(55)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=3, basis_size=2)
    tri_sz = _tri_size(d["basis_size"])

    lhs_init = jnp.zeros((d["half_volume_size"], tri_sz), dtype=np.float32)
    rhs_init = jnp.zeros((d["half_volume_size"], d["basis_size"]), dtype=np.complex64)

    lhs, rhs, ez, smz, ll, _, _mc, _mll, _rp, _nb = E_M_step_batch_half(
        d["images_half"],
        lhs_init,
        rhs_init,
        d["mean_full"],
        d["W_half"],
        d["CTF_params"],
        d["rotation_matrices"],
        d["translations"],
        d["image_shape"],
        d["volume_shape"],
        d["grid_size"],
        d["voxel_size"],
        d["noise_variance_half"],
        d["ctf_evaluator"],
        compute_ll=True,
        compute_stats=False,
    )

    # LHS/RHS should remain zero
    np.testing.assert_array_equal(np.asarray(lhs), 0.0)
    np.testing.assert_array_equal(np.asarray(rhs), 0.0)
    # But E-step should still produce non-trivial results
    assert np.any(np.asarray(ez) != 0)
    assert np.isfinite(float(ll.real))


def test_iter_processed_batches_half_packs_whole_tilt_series_particles():
    from recovar.ppca import ppca as ppca_impl

    class _Dataset:
        tilt_series_flag = True

        def __init__(self):
            self.calls = []

        def iter_batches(self, batch_size, **kwargs):
            self.calls.append((batch_size, kwargs))
            yield (np.zeros((5, 4)), "rot", "trans", "ctf", None, np.array([7, 7, 3, 3, 3]), np.arange(5))

        def process_images_half(self, batch, apply_image_mask):
            return batch

    dataset = _Dataset()
    (batch,) = list(ppca_impl._iter_processed_batches_half(dataset, 200))
    assert dataset.calls == [(200, {"by_image": False, "pack_groups": True})]
    assert len(batch) == 5
    np.testing.assert_array_equal(batch[4], np.arange(5))

    dataset.tilt_series_flag = False
    list(ppca_impl._iter_processed_batches_half(dataset, 200))
    assert dataset.calls[-1] == (200, {"by_image": True, "pack_groups": False})


def test_em_return_posterior_info_exposes_mean_c(monkeypatch):
    from recovar.ppca import ppca as ppca_impl

    halfset_stub = SimpleNamespace(
        volume_shape=(2, 2, 2),
        volume_size=8,
        grid_size=2,
    )
    fake_dataset = SimpleNamespace(
        volume_shape=(2, 2, 2),
        volume_size=8,
        grid_size=2,
        image_shape=(2, 2),
        materialize_halfset_datasets=lambda: [halfset_stub, halfset_stub],
    )
    W_initial = np.ones((8, 2), dtype=np.float32)
    W_prior = np.ones((8, 2), dtype=np.float32)

    def _fake_em_step_half(*_args, **_kwargs):
        return (
            np.ones((8, 2), dtype=np.complex64),
            np.array([[1.0, 2.0]], dtype=np.float32),
            np.array([np.eye(2, dtype=np.float32) * 3.0]),
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([0.1, 0.2], dtype=np.float32),
            10.0,
            8.0,
            2.0,
            np.array([1.3], dtype=np.float32),
            5.0,  # neg_marginal_ll
            np.zeros(4, dtype=np.float32),  # residual_power_sum
            1,  # n_images_total
        )

    monkeypatch.setattr(ppca_impl, "EM_step_half", _fake_em_step_half)

    U, S, W, expected_zs, second_moment_zs, iteration_data, posterior_info = ppca_impl.EM(
        fake_dataset,
        np.zeros(8, dtype=np.complex64),
        W_initial,
        W_prior,
        EM_iter=1,
        return_iteration_data=True,
        return_posterior_info=True,
        contrast_mode="marginalize",
    )

    assert U.shape == (8, 2)
    assert S.shape == (2,)
    assert W.shape == (8, 2)
    # The posteriors come back in the coordinates of the returned basis: W z = U diag(sqrt(S)) z'.
    scaled_basis = np.asarray(U) * np.sqrt(np.asarray(S))[None, :]
    W_out = np.asarray(W)
    np.testing.assert_allclose(scaled_basis @ expected_zs[0], W_out @ np.array([1.0, 2.0]), atol=1e-5)
    np.testing.assert_allclose(
        scaled_basis @ second_moment_zs[0] @ np.conj(scaled_basis).T,
        W_out @ (3.0 * np.eye(2)) @ np.conj(W_out).T,
        atol=1e-4,
    )
    assert iteration_data[0]["Iteration"] == 0
    np.testing.assert_allclose(posterior_info["mean_c"], np.array([1.3], dtype=np.float32))


def test_shell_averaged_loading_covariance_is_the_inverse_precision_times_the_support_fraction():
    import recovar.core.fourier_transform_utils as ftu
    from recovar.ppca import ppca as ppca_impl

    volume_shape, image_shape, q = (8, 8, 8), (8, 8), 2
    half_volume_size = int(np.prod(ftu.volume_shape_to_half_volume_shape(volume_shape)))
    # Precision 3 I from the data (upper triangle packed as (0,0), (0,1), (1,1)) plus 1 from the prior.
    lhs_tri = jnp.asarray(np.tile(np.array([3.0, 0.0, 3.0], dtype=np.float32), (half_volume_size, 1)))
    reg = jnp.ones((half_volume_size, q), dtype=np.float32)

    cov = ppca_impl._shell_averaged_loading_covariance(
        lhs_tri, reg, volume_shape, image_shape, q, np.array([0.25, 1.0])
    )

    assert cov.shape == (ppca_impl._n_loading_covariance_shells(image_shape), q, q)
    expected = np.diag([0.25, 1.0]) / 4.0
    np.testing.assert_allclose(np.asarray(cov), np.tile(expected, (cov.shape[0], 1, 1)), rtol=1e-6, atol=1e-7)


def test_shell_averaged_loading_covariance_returns_each_component_posterior_over_prior_variance():
    import recovar.core.fourier_transform_utils as ftu
    from recovar.ppca import ppca as ppca_impl

    volume_shape, image_shape, q = (8, 8, 8), (8, 8), 2
    half_volume_size = int(np.prod(ftu.volume_shape_to_half_volume_shape(volume_shape)))
    lhs_tri = jnp.asarray(np.tile(np.array([3.0, 0.0, 3.0], dtype=np.float32), (half_volume_size, 1)))
    # Prior precisions 1 and 2: posterior variances 1/4 and 1/5, over prior variances 1 and 1/2.
    reg = jnp.asarray(np.tile(np.array([1.0, 2.0], dtype=np.float32), (half_volume_size, 1)))

    cov, prior_fraction = ppca_impl._shell_averaged_loading_covariance(
        lhs_tri, reg, volume_shape, image_shape, q, np.array([0.25, 1.0]), return_prior_fraction=True
    )

    n_shells = ppca_impl._n_loading_covariance_shells(image_shape)
    np.testing.assert_allclose(np.asarray(cov)[:, [0, 1], [0, 1]], np.tile([0.25 / 4, 1 / 5], (n_shells, 1)), rtol=1e-6)
    # The support fraction scales the covariance but not the fraction: it cancels against the prior's.
    shells_with_voxels = np.unique(_half_volume_shells(ppca_impl, volume_shape, n_shells))
    np.testing.assert_allclose(
        np.asarray(prior_fraction)[shells_with_voxels], np.tile([0.25, 0.4], (shells_with_voxels.size, 1)), rtol=1e-6
    )


def test_support_fraction_per_component_follows_the_mask_assignment():
    from recovar.ppca import ppca as ppca_impl

    whole = np.ones((4, 4, 4), dtype=np.float32)
    half = whole.copy()
    half[2:] = 0.0
    np.testing.assert_allclose(ppca_impl._support_fraction_per_component(half, None, None, 3), [0.5, 0.5, 0.5])
    fractions = ppca_impl._support_fraction_per_component(whole, np.stack([whole, half]), np.array([0, 1, 1]), 3)
    np.testing.assert_allclose(fractions, [1.0, 0.5, 0.5])


def test_loading_covariance_latent_precision_weights_each_shell_by_the_ctf_power():
    from recovar.ppca import ppca as ppca_impl

    image_shape = (8, 8)
    n_half_pixels = 8 * 5
    n_shells = ppca_impl._n_loading_covariance_shells(image_shape)
    block = np.array([[2.0, 1.0], [1.0, 3.0]], dtype=np.float32)
    ctf_squared = np.ones((2, n_half_pixels), dtype=np.float32)
    ctf_squared[1] *= 0.5

    # The same covariance in every shell: the sum of CTF^2 over the full image multiplies it.
    everywhere = jnp.asarray(np.tile(block, (n_shells, 1, 1)))
    added = np.asarray(
        ppca_impl._loading_covariance_latent_precision(jnp.asarray(ctf_squared), everywhere, image_shape)
    )
    np.testing.assert_allclose(added[0], 64.0 * block, rtol=1e-6)
    np.testing.assert_allclose(added[1], 32.0 * block, rtol=1e-6)

    # Covariance only at zero frequency: one pixel contributes.
    origin_only = np.zeros((n_shells, 2, 2), dtype=np.float32)
    origin_only[0] = block
    added = np.asarray(
        ppca_impl._loading_covariance_latent_precision(jnp.asarray(ctf_squared), jnp.asarray(origin_only), image_shape)
    )
    np.testing.assert_allclose(added[0], block, rtol=1e-6)
    np.testing.assert_allclose(added[1], 0.5 * block, rtol=1e-6)


def test_loading_covariance_latent_precision_matches_the_expectation_over_loadings_on_the_full_image():
    """Independent reference on the full image grid: draw the slices of the loadings with the
    shell covariance and average their Gram matrix; nothing of the half-image layout is used."""
    from recovar.core import fourier_transform_utils as ftu
    from recovar.ppca import ppca as ppca_impl

    image_shape = (8, 8)
    n_shells = ppca_impl._n_loading_covariance_shells(image_shape)
    rng = np.random.default_rng(3)
    factors = rng.normal(size=(n_shells, 2, 2))
    cov_shell = np.einsum("sik,sjk->sij", factors, factors).astype(np.float32)

    # CTF^2 / sigma^2 of a real image is unchanged by p -> -p.
    freq = np.asarray(ftu.get_k_coordinate_of_each_pixel(image_shape, voxel_size=1.0, scaled=False)).reshape(-1, 2)
    radius = np.linalg.norm(freq, axis=-1)
    angle = np.arctan2(freq[:, 1], freq[:, 0])
    ctf_squared_full = (1.0 + 0.5 * np.cos(0.7 * radius)) * (1.0 + 0.3 * np.cos(2.0 * angle))
    shell = np.clip(np.round(radius).astype(int), 0, n_shells - 1)

    # E[W^H C^2 W] - E[W]^H C^2 E[W] for slices w(p) with Cov(w(p)) = cov_shell[shell(p)], by Monte Carlo
    # on the full grid (real loadings in real space: w(-p) = conj(w(p)), which leaves |.|^2 sums alone).
    chol = np.linalg.cholesky(cov_shell.astype(np.float64) + 1e-9 * np.eye(2))
    n_draws = 20000
    draws = np.einsum("pik,npk->npi", chol[shell], rng.normal(size=(n_draws, radius.size, 2)))
    monte_carlo = np.einsum("p,npi,npj->ij", ctf_squared_full, draws, draws) / n_draws
    exact = np.einsum("p,pij->ij", ctf_squared_full, cov_shell[shell].astype(np.float64))
    np.testing.assert_allclose(monte_carlo, exact, rtol=0.03)

    ctf_squared_half = ftu.full_image_to_half_image(jnp.asarray(ctf_squared_full, dtype=jnp.float32)[None], image_shape)
    added = np.asarray(
        ppca_impl._loading_covariance_latent_precision(ctf_squared_half, jnp.asarray(cov_shell), image_shape)
    )
    np.testing.assert_allclose(added[0], exact, rtol=1e-5)


def test_E_M_step_batch_half_adds_the_loading_covariance_to_the_latent_precision():
    """With zero mean loadings the latent posterior is N(0, (I + added precision)^-1)."""
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(57)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=3, basis_size=2)
    q = 2
    tri_sz = ppca_impl._tri_size(q)
    n_shells = ppca_impl._n_loading_covariance_shells(d["image_shape"])
    cov_shell = jnp.asarray(
        np.tile(np.array([[0.1, 0.025], [0.025, 0.05]], dtype=np.float32), (n_shells, 1, 1))
        * np.linspace(1.0, 0.2, n_shells, dtype=np.float32)[:, None, None]
    )
    moments = {}
    out = ppca_impl.E_M_step_batch_half(
        d["images_half"],
        jnp.zeros((d["half_volume_size"], tri_sz), dtype=np.float32),
        jnp.zeros((d["half_volume_size"], q), dtype=np.complex64),
        d["mean_full"],
        jnp.zeros_like(d["W_half"]),
        d["CTF_params"],
        d["rotation_matrices"],
        d["translations"],
        d["image_shape"],
        d["volume_shape"],
        d["grid_size"],
        d["voxel_size"],
        d["noise_variance_half"],
        d["ctf_evaluator"],
        compute_ll=False,
        compute_stats=False,
        loading_cov_shell=cov_shell,
        moments_out=moments,
    )

    ctf_squared = (
        d["ctf_evaluator"](d["CTF_params"], d["image_shape"], d["voxel_size"], half_image=True) ** 2
        / d["noise_variance_half"]
    )
    added = np.asarray(ppca_impl._loading_covariance_latent_precision(ctf_squared, cov_shell, d["image_shape"]))
    assert np.all(np.trace(added, axis1=1, axis2=2) > 0.1)
    np.testing.assert_allclose(np.asarray(out[2]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.asarray(out[3]).real, np.linalg.inv(np.eye(q)[None] + added), rtol=1e-4)
    # No contrast model: E[c^2 | y] = 1.
    np.testing.assert_array_equal(np.asarray(moments["second_moment_c"]), 1.0)


def test_em_loading_uncertainty_learns_the_contrast_prior_and_does_not_rescale(monkeypatch):
    from recovar.ppca import ppca as ppca_impl

    halfset_stub = SimpleNamespace(volume_shape=(2, 2, 2), volume_size=8, grid_size=2)
    fake_dataset = SimpleNamespace(
        volume_shape=(2, 2, 2),
        volume_size=8,
        grid_size=2,
        image_shape=(2, 2),
        materialize_halfset_datasets=lambda: [halfset_stub, halfset_stub],
    )
    cov_shell = jnp.full((4, 2, 2), 0.5, dtype=jnp.float32)
    calls = []

    def _fake_em_step_half(*_args, **kwargs):
        calls.append(
            {k: kwargs[k] for k in ("contrast_mode", "contrast_mean", "contrast_variance", "loading_cov_shell")}
        )
        # E[c | y] = 1.3 and E[c^2 | y] = 1.73 for the one image: E[(c - 1)^2 | y] = 0.13.
        kwargs["extras_out"]["second_moment_c"] = np.array([1.73], dtype=np.float32)
        kwargs["extras_out"]["loading_cov_shell"] = cov_shell
        return (
            np.ones((8, 2), dtype=np.complex64),
            np.array([[1.0, 2.0]], dtype=np.float32),
            np.array([np.eye(2, dtype=np.float32) * 3.0]),
            np.array([1.0, 2.0], dtype=np.float32),
            np.array([0.1, 0.2], dtype=np.float32),
            10.0,
            8.0,
            2.0,
            np.array([1.3], dtype=np.float32),
            5.0,
            np.zeros(4, dtype=np.float32),
            1,
        )

    monkeypatch.setattr(ppca_impl, "EM_step_half", _fake_em_step_half)
    _, _, W, _, _, iteration_data, _ = ppca_impl.EM(
        fake_dataset,
        np.zeros(8, dtype=np.complex64),
        np.ones((8, 2), dtype=np.float32),
        np.ones((8, 2), dtype=np.float32),
        EM_iter=5,
        return_iteration_data=True,
        return_posterior_info=True,
        contrast_mode="marginalize",
        loading_uncertainty=True,
    )

    # The first E-step has no covariance yet; every later one gets the previous M-step's.
    assert calls[0]["loading_cov_shell"] is None
    assert all(call["loading_cov_shell"] is cov_shell for call in calls[1:])
    # Contrast starts after the warm-up (iteration 3) with the flat prior; the next iteration uses
    # the prior N(1, 0.13) learned from the posterior moments.
    assert [call["contrast_mode"] for call in calls] == ["none"] * 3 + ["marginalize"] * 2
    assert not np.isfinite(calls[3]["contrast_variance"])
    assert calls[4]["contrast_mean"] == 1.0
    np.testing.assert_allclose(calls[4]["contrast_variance"], 0.13, rtol=1e-5)
    np.testing.assert_allclose(iteration_data[-1]["contrast_prior_std"], 0.13**0.5, rtol=1e-5)
    # The loadings are not multiplied by the mean contrast.
    np.testing.assert_allclose(np.abs(np.asarray(W)), 1.0, atol=1e-5)


def _half_volume_shells(ppca_impl, volume_shape, n_shells):
    radius = ppca_impl.ftu.get_grid_of_radial_distances(volume_shape).astype(np.float32).reshape(1, -1)
    half = np.asarray(ppca_impl.ftu.full_volume_to_half_volume(jnp.asarray(radius), volume_shape)).real.reshape(-1)
    return np.clip(np.round(half).astype(int), 0, n_shells - 1)


def test_per_component_shell_prior_is_the_posterior_second_moment_of_each_component_per_shell():
    from recovar.ppca import ppca as ppca_impl

    volume_shape, q, n_shells = (4, 4, 4), 2, 5
    rng = np.random.default_rng(3)
    W = (rng.normal(size=(48, q)) + 1j * rng.normal(size=(48, q))).astype(np.complex64)
    W[:, 1] *= 0.1
    cov = np.zeros((n_shells, q, q), dtype=np.float32)
    cov[:, 0, 0], cov[:, 1, 1], cov[:, 0, 1], cov[:, 1, 0] = 0.5, 0.25, 0.1, 0.1
    floor = np.zeros(n_shells)
    floor[3] = 7.0

    fraction = np.array([1.0, 0.25])
    prior, tau2 = ppca_impl._per_component_shell_prior(jnp.asarray(W), jnp.asarray(cov), volume_shape, floor, fraction)

    shell = _half_volume_shells(ppca_impl, volume_shape, n_shells)
    expected = np.zeros((q, n_shells))
    for s in range(n_shells):
        if np.any(shell == s):
            expected[:, s] = np.mean(np.abs(W[shell == s]) ** 2, axis=0)
    expected += np.array([0.5, 0.25])[:, None]
    expected = np.maximum(expected / fraction[:, None], floor[None, :])
    np.testing.assert_allclose(tau2, expected, rtol=1e-5)
    # Each component's variance differs: the weak component gets the smaller one.
    assert np.all(tau2[1, :3] < tau2[0, :3])
    # Fixed point: where the data say nothing the posterior is the prior restricted to the support
    # (mean zero, covariance f tau2), and the update keeps tau2.
    tau2_before = np.array([3.0, 5.0])
    prior_cov = np.zeros((n_shells, q, q), dtype=np.float32)
    prior_cov[:, 0, 0], prior_cov[:, 1, 1] = fraction * tau2_before
    _, tau2_after = ppca_impl._per_component_shell_prior(
        jnp.zeros((48, q), dtype=jnp.complex64), jnp.asarray(prior_cov), volume_shape, np.zeros(n_shells), fraction
    )
    np.testing.assert_allclose(tau2_after, np.tile(tau2_before[:, None], (1, n_shells)), rtol=1e-6)
    # The full-volume prior holds each voxel's shell value, for every component.
    full_shell = np.clip(
        np.round(np.asarray(ppca_impl.ftu.get_grid_of_radial_distances(volume_shape)).reshape(-1)).astype(int),
        0,
        n_shells - 1,
    )
    assert prior.shape == (64, q)
    np.testing.assert_allclose(prior, tau2[:, full_shell].T, rtol=1e-6)


def test_mackay_update_of_the_per_component_prior_has_the_em_fixed_points_and_keeps_em_where_the_data_say_nothing():
    from recovar.ppca import ppca as ppca_impl

    volume_shape, q, n_shells = (4, 4, 4), 2, 5
    rng = np.random.default_rng(4)
    W = (rng.normal(size=(48, q)) + 1j * rng.normal(size=(48, q))).astype(np.complex64)
    fraction = np.array([1.0, 0.25])
    unscaled = np.array([0.5, 0.25])
    cov = np.zeros((n_shells, q, q), dtype=np.float32)
    cov[:, 0, 0], cov[:, 1, 1] = fraction * unscaled
    floor = np.zeros(n_shells)
    _, tau2_em = ppca_impl._per_component_shell_prior(jnp.asarray(W), jnp.asarray(cov), volume_shape, floor, fraction)
    shell = _half_volume_shells(ppca_impl, volume_shape, n_shells)
    filled = np.unique(shell)

    # At a fixed point of the EM update (posterior variance over prior variance consistent with it),
    # MacKay's update returns the same variances.
    at_fixed_point = (unscaled[:, None] / tau2_em).T
    _, tau2_mackay = ppca_impl._per_component_shell_prior(
        jnp.asarray(W), jnp.asarray(cov), volume_shape, floor, fraction, prior_fraction=at_fixed_point
    )
    np.testing.assert_allclose(tau2_mackay[:, filled], tau2_em[:, filled], rtol=1e-5)

    # Elsewhere it is the shell power over the determined fraction of the coefficients.
    half = np.full((n_shells, q), 0.5)
    half[filled[0]] = 1.0  # the data determine nothing in this shell: the EM update is kept
    _, tau2_half = ppca_impl._per_component_shell_prior(
        jnp.asarray(W), jnp.asarray(cov), volume_shape, floor, fraction, prior_fraction=half
    )
    for s in filled[1:]:
        power = np.mean(np.abs(W[shell == s]) ** 2, axis=0)
        np.testing.assert_allclose(tau2_half[:, s], power / fraction / 0.5, rtol=1e-5)
    np.testing.assert_allclose(tau2_half[:, filled[0]], tau2_em[:, filled[0]], rtol=1e-6)


def test_mackay_update_approaches_the_shell_maximum_likelihood_far_faster_than_em():
    """One real coefficient per half-volume voxel with data precision a and data b ~ N(0, a + a^2 tau*^2),
    tau*^2 = 0.2 (signal-to-noise ratio about 0.2), starting from a variance ten times too wide: both
    updates have the shell's maximum of the marginal likelihood as fixed point, and after 20 iterations
    MacKay's is several times closer to it than EM's in every shell; where the maximum is at zero (no
    signal) it is several times smaller."""
    from recovar.ppca import ppca as ppca_impl

    volume_shape, n_shells = (16, 16, 16), 12
    shell = _half_volume_shells(ppca_impl, volume_shape, n_shells)
    rng = np.random.default_rng(5)
    a = rng.uniform(0.5, 1.5, size=shell.size)
    b = rng.normal(size=shell.size) * np.sqrt(a + a**2 * 0.2)
    count = np.bincount(shell, minlength=n_shells)

    def stationarity(tau2):  # d log p(b | tau2) / d tau2 per shell, times 2
        v = a + a**2 * tau2[shell]
        return np.bincount(shell, weights=-(a**2) / v + b**2 * a**2 / v**2, minlength=n_shells)

    lo, hi = np.full(n_shells, 1e-8), np.full(n_shells, 1e3)
    for _ in range(200):  # bisection in log scale; the derivative is positive below the maximum
        mid = np.sqrt(lo * hi)
        up = stationarity(mid) > 0
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    tau2_ml = np.sqrt(lo * hi)
    interior = np.flatnonzero((count >= 100) & (tau2_ml > 0.05))
    boundary = np.flatnonzero((count >= 100) & (tau2_ml < 1e-6))
    assert interior.size >= 5 and boundary.size >= 1

    def iterate(update, n_iterations):
        tau2 = np.full(n_shells, 2.0)
        for _ in range(n_iterations):
            posterior_variance = 1.0 / (a + 1.0 / tau2[shell])
            mean = (posterior_variance * b).astype(np.complex64)[:, None]
            cov = np.bincount(shell, weights=posterior_variance, minlength=n_shells) / np.maximum(count, 1)
            ratio = np.bincount(shell, weights=posterior_variance / tau2[shell], minlength=n_shells) / np.maximum(
                count, 1
            )
            _, new = ppca_impl._per_component_shell_prior(
                jnp.asarray(mean), jnp.asarray(cov[:, None, None].astype(np.float32)), volume_shape,
                np.zeros(n_shells), np.ones(1), prior_fraction=ratio[:, None] if update == "mackay" else None,
            )  # fmt: skip
            tau2 = new[0]
        return tau2

    mackay, em = iterate("mackay", 20), iterate("em", 20)
    error_mackay = np.abs(mackay[interior] / tau2_ml[interior] - 1)
    error_em = np.abs(em[interior] / tau2_ml[interior] - 1)
    assert np.all(error_mackay < 0.2 * error_em)
    assert np.all(mackay[boundary] < 0.5 * em[boundary])
    # Both have the maximum as their fixed point.
    assert np.max(np.abs(iterate("em", 3000)[interior] / tau2_ml[interior] - 1)) < 1e-3
    assert np.max(np.abs(iterate("mackay", 300)[interior] / tau2_ml[interior] - 1)) < 1e-3


@pytest.mark.parametrize("update", ["em", "mackay"])
def test_em_per_component_prior_is_learned_from_each_m_step_and_the_half_set_fits_hold_the_joint_prior_fixed(
    monkeypatch, update
):
    ppca_impl, dataset, W_initial, W_step, _, seen = _crossfit_em_fixture(monkeypatch)
    n_shells = ppca_impl._n_loading_covariance_shells(dataset.image_shape)
    cov = np.zeros((n_shells, 2, 2), dtype=np.float32)
    cov[:, 0, 0], cov[:, 1, 1] = 0.5, 0.25
    prior_fraction = np.full((n_shells, 2), 0.5, dtype=np.float32)
    fitted_step = ppca_impl.EM_step_half
    priors, fitted = [], []

    def em_step_with_loading_covariance(halfset_datasets, mean, W, batch_size, W_prior, *args, **kwargs):
        priors.append(np.asarray(W_prior))
        outputs = fitted_step(halfset_datasets, mean, W, batch_size, W_prior, *args, **kwargs)
        kwargs["extras_out"]["loading_cov_shell"] = jnp.asarray(cov)
        kwargs["extras_out"]["loading_prior_fraction"] = jnp.asarray(prior_fraction)
        fitted.append(np.asarray(outputs[0]))
        return outputs

    monkeypatch.setattr(ppca_impl, "EM_step_half", em_step_with_loading_covariance)
    initial_prior = np.ones((64, 2), dtype=np.float32)
    # A support of 16 of the 64 voxels: f = 1/4 for both components.
    volume_mask = np.zeros((4, 4, 4), dtype=np.float32)
    volume_mask[1:3, 1:3, :] = 1.0
    *_, posterior_info = ppca_impl.EM(
        dataset,
        np.zeros(64, dtype=np.complex64),
        W_initial,
        initial_prior,
        EM_iter=3,
        return_posterior_info=True,
        crossfit_images=np.array([7, 2, 3]),
        loading_uncertainty=True,
        pc_prior="ml",
        pc_prior_start=1,
        pc_prior_update=update,
        volume_mask=volume_mask,
    )

    # Joint fit, then one fit per half-set, three steps each.
    assert len(priors) == 9
    floor = 1e-6 * np.ones(n_shells)

    def learned(step):
        prior, _ = ppca_impl._per_component_shell_prior(
            jnp.asarray(fitted[step]), jnp.asarray(cov), dataset.volume_shape, floor, np.full(2, 0.25),
            prior_fraction=prior_fraction if update == "mackay" else None,
        )  # fmt: skip
        return np.asarray(prior)

    # Every fit uses the prior it started from in steps 0 and 1 (pc_prior_start=1).
    for fit in range(3):
        for step in (3 * fit, 3 * fit + 1):
            np.testing.assert_array_equal(priors[step], initial_prior)
    # Step 2 of the joint fit uses the per-component prior learned from its M-step of step 1.
    np.testing.assert_allclose(priors[2], learned(1), rtol=1e-5)
    assert not np.allclose(priors[2][:, 0], priors[2][:, 1])
    # The half-set fits switch at the same step to the prior the joint fit ended with (learned from
    # its last M-step) and hold it: it is not learned again from the half-set's own M-steps.
    for fit in (1, 2):
        np.testing.assert_allclose(priors[3 * fit + 2], learned(2), rtol=1e-5)
        assert not np.allclose(priors[3 * fit + 2], learned(3 * fit + 1), rtol=1e-3)
    crossfit = posterior_info["crossfit"]
    assert crossfit["pc_prior"] == "ml"
    assert crossfit["pc_prior_update"] == update
    assert crossfit["pc_prior_shells"].shape == (2, n_shells)
    assert crossfit["component_fsc"].shape == (2, n_shells)
    assert crossfit["component_fold_power"].shape == (2, 2, n_shells)
    assert np.all(np.abs(crossfit["component_fsc"]) <= 1 + 1e-6)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"pc_prior": "ml"}, "needs loading_uncertainty"),
        ({"pc_prior": "ml", "loading_uncertainty": True, "refitb_every": 2}, "cannot be combined"),
        ({"pc_prior": "per-component"}, "must be 'shared', 'ml' or 'fixed'"),
        ({"pc_prior": "fixed", "loading_uncertainty": True}, "given with it only"),
        ({"pc_prior_fixed": np.ones((64, 2), dtype=np.float32)}, "given with it only"),
        ({"pc_prior_update": "mackay"}, "needs pc_prior='ml'"),
        ({"pc_prior": "ml", "loading_uncertainty": True, "pc_prior_update": "newton"}, "must be 'em' or 'mackay'"),
        ({"pc_prior": "ml", "loading_uncertainty": True, "pc_prior_start": -1}, "must not be negative"),
    ],
)
def test_em_refuses_the_per_component_prior_without_its_requirements(monkeypatch, overrides, message):
    ppca_impl, dataset, W_initial, *_ = _crossfit_em_fixture(monkeypatch)
    with pytest.raises(ValueError, match=message):
        ppca_impl.EM(
            dataset, np.zeros(64, dtype=np.complex64), W_initial, np.ones((64, 2), dtype=np.float32), EM_iter=2,
            **overrides,
        )  # fmt: skip


# ---------------------------------------------------------------------------
# GPU tests – verify CPU/GPU numerical equivalence
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_batch_vec_unvec_roundtrip_gpu(gpu_device):
    x = np.arange(2 * 3 * 3, dtype=np.float32).reshape(2, 3, 3)

    cpu_v = np.asarray(akd.batch_vec(x))
    cpu_rt = np.asarray(akd.batch_unvec(cpu_v))

    with jax.default_device(gpu_device):
        x_g = jax.device_put(jnp.array(x), gpu_device)
        gpu_v = np.asarray(akd.batch_vec(x_g))
        gpu_rt = np.asarray(akd.batch_unvec(gpu_v))

    np.testing.assert_allclose(cpu_v, gpu_v, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(cpu_rt, gpu_rt, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("box, expected", [(128, 200), (256, 200), (318, 132), (512, 31)])
def test_em_batch_size_keeps_the_per_image_backprojection_index_in_32_bits(box, expected):
    """half-volume voxels x images per batch must stay below 2**31 (crash at fitting box 318 with 200)."""
    from recovar.cuda_backproject import max_images_per_image_backproject
    from recovar.ppca import ppca as ppca_impl

    batch = ppca_impl._em_batch_size((box, box, box))
    half_volume_size = box * box * (box // 2 + 1)
    assert batch == expected
    assert half_volume_size * batch < 2**31
    assert batch == min(200, max_images_per_image_backproject(half_volume_size))
    # One more image than the limit would overflow.
    assert half_volume_size * (max_images_per_image_backproject(half_volume_size) + 1) >= 2**31


@pytest.mark.parametrize(
    "box, components, budget_gb, expected",
    [(192, 10, 80.0, 200), (192, 10, 15.0, 132), (256, 10, 15.0, 16), (128, 10, 15.0, 200), (192, 30, 15.0, 16)],
)
def test_em_batch_size_fits_one_step_in_half_the_gpu_budget(box, components, budget_gb, expected):
    """The batch is the largest whose predicted step memory is half the budget, between 16 and 200 images.

    Box 192, 10 components, 200 images ran out of memory in a 13.9 GB pool (2026-12-16)."""
    from recovar.ppca import ppca as ppca_impl

    half_volume_size = box * box * (box // 2 + 1)
    batch = ppca_impl._em_batch_size((box, box, box), components, budget_gb)
    assert batch == expected
    assert batch == ppca_impl._em_batch_size((box, box, box), components, budget_gb, requested=batch)
    if 16 < batch < 200:
        half = 0.5 * budget_gb * 1e9
        assert ppca_impl._em_step_memory_bytes(half_volume_size, components, batch) <= half
        assert ppca_impl._em_step_memory_bytes(half_volume_size, components, batch + 1) > half
    assert ppca_impl._em_batch_size((box, box, box)) >= batch


@pytest.mark.parametrize("refinement", [{"refitb_every": 1}, {"projcov_every": 1}])
def test_em_refuses_joint_refinements_in_a_multi_mask_fit(refinement):
    """RefitB and projected covariance rotate all components together; a multi-mask fit cannot use them."""
    from recovar.ppca import ppca as ppca_impl

    fake_dataset = SimpleNamespace(
        volume_shape=(2, 2, 2),
        volume_size=8,
        grid_size=2,
        image_shape=(2, 2),
        materialize_halfset_datasets=lambda: [None, None],
    )
    with pytest.raises(ValueError, match="do not support a multi-mask fit"):
        ppca_impl.EM(
            fake_dataset,
            np.zeros(8, dtype=np.complex64),
            np.ones((8, 2), dtype=np.float32),
            np.ones((8, 2), dtype=np.float32),
            EM_iter=1,
            masks=np.ones((2, 2, 2, 2), dtype=np.float32),
            pc_mask_assignment=np.array([0, 1], dtype=np.int32),
            **refinement,
        )


def test_refitb_coordinate_change_keeps_the_volumes():
    """After a latent-covariance refit the posteriors must describe the same volumes ``W z``."""
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(0)
    n_voxels, q = 40, 4
    U, _ = np.linalg.qr(rng.normal(size=(n_voxels, q)))
    s_before = rng.uniform(0.5, 2.0, size=q)
    Vt_before, _ = np.linalg.qr(rng.normal(size=(q, q)))
    R_refit, _ = np.linalg.qr(rng.normal(size=(q, q)))
    s_refit = rng.uniform(0.5, 5.0, size=q)
    W_before = U * np.sqrt(s_before) @ Vt_before
    W_refit = (U @ R_refit) * np.sqrt(s_refit)

    change = ppca_impl._refitb_coordinate_change(s_before, Vt_before, R_refit, s_refit)
    z = rng.normal(size=(7, q))
    second = np.einsum("ni,nj->nij", z, z) + np.eye(q)
    z_refit, second_refit = ppca_impl._rotate_posteriors_to_basis(z, second, change)

    np.testing.assert_allclose(z_refit @ W_refit.T, z @ W_before.T, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(
        np.einsum("vi,nij,wj->nvw", W_refit, second_refit, W_refit),
        np.einsum("vi,nij,wj->nvw", W_before, second, W_before),
        rtol=1e-3,
        atol=1e-4,
    )


def _simulated_latent_statistics(
    rng, n_images, B_true, n_pixels=30, contrast_std=0.0, mean_scale=0.0, mean_in_span=None
):
    """Statistics of ``y = c (m + A z) + noise`` with unit noise, in the layout of ``_latent_statistics``.

    ``mean_in_span``: coordinates of a part of the mean ``m`` that lies in the span of ``A``.
    """
    q = B_true.shape[0]
    A = rng.normal(size=(n_images, n_pixels, q)) / np.sqrt(n_pixels) * 2.0
    m = mean_scale * rng.normal(size=(n_images, n_pixels))
    if mean_in_span is not None:
        m = m + np.einsum("npq,q->np", A, np.asarray(mean_in_span, dtype=np.float64))
    z = rng.multivariate_normal(np.zeros(q), B_true, size=n_images)
    c = 1.0 + contrast_std * rng.normal(size=n_images)
    y = c[:, None] * (m + np.einsum("npq,nq->np", A, z)) + rng.normal(size=(n_images, n_pixels))
    return {
        "H": np.einsum("npi,npj->nij", A, A),
        "g": np.einsum("npi,np->ni", A, y),
        "h": np.einsum("npi,np->ni", A, m),
        "t": np.einsum("np,np->n", y, m),
        "nu": np.einsum("np,np->n", m, m),
        "y_norm_sq": np.einsum("np,np->n", y, y),
    }


def _latent_marginal_log_likelihood(stats, B):
    """Log-likelihood of the statistics for ``c = 1``, up to a constant that does not depend on ``B``."""
    q = B.shape[0]
    b = stats["g"] - stats["h"]
    precision = np.linalg.inv(B)[None] + stats["H"]
    quad = np.einsum("ni,nij,nj->n", b, np.linalg.inv(precision), b)
    logdet = np.linalg.slogdet(np.eye(q)[None] + B[None] @ stats["H"])[1]
    return float(np.sum(0.5 * quad - 0.5 * logdet))


def _plain_em_latent_covariance(stats, B, n_steps):
    """``n_steps`` EM steps ``B = mean_i E[z z^T | y_i]`` for ``c = 1``, written out directly."""
    b = stats["g"] - stats["h"]
    for _ in range(n_steps):
        covariance = np.linalg.inv(np.linalg.inv(B)[None] + stats["H"])
        mean = np.einsum("nij,nj->ni", covariance, b)
        B = np.mean(covariance + mean[:, :, None] * mean[:, None, :], axis=0)
    return B


def test_fit_latent_covariance_recovers_the_covariance_and_increases_the_likelihood():
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(0)
    q = 3
    factor = rng.normal(size=(q, q))
    B_true = factor @ factor.T + np.diag([4.0, 1.0, 0.25])
    stats = _simulated_latent_statistics(rng, 20000, B_true)

    B_start = 0.1 * np.eye(q)
    likelihoods = [_latent_marginal_log_likelihood(stats, B_start)]
    for n_steps in (1, 2, 5, 20):
        partial = ppca_impl._fit_latent_covariance(stats, B_start, max_iters=n_steps, rtol=0.0)
        assert partial.n_iterations == n_steps
        likelihoods.append(_latent_marginal_log_likelihood(stats, partial.B))
    assert np.all(np.diff(likelihoods) > 0)

    fit = ppca_impl._fit_latent_covariance(stats, B_start)
    assert fit.n_iterations < 1000 and fit.converged
    assert np.isnan(fit.contrast_variance)
    np.testing.assert_allclose(fit.B, B_true, rtol=0.1, atol=0.1)
    # The start does not matter.
    other = ppca_impl._fit_latent_covariance(stats, 30.0 * np.eye(q))
    np.testing.assert_allclose(other.B, fit.B, rtol=1e-3, atol=1e-3)


def test_fit_latent_covariance_reports_a_fit_that_stops_at_its_step_limit(caplog):
    """A fit cut off by ``max_iters`` says so: a warning and ``converged=False``, never a silent result."""
    import logging

    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(0)
    q = 3
    factor = rng.normal(size=(q, q))
    stats = _simulated_latent_statistics(rng, 2000, factor @ factor.T + np.eye(q))
    B_start = 0.1 * np.eye(q)

    with caplog.at_level(logging.WARNING, logger=ppca_impl.logger.name):
        cut_off = ppca_impl._fit_latent_covariance(stats, B_start, max_iters=3)
    assert cut_off.n_iterations == 3 and not cut_off.converged
    assert "limit of 3 EM steps" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=ppca_impl.logger.name):
        fit = ppca_impl._fit_latent_covariance(stats, B_start)
    assert fit.converged and fit.n_iterations < 5000
    assert "limit of" not in caplog.text

    # With a noise scale the two stages each have the limit, and the last one decides.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=ppca_impl.logger.name):
        scaled = ppca_impl._fit_latent_covariance(stats, B_start, learn_noise_scale=True, max_iters=3)
    assert not scaled.converged
    assert "limit of 3 EM steps" in caplog.text


def test_fit_latent_covariance_reaches_the_fixed_point_of_plain_em_in_fewer_steps():
    """Images that say little about their latent make EM slow; the extrapolated fit ends at the same point."""
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(4)
    B_true = np.array([[0.03, 0.01], [0.01, 0.02]])
    stats = _simulated_latent_statistics(rng, 4000, B_true)
    B_start = np.diag([0.2, 0.2])

    n_plain = 12000
    B_plain = _plain_em_latent_covariance(stats, B_start, n_plain)
    B_plain_next = _plain_em_latent_covariance(stats, B_plain, 1)
    scale = np.linalg.norm(B_plain)
    assert np.linalg.norm(B_plain_next - B_plain) < 1e-12 * scale

    fit = ppca_impl._fit_latent_covariance(stats, B_start, rtol=1e-12, max_iters=n_plain)
    assert fit.n_iterations < n_plain / 50
    assert np.linalg.norm(fit.B - B_plain) < 1e-8 * scale
    # Plain EM is still far from the fixed point after that many steps.
    B_same_budget = _plain_em_latent_covariance(stats, B_start, fit.n_iterations)
    assert np.linalg.norm(B_same_budget - B_plain) > 0.1 * scale
    assert fit.log_likelihood >= _latent_marginal_log_likelihood(stats, B_same_budget)


def test_fit_latent_covariance_keeps_groups_of_components_uncorrelated():
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(1)
    B_true = np.array([[3.0, 1.0, 0.8], [1.0, 2.0, 0.5], [0.8, 0.5, 1.0]])
    stats = _simulated_latent_statistics(rng, 5000, B_true)
    assignment = np.array([0, 0, 1])

    B_fit = ppca_impl._fit_latent_covariance(stats, np.eye(3), block_assignment=assignment).B
    assert B_fit[0, 2] == 0.0 and B_fit[1, 2] == 0.0
    np.testing.assert_allclose(B_fit[:2, :2], B_true[:2, :2], rtol=0.15, atol=0.15)

    R, s = ppca_impl._diagonalize_latent_covariance(B_fit, assignment)
    np.testing.assert_allclose((R * s) @ R.T, B_fit, atol=1e-10)
    assert R[2, 0] == 0.0 and R[2, 1] == 0.0 and R[0, 2] == 0.0 and R[1, 2] == 0.0
    assert s[0] >= s[1]


def test_fit_latent_covariance_with_a_tight_contrast_prior_matches_no_contrast():
    from recovar.ppca import ppca as ppca_impl
    from recovar.ppca.contrast_posterior import make_contrast_quadrature

    rng = np.random.default_rng(2)
    B_true = np.diag([5.0, 1.0])
    stats = _simulated_latent_statistics(rng, 3000, B_true, mean_scale=1.0)
    nodes, weights = make_contrast_quadrature(rule="gauss_legendre", interval=(0.0, 2.0), n_nodes=64)

    B_none = ppca_impl._fit_latent_covariance(stats, np.eye(2)).B
    tight = ppca_impl._fit_latent_covariance(
        stats,
        np.eye(2),
        contrast_mode="marginalize",
        contrast_grid=np.asarray(nodes),
        contrast_weights=np.asarray(weights),
        contrast_mean=1.0,
        contrast_variance=1e-4,
    )
    np.testing.assert_allclose(tight.B, B_none, rtol=0.03, atol=0.03)
    # The contrast prior is kept unless asked for.
    assert tight.contrast_variance == 1e-4


def test_fit_latent_covariance_marginalises_the_contrast_and_learns_its_prior():
    """Ignoring a varying contrast puts its variance into the latent covariance; marginalising does not."""
    from recovar.ppca import ppca as ppca_impl
    from recovar.ppca.contrast_posterior import make_contrast_quadrature

    rng = np.random.default_rng(3)
    B_true = np.diag([2.0, 1.0])
    stats = _simulated_latent_statistics(
        rng, 6000, B_true, contrast_std=0.3, mean_scale=3.0, n_pixels=60, mean_in_span=[0.0, 5.0]
    )
    nodes, weights = make_contrast_quadrature(rule="gauss_legendre", interval=(0.0, 2.0), n_nodes=64)
    contrast = dict(contrast_mode="marginalize", contrast_grid=np.asarray(nodes), contrast_weights=np.asarray(weights))

    B_none = ppca_impl._fit_latent_covariance(stats, np.eye(2)).B
    known_prior = ppca_impl._fit_latent_covariance(
        stats, np.eye(2), contrast_mean=1.0, contrast_variance=0.09, **contrast
    )
    # The mean has a part along the second component: its contrast variation looks like latent variance.
    assert B_none[1, 1] > 2.5 * B_true[1, 1]
    np.testing.assert_allclose(known_prior.B, B_true, rtol=0.1, atol=0.1)

    # The variance of the contrast prior is estimated with the covariance, from no prior or a wrong one.
    for start in (np.inf, 1e-3):
        learned = ppca_impl._fit_latent_covariance(
            stats, np.eye(2), contrast_variance=start, learn_contrast_prior=True, **contrast
        )
        np.testing.assert_allclose(np.sqrt(learned.contrast_variance), 0.3, rtol=0.1)
        np.testing.assert_allclose(learned.B, B_true, rtol=0.1, atol=0.1)
        assert learned.n_iterations < 1000


def test_E_M_step_batch_half_reports_the_latent_statistics_for_fixed_loadings():
    """``moments_out`` gets ``H``, ``g``, ``h`` without the loading-covariance term the posterior uses."""
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(58)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=3, basis_size=2)
    q = 2
    n_shells = ppca_impl._n_loading_covariance_shells(d["image_shape"])
    cov_shell = jnp.asarray(np.tile(0.1 * np.eye(q, dtype=np.float32), (n_shells, 1, 1)))

    def e_step(loading_cov_shell):
        moments = {}
        out = ppca_impl.E_M_step_batch_half(
            d["images_half"],
            None,
            None,
            d["mean_full"],
            d["W_half"],
            d["CTF_params"],
            d["rotation_matrices"],
            d["translations"],
            d["image_shape"],
            d["volume_shape"],
            d["grid_size"],
            d["voxel_size"],
            d["noise_variance_half"],
            d["ctf_evaluator"],
            compute_ll=False,
            compute_stats=False,
            loading_cov_shell=loading_cov_shell,
            moments_out=moments,
        )
        return out, {name: np.asarray(moments[name], dtype=np.float64) for name in ("H", "g", "h")}

    out, stats = e_step(None)
    _, stats_with_loading_covariance = e_step(cov_shell)
    for name in ("H", "g", "h"):
        np.testing.assert_allclose(stats_with_loading_covariance[name], stats[name], rtol=1e-6)
    # They are the statistics of the posterior: E[z | y] = (I + H)^-1 (g - h) for a unit prior and c = 1.
    expected = np.linalg.solve(np.eye(q)[None] + stats["H"], (stats["g"] - stats["h"])[..., None])[..., 0]
    np.testing.assert_allclose(np.asarray(out[2]).real, expected, rtol=1e-4, atol=1e-5 * np.abs(expected).max())


def test_latent_posteriors_return_the_likelihood_of_the_latent_at_the_posterior_mean_contrast(monkeypatch):
    from recovar.ppca import ppca as ppca_impl

    q = 2
    dataset = SimpleNamespace(
        voxel_size=1.0,
        image_shape=(4, 4),
        volume_shape=(4, 4, 4),
        grid_size=4,
        ctf_evaluator=None,
        noise=SimpleNamespace(get_half=lambda indices: None),
    )
    H = np.array([[[2.0, 0.5], [0.5, 1.0]], [[4.0, 0.0], [0.0, 3.0]], [[1.0, 0.2], [0.2, 5.0]]])
    g = np.array([[1.0, 2.0], [0.5, -1.0], [3.0, 0.0]])
    h = np.array([[0.1, 0.0], [0.0, 0.2], [-0.3, 0.4]])
    mean_c = np.array([1.0, 0.5, 2.0])

    def fake_batches(_dataset, _batch_size):
        yield np.array([0, 1]), None, None, None, np.array([0, 1])
        yield np.array([2]), None, None, None, np.array([2])

    def fake_e_step(batch, *_args, moments_out, **_kwargs):
        rows = np.asarray(batch)
        moments_out.update(H=H[rows], g=g[rows], h=h[rows])
        zeros = np.zeros((rows.size, q), dtype=np.float32)
        return (
            None,
            None,
            zeros,
            np.zeros((rows.size, q, q), dtype=np.float32),
            0.0,
            None,
            mean_c[rows],
            None,
            None,
            None,
        )

    monkeypatch.setattr(ppca_impl, "_iter_processed_batches_half", fake_batches)
    monkeypatch.setattr(ppca_impl, "E_M_step_batch_half", fake_e_step)

    posteriors = ppca_impl._latent_posteriors(
        dataset,
        None,
        np.zeros((8, q), dtype=np.complex64),
        4,
        disc_type_mean="cubic",
        disc_type="linear_interp",
        contrast_mode="marginalize",
        contrast_grid=None,
        contrast_weights=None,
        contrast_mean=1.0,
        contrast_variance=0.1,
        loading_cov_shell=None,
    )

    np.testing.assert_allclose(posteriors.mean_c, mean_c)
    # p(y | z, c) as a function of z: exp(-(c^2 z^T H z)/2 + z^T (c g - c^2 h)).
    np.testing.assert_allclose(posteriors.likelihood_precision, mean_c[:, None, None] ** 2 * H)
    for i in range(3):
        gradient = (
            mean_c[i] * g[i]
            - mean_c[i] ** 2 * h[i]
            - posteriors.likelihood_precision[i] @ posteriors.likelihood_mean[i]
        )
        np.testing.assert_allclose(gradient, 0.0, atol=1e-6)


def test_fold_span_bases_project_the_stored_basis_on_the_span_and_align_an_orthonormal_basis_of_it():
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(5)
    q, volume_shape = 3, (4, 4, 4)

    def half_fourier(volumes):
        return np.asarray(ppca_impl.ftu.get_dft3_real(jnp.asarray(volumes.astype(np.float32)))).reshape(q, -1).T

    def real_space(loadings):
        volumes = ppca_impl.ftu.get_idft3_real(jnp.asarray(np.asarray(loadings).T.reshape(q, 4, 4, 3)), volume_shape)
        return np.asarray(volumes, dtype=np.float64).reshape(q, -1)

    def projection_on(span, vectors):
        return (span.T @ np.linalg.lstsq(span.T, vectors.T, rcond=None)[0]).T

    volumes = rng.normal(size=(q, *volume_shape))
    U_real, _, _ = ppca_impl._orthonormalize_W_to_basis(half_fourier(volumes), volume_shape)
    U = U_real.reshape(q, -1).astype(np.float64)
    atol = 1e-5 * np.abs(U).max()

    # Same span, other scale and mixing of the components: both bases are U itself.
    mixing = rng.normal(size=(q, q)) + 3.0 * np.eye(q)
    W_mixed = half_fourier(np.einsum("kxyz,kj->jxyz", U_real, mixing))
    projected, aligned, cosines = ppca_impl._fold_span_bases(W_mixed, U_real, volume_shape)
    np.testing.assert_allclose(real_space(projected), U, atol=atol)
    np.testing.assert_allclose(real_space(aligned), U, atol=atol)
    np.testing.assert_allclose(cosines, 1.0, atol=1e-5)

    # Another span. The projection of each component on it, computed here by least squares.
    W_other_real = volumes + 0.5 * rng.normal(size=volumes.shape)
    span = W_other_real.reshape(q, -1)
    projected, aligned, cosines = ppca_impl._fold_span_bases(half_fourier(W_other_real), U_real, volume_shape)
    np.testing.assert_allclose(real_space(projected), projection_on(span, U), atol=atol)
    # The aligned basis is orthonormal, in the span, and no other orthonormal basis of it is nearer to U.
    basis = real_space(aligned)
    np.testing.assert_allclose(64 * basis @ basis.T, np.eye(q), atol=1e-5)
    np.testing.assert_allclose(projection_on(span, basis), basis, atol=atol)
    # overlap[j, m] = <basis j, U m>: symmetric for the nearest basis, with the cosines as eigenvalues,
    # and the projection of U m is sum_j basis_j overlap[j, m].
    overlap = 64 * basis @ U.T
    np.testing.assert_allclose(overlap, overlap.T, atol=1e-5)
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(0.5 * (overlap + overlap.T))), np.sort(cosines), atol=1e-5)
    np.testing.assert_allclose(real_space(projected), overlap.T @ basis, atol=atol)
    assert np.all(cosines < 0.999) and np.all(cosines > 0.3)
    distance = np.linalg.norm(basis - U)
    for _ in range(20):
        rotation = np.linalg.qr(np.eye(q) + 0.1 * rng.normal(size=(q, q)))[0]
        assert np.linalg.norm(rotation @ basis - U) >= distance - 1e-9

    # A span that misses one component: that component projects to zero, the others to themselves.
    outside = rng.normal(size=(1, *volume_shape)).reshape(1, -1)
    outside -= (64 * outside @ U.T) @ U
    W_missing = np.concatenate([(U[:2].T @ mixing[:2, :2]).T, outside]).reshape(q, *volume_shape)
    projected, _, cosines = ppca_impl._fold_span_bases(half_fourier(W_missing), U_real, volume_shape)
    np.testing.assert_allclose(real_space(projected)[:2], U[:2], atol=atol)
    np.testing.assert_allclose(real_space(projected)[2], 0.0, atol=atol)
    np.testing.assert_allclose(np.sort(cosines), [0.0, 1.0, 1.0], atol=1e-5)

    # A component that the fit switched off (singular value 1e-9 of the others, below single
    # precision): the SVD returns some unit vector for it, orthogonal to the other two. Both bases
    # are still combinations of that orthonormal basis: the aligned one is orthonormal, every
    # projection has norm at most one, and what is left of U is orthogonal to the two components
    # that are still there. Dividing the loadings by their singular values would amplify rounding.
    W_off_real = W_other_real.copy()
    W_off_real[2] *= 1e-9
    projected, aligned, _ = ppca_impl._fold_span_bases(half_fourier(W_off_real), U_real, volume_shape)
    basis = real_space(aligned)
    np.testing.assert_allclose(64 * basis @ basis.T, np.eye(q), atol=1e-4)
    assert np.all(64 * np.sum(real_space(projected) ** 2, axis=1) <= 1.0 + 1e-4)
    residual = U - real_space(projected)
    unit_span = span[:2] / np.sqrt(64 * np.sum(span[:2] ** 2, axis=1))[:, None]
    np.testing.assert_allclose(64 * residual @ unit_span.T, 0.0, atol=1e-4)

    # Mask groups: a component is projected on the span of its own group's loadings only.
    assignment = np.array([0, 1, 1])
    U_groups, _, _ = ppca_impl._orthonormalize_W_to_basis_multimask(half_fourier(volumes), volume_shape, assignment)
    projected, aligned, _ = ppca_impl._fold_span_bases(half_fourier(W_other_real), U_groups, volume_shape, assignment)
    for group in (np.array([0]), np.array([1, 2])):
        for vectors in (real_space(projected)[group], real_space(aligned)[group]):
            np.testing.assert_allclose(projection_on(span[group], vectors), vectors, atol=atol)


def _crossfit_em_fixture(monkeypatch, n_images=10):
    """A stub dataset and stub EM pieces that record which images and loadings each step was given."""
    from recovar.ppca import ppca as ppca_impl

    q = 2
    volume_shape = (4, 4, 4)
    half_volume_size = 4 * 4 * 3
    halfset_indices = [np.arange(0, n_images, 2), np.arange(1, n_images, 2)]
    seen = {"statistics": [], "posteriors": [], "steps": []}

    def images(indices):
        return SimpleNamespace(indices=np.asarray(indices), volume_shape=volume_shape, image_shape=(4, 4))

    dataset = SimpleNamespace(
        volume_shape=volume_shape,
        volume_size=64,
        grid_size=4,
        image_shape=(4, 4),
        tilt_series_flag=False,
        halfset_local_image_indices=lambda k: halfset_indices[k],
        materialize_halfset_datasets=lambda: [images(indices) for indices in halfset_indices],
        prefers_independent_halfset_datasets=lambda: False,
        subset=images,
    )
    rng = np.random.default_rng(0)

    def half_fourier(volumes):
        return np.asarray(ppca_impl.ftu.get_dft3_real(jnp.asarray(volumes.astype(np.float32)))).reshape(q, -1).T

    W_real = rng.normal(size=(q, *volume_shape))
    W_step = half_fourier(W_real)
    # Loadings without half-set k: another span and another scale than the joint ones.
    W_without = [half_fourier((k + 2.0) * (W_real + 0.3 * rng.normal(size=W_real.shape))) for k in range(2)]
    W_fold_shift = rng.normal(size=W_real.shape)
    seen["W_without_fold"] = {}

    def fake_em_step_half(halfset_datasets, *_args, **_kwargs):
        seen["steps"].append([ds.indices for ds in halfset_datasets])
        fitted = W_step
        n_fitted = sum(ds.indices.size for ds in halfset_datasets)
        if len(halfset_datasets) == 1:
            # A fit on one half-set alone: the loadings without the other half-set.
            left_out = 1 - [np.array_equal(halfset_datasets[0].indices, indices) for indices in halfset_indices].index(
                True
            )
            fitted = W_without[left_out]
        elif n_fitted < n_images:
            # A fit without one of several folds: loadings that depend on the images left out.
            left_out = np.setdiff1d(np.arange(n_images), np.concatenate([ds.indices for ds in halfset_datasets]))
            fitted = half_fourier(W_real + 0.01 * (1 + left_out.min()) * W_fold_shift)
            seen["W_without_fold"][tuple(left_out.tolist())] = fitted
        n_fit = sum(ds.indices.size for ds in halfset_datasets)
        return (
            fitted,
            np.tile(np.array([[1.0, 2.0]], dtype=np.float32), (n_fit, 1)),
            np.tile(3.0 * np.eye(q, dtype=np.float32), (n_fit, 1, 1)),
            np.zeros(q, dtype=np.float32),
            np.ones(q, dtype=np.float32),
            10.0,
            8.0,
            2.0,
            np.ones(n_fit, dtype=np.float32),
            5.0,
            np.zeros(4, dtype=np.float32),
            n_fit,
        )

    def fake_posteriors(dataset, _mean, W_half, *_args, **kwargs):
        seen["posteriors"].append(
            {"images": dataset.indices, "loadings": np.asarray(W_half), "kwargs": kwargs, "mean": _mean}
        )
        n = dataset.indices.size
        return ppca_impl.LatentPosteriors(
            mean=np.tile(np.array([[-1.0, 0.5]], dtype=np.float32), (n, 1)),
            second_moment=np.tile(2.0 * np.eye(q, dtype=np.float32), (n, 1, 1)),
            mean_c=np.full(n, 0.75, dtype=np.float32) + 0.01 * seen.get("contrast_slope", 0.0) * dataset.indices,
            likelihood_mean=np.tile(np.array([[4.0, -2.0]]), (n, 1)),
            likelihood_precision=np.tile(np.diag([5.0, 7.0]), (n, 1, 1)),
        )

    B_crossfit = np.array([[9.0, 1.0], [1.0, 4.0]])

    def fake_statistics(dataset, _mean, U_half, *_args, **_kwargs):
        seen["statistics"].append({"images": dataset.indices, "loadings": np.asarray(U_half), "mean": _mean})
        return {"H": np.zeros((dataset.indices.size, q, q))}

    def fake_fit(stats, B_init, **kwargs):
        seen["n_statistics"] = stats["H"].shape[0]
        seen["B_init"] = np.asarray(B_init)
        seen["fit_kwargs"] = kwargs
        return ppca_impl.LatentCovarianceFit(
            B=B_crossfit,
            n_iterations=7,
            contrast_variance=0.04,
            log_likelihood=-1.0,
            noise_scale=2.5 if kwargs["learn_noise_scale"] else 1.0,
        )

    monkeypatch.setattr(ppca_impl, "EM_step_half", fake_em_step_half)
    monkeypatch.setattr(ppca_impl, "_latent_posteriors", fake_posteriors)
    monkeypatch.setattr(ppca_impl, "_latent_statistics", fake_statistics)
    monkeypatch.setattr(ppca_impl, "_fit_latent_covariance", fake_fit)
    monkeypatch.setattr(ppca_impl, "_em_batch_size", lambda *_a, **_k: 4)
    monkeypatch.setattr(ppca_impl, "_prepare_mean_estimate_for_slicing", lambda mean, *_a, **_k: mean)
    W_initial = np.ones((half_volume_size, q), dtype=np.complex64)
    seen["W_without"] = W_without
    return ppca_impl, dataset, W_initial, W_step, B_crossfit, seen


def test_em_crossfit_uses_for_each_image_the_loadings_fitted_without_its_half_set(monkeypatch):
    ppca_impl, dataset, W_initial, W_step, B_crossfit, seen = _crossfit_em_fixture(monkeypatch)

    U, S, W, expected_zs, second_moment_zs, posterior_info = ppca_impl.EM(
        dataset,
        np.zeros(64, dtype=np.complex64),
        W_initial,
        np.ones((64, 2), dtype=np.float32),
        EM_iter=2,
        return_posterior_info=True,
        crossfit_images=np.array([7, 2, 3]),
    )

    # The loadings are fitted on every image, then again on each half-set alone, with as many steps.
    halves = [[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]]
    assert [len(step) for step in seen["steps"]] == [2, 2, 1, 1, 1, 1]
    for step in seen["steps"][:2]:
        np.testing.assert_array_equal(step[0], halves[0])
        np.testing.assert_array_equal(step[1], halves[1])
    for step, fitted_halfset in zip(seen["steps"][2:], [1, 1, 0, 0]):
        np.testing.assert_array_equal(step[0], halves[fitted_halfset])

    def real_space(loadings):
        volumes = ppca_impl.ftu.get_idft3_real(jnp.asarray(np.asarray(loadings).T.reshape(2, 4, 4, 3)), (4, 4, 4))
        return np.asarray(volumes, dtype=np.float64).reshape(2, -1)

    # The eigenvalues are those of the fitted covariance; the subspace is that of the joint loadings.
    np.testing.assert_allclose(np.sort(np.asarray(S)), np.sort(np.linalg.eigvalsh(B_crossfit)), rtol=1e-4)
    U_out, W_out = np.asarray(U), np.asarray(W)
    coefficients = np.linalg.lstsq(U_out, W_step, rcond=None)[0]
    np.testing.assert_allclose(U_out @ coefficients, W_step, atol=1e-3 * np.abs(W_step).max())

    # The latent covariance is fitted on the chosen images. Those of half-set k are measured along the
    # orthonormal basis of the span of the loadings without half-set k nearest to the joint one.
    np.testing.assert_array_equal(seen["statistics"][0]["images"], [2])
    np.testing.assert_array_equal(seen["statistics"][1]["images"], [3, 7])
    assert seen["n_statistics"] == 3
    assert seen["B_init"].shape == (2, 2) and np.count_nonzero(seen["B_init"] - np.diag(np.diag(seen["B_init"]))) == 0
    assert seen["fit_kwargs"]["learn_contrast_prior"] is True
    U_joint, _, _ = ppca_impl._orthonormalize_W_to_basis(W_step, (4, 4, 4))
    U_joint = U_joint.reshape(2, -1).astype(np.float64)

    def projection_on(span, vectors):
        return (span.T @ np.linalg.lstsq(span.T, vectors.T, rcond=None)[0]).T

    for k in range(2):
        without = real_space(seen["W_without"][k])
        measured = real_space(seen["statistics"][k]["loadings"])
        # In the span, orthonormal (real-space norm 1/8 for 64 voxels), and nearest to the joint basis
        # (orthogonal Procrustes: the Gram matrix with it is symmetric positive definite) ...
        np.testing.assert_allclose(projection_on(without, measured), measured, atol=1e-4 * np.abs(U_joint).max())
        np.testing.assert_allclose(64 * measured @ measured.T, np.eye(2), atol=1e-4)
        gram = 64 * measured @ U_joint.T
        np.testing.assert_allclose(gram, gram.T, atol=1e-4)
        assert np.all(np.linalg.eigvalsh(0.5 * (gram + gram.T)) > 0)
        # ... which is not the projection of the joint basis on the span: its columns have unit norm.
        assert np.abs(measured - projection_on(without, U_joint)).max() > 1e-2 * np.abs(U_joint).max()

    # The posteriors of half-set k are an E-step with the returned loadings projected on the span
    # of the loadings without half-set k, taken as known.
    joint = real_space(W_out)
    for k in range(2):
        np.testing.assert_array_equal(seen["posteriors"][k]["images"], [[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]][k])
        assert seen["posteriors"][k]["kwargs"]["loading_cov_shell"] is None
        assert seen["posteriors"][k]["kwargs"]["contrast_mode"] == "none"
        loadings = real_space(seen["posteriors"][k]["loadings"])
        without = real_space(seen["W_without"][k])
        np.testing.assert_allclose(loadings, projection_on(without, joint), atol=1e-4 * np.abs(joint).max())
        # ... which are not the returned loadings themselves: the two spans differ.
        assert np.abs(loadings - joint).max() > 1e-2 * np.abs(joint).max()
    np.testing.assert_allclose(np.min(posterior_info["crossfit"]["subspace_cosines"], axis=1) < 0.999, True)
    assert posterior_info["crossfit"]["n_iterations"] == 7 and posterior_info["crossfit"]["n_images"] == 3
    assert posterior_info["crossfit"]["contrast_variance"] is None
    np.testing.assert_allclose(posterior_info["mean_c"], 0.75)
    assert posterior_info["crossfit"]["n_folds"] == 2
    np.testing.assert_array_equal(posterior_info["crossfit"]["fold_of_image"], np.arange(10) % 2)

    # Returned per-image arrays are in the coordinates of (U, S): the posteriors are in the latent
    # coordinates of the returned loadings, U diag(sqrt(S)) z' = W z, whichever fold scored the image.
    assert expected_zs.shape == (10, 2) and second_moment_zs.shape == (10, 2, 2)
    root_S = np.sqrt(np.asarray(S, dtype=np.float64))
    stored_basis = real_space(U_out)

    def stored_coordinates(z):
        return 64 * stored_basis @ (joint.T @ np.array(z))

    tolerance = 1e-3 * np.abs(stored_coordinates([-1.0, 0.5])).max()
    for row in (0, 9):
        np.testing.assert_allclose(root_S * expected_zs[row], stored_coordinates([-1.0, 0.5]), atol=tolerance)
        # The second moment rotates like the mean (2 I in the loading coordinates).
        np.testing.assert_allclose(second_moment_zs[row], 2.0 * np.eye(2), atol=1e-4)
    np.testing.assert_allclose(
        root_S * posterior_info["likelihood_mean"][-1], stored_coordinates([4.0, -2.0]), atol=4 * tolerance
    )
    # A precision P of z gives the quadratic form z^T P z, which the change of coordinates keeps.
    z_new = expected_zs[0].astype(np.float64)
    np.testing.assert_allclose(
        z_new @ posterior_info["likelihood_precision"][0] @ z_new, 5.0 * 1.0 + 7.0 * 0.25, rtol=1e-3
    )


def test_em_crossfit_with_more_folds_scores_each_image_without_its_fold(monkeypatch):
    n_images = 12
    ppca_impl, dataset, W_initial, _W_step, _B, seen = _crossfit_em_fixture(monkeypatch, n_images=n_images)
    seen["contrast_slope"] = 1.0

    *_, posterior_info = ppca_impl.EM(
        dataset,
        np.zeros(64, dtype=np.complex64),
        W_initial,
        np.ones((64, 2), dtype=np.float32),
        EM_iter=2,
        return_posterior_info=True,
        crossfit_images=np.arange(n_images),
        crossfit_folds=3,
    )

    def real_space(loadings):
        volumes = ppca_impl.ftu.get_idft3_real(jnp.asarray(np.asarray(loadings).T.reshape(2, 4, 4, 3)), (4, 4, 4))
        return np.asarray(volumes, dtype=np.float64).reshape(2, -1)

    # Three folds, each with a third of both half-sets (even and odd images).
    assert posterior_info["crossfit"]["n_folds"] == 3
    fold_of_image = posterior_info["crossfit"]["fold_of_image"]
    folds = [np.where(fold_of_image == k)[0] for k in range(3)]
    for fold in folds:
        assert fold.size == 4 and np.sum(fold % 2) == 2

    # After the fit on every image, one fit per fold on the other images, kept as two half-sets.
    assert [len(step) for step in seen["steps"]] == [2] * 8
    for k, fold in enumerate(folds):
        for step in seen["steps"][2 + 2 * k : 4 + 2 * k]:
            assert np.all(step[0] % 2 == 0) and np.all(step[1] % 2 == 1)
            np.testing.assert_array_equal(np.sort(np.concatenate(step)), np.setdiff1d(np.arange(n_images), fold))

    # The statistics and the posteriors of a fold use the span of the loadings fitted without it.
    for k, fold in enumerate(folds):
        without = real_space(seen["W_without_fold"][tuple(fold.tolist())])
        for call in (seen["statistics"][k], seen["posteriors"][k]):
            np.testing.assert_array_equal(call["images"], fold)
            basis = real_space(call["loadings"])
            np.testing.assert_allclose(
                np.linalg.lstsq(without.T, basis.T, rcond=None)[0].T @ without, basis, atol=1e-4 * np.abs(basis).max()
            )

    # The per-image outputs are in the order of the EM: one half-set after the other.
    em_order = np.concatenate([np.arange(0, n_images, 2), np.arange(1, n_images, 2)])
    np.testing.assert_allclose(posterior_info["mean_c"], 0.75 + 0.01 * em_order, rtol=1e-6)
    assert posterior_info["crossfit"]["subspace_cosines"].shape == (3, 2)


@pytest.mark.parametrize("n_folds", [2, 3])
def test_em_crossfit_compares_each_fold_with_the_mean_given_for_it(monkeypatch, n_folds):
    n_images = 12
    ppca_impl, dataset, W_initial, _W_step, _B, seen = _crossfit_em_fixture(monkeypatch, n_images=n_images)
    fit_mean = np.zeros(64, dtype=np.complex64)
    fold_means = [np.full(64, 1.0 + k, dtype=np.complex64) for k in range(n_folds)]

    def run(**arguments):
        seen["statistics"].clear()
        seen["posteriors"].clear()
        seen["steps"].clear()
        *_, posterior_info = ppca_impl.EM(
            dataset,
            fit_mean,
            W_initial,
            np.ones((64, 2), dtype=np.float32),
            EM_iter=1,
            return_posterior_info=True,
            crossfit_images=np.arange(n_images),
            crossfit_folds=n_folds,
            **arguments,
        )
        return posterior_info["crossfit"]["fold_of_image"]

    # Without crossfit_means every fold is compared with the mean of the fit.
    run()
    for call in (*seen["statistics"], *seen["posteriors"]):
        assert call["mean"] is fit_mean

    # With them, the statistics and the posteriors of fold k use mean k; the fits do not change.
    steps_before = [[indices.copy() for indices in step] for step in seen["steps"]]
    fold_of_image = run(crossfit_means=fold_means)
    assert len(seen["statistics"]) == n_folds and len(seen["posteriors"]) == n_folds
    for k in range(n_folds):
        for call in (seen["statistics"][k], seen["posteriors"][k]):
            np.testing.assert_array_equal(call["images"], np.where(fold_of_image == k)[0])
            assert call["mean"] is fold_means[k]
    assert len(seen["steps"]) == len(steps_before)
    for step, before in zip(seen["steps"], steps_before):
        for indices, indices_before in zip(step, before):
            np.testing.assert_array_equal(indices, indices_before)


@pytest.mark.parametrize("n_folds", [2, 3])
def test_em_statistics_means_give_every_fit_the_mean_of_the_half_set_of_its_images(monkeypatch, n_folds):
    """The fit on every image compares half-set k with mean k; so do the fits without a fold, for the
    images they keep (one half-set with two folds, parts of both with more)."""
    n_images = 12
    ppca_impl, dataset, W_initial, _W_step, _B, _seen = _crossfit_em_fixture(monkeypatch, n_images=n_images)
    halfset_indices = [np.arange(0, n_images, 2), np.arange(1, n_images, 2)]
    half_means = [np.full(64, 1.0 + k, dtype=np.complex64) for k in range(2)]
    fake_step = ppca_impl.EM_step_half
    steps = []

    def recording_step(halfset_datasets, *args, **kwargs):
        steps.append(([ds.indices for ds in halfset_datasets], kwargs.get("statistics_means")))
        return fake_step(halfset_datasets, *args, **kwargs)

    monkeypatch.setattr(ppca_impl, "EM_step_half", recording_step)
    ppca_impl.EM(
        dataset,
        np.zeros(64, dtype=np.complex64),
        W_initial,
        np.ones((64, 2), dtype=np.float32),
        EM_iter=1,
        crossfit_images=np.arange(n_images),
        crossfit_folds=n_folds,
        statistics_means=half_means,
    )

    assert len(steps) == 1 + n_folds
    for fitted, means in steps:
        assert len(means) == len(fitted)
        for indices, mean in zip(fitted, means):
            half = int(indices[0] % 2)
            assert np.all(np.isin(indices, halfset_indices[half]))
            assert mean is half_means[half]
    assert [len(fitted) for fitted, _ in steps] == [2] + [1 if n_folds == 2 else 2] * n_folds


def test_em_refuses_statistics_means_that_do_not_match_the_fitted_datasets(monkeypatch):
    ppca_impl, dataset, W_initial, _W_step, _B, _seen = _crossfit_em_fixture(monkeypatch)
    arguments = (dataset, np.zeros(64, dtype=np.complex64), W_initial, np.ones((64, 2), dtype=np.float32))
    one_mean = [np.zeros(64, dtype=np.complex64)]
    with pytest.raises(ValueError, match="1 means for 2 fitted datasets"):
        ppca_impl.EM(*arguments, EM_iter=1, statistics_means=one_mean)


def test_e_step_statistics_use_the_statistics_mean_and_return_the_projection_of_the_fit_mean():
    """h, t and nu compare the images with ``mean_for_statistics``; the whitened projected mean that
    the M-step subtracts stays that of ``mean``."""
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(11)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=3, basis_size=2)
    other_mean = jnp.asarray(1.7 * d["mean_full"][::-1].conj())

    def e_step(mean, mean_for_statistics=None):
        return ppca_impl._e_step_half_inner(
            d["images_half"],
            mean,
            d["W_half"],
            d["CTF_params"],
            d["rotation_matrices"],
            d["translations"],
            d["voxel_size"],
            d["noise_variance_half"],
            d["image_shape"],
            d["volume_shape"],
            d["ctf_evaluator"],
            False,
            "linear_interp",
            "linear_interp",
            jnp.ones(2, dtype=np.float32),
            mean_for_statistics=mean_for_statistics,
        )

    fit = e_step(d["mean_full"])
    other = e_step(other_mean)
    mixed = e_step(d["mean_full"], mean_for_statistics=other_mean)

    projected_mean, h, t, nu = 4, 9, 10, 11
    np.testing.assert_allclose(np.asarray(mixed[projected_mean]), np.asarray(fit[projected_mean]), rtol=1e-6)
    for statistic in (h, t, nu):
        np.testing.assert_allclose(np.asarray(mixed[statistic]), np.asarray(other[statistic]), rtol=1e-5, atol=1e-6)
        assert not np.allclose(np.asarray(mixed[statistic]), np.asarray(fit[statistic]), rtol=1e-3)


def test_em_refuses_crossfit_means_that_do_not_match_the_folds(monkeypatch):
    ppca_impl, dataset, W_initial, _W_step, _B, _seen = _crossfit_em_fixture(monkeypatch)
    arguments = (dataset, np.zeros(64, dtype=np.complex64), W_initial, np.ones((64, 2), dtype=np.float32))
    means = [np.zeros(64, dtype=np.complex64)] * 3
    with pytest.raises(ValueError, match="3 means for 2 folds"):
        ppca_impl.EM(*arguments, EM_iter=1, crossfit_images=np.arange(10), crossfit_means=means)
    with pytest.raises(ValueError, match="crossfit_means needs crossfit_images"):
        ppca_impl.EM(*arguments, EM_iter=1, crossfit_means=means[:2])


def test_em_crossfit_refuses_fewer_than_two_folds_or_more_folds_than_particles(monkeypatch):
    ppca_impl, dataset, W_initial, _W_step, _B, _seen = _crossfit_em_fixture(monkeypatch)
    for n_folds, message in ((1, "at least two folds"), (6, "fewer than the 6 cross-fit folds")):
        with pytest.raises(ValueError, match=message):
            ppca_impl.EM(
                dataset,
                np.zeros(64, dtype=np.complex64),
                W_initial,
                np.ones((64, 2), dtype=np.float32),
                EM_iter=1,
                crossfit_images=np.arange(10),
                crossfit_folds=n_folds,
            )


def test_crossfit_folds_keep_the_tilt_images_of_a_particle_together():
    from recovar.ppca import ppca as ppca_impl

    # Six particles of two tilt images each; particles 0, 2, 4 are half-set 0.
    particles = [np.array([2 * p, 2 * p + 1]) for p in range(6)]
    halfset_particles = [np.array([0, 2, 4]), np.array([1, 3, 5])]
    dataset = SimpleNamespace(
        tilt_series_flag=True,
        tilt_particles=particles,
        halfset_local_group_indices=lambda k: halfset_particles[k],
        halfset_local_image_indices=lambda k: np.concatenate([particles[p] for p in halfset_particles[k]]),
    )
    folds = ppca_impl._crossfit_folds(dataset, 3)
    assert len(folds) == 3
    for fold in folds:
        for k in range(2):
            assert fold[k].size == 2 and fold[k][0] % 2 == 0 and fold[k][1] == fold[k][0] + 1
            assert fold[k][0] // 2 in halfset_particles[k]
    np.testing.assert_array_equal(np.sort(np.concatenate([np.concatenate(fold) for fold in folds])), np.arange(12))
    two = ppca_impl._crossfit_folds(dataset, 2)
    np.testing.assert_array_equal(two[0][0], dataset.halfset_local_image_indices(0))
    np.testing.assert_array_equal(two[1][1], dataset.halfset_local_image_indices(1))
    assert two[0][1].size == 0 and two[1][0].size == 0


def test_em_crossfit_passes_the_learned_noise_scale_to_the_posteriors(monkeypatch):
    ppca_impl, dataset, W_initial, _W_step, _B, seen = _crossfit_em_fixture(monkeypatch)
    precision_without_scale = None
    for learn, expected in ((False, 1.0), (True, 2.5)):
        seen["posteriors"].clear()
        *_, posterior_info = ppca_impl.EM(
            dataset,
            np.zeros(64, dtype=np.complex64),
            W_initial,
            np.ones((64, 2), dtype=np.float32),
            EM_iter=1,
            return_posterior_info=True,
            crossfit_images=np.arange(10),
            crossfit_noise_scale=learn,
        )
        assert seen["fit_kwargs"]["learn_noise_scale"] is learn
        assert posterior_info["crossfit"]["noise_scale"] == expected
        if not learn:
            precision_without_scale = posterior_info["likelihood_precision"][0].astype(np.float64)
        assert [call["kwargs"]["noise_scale"] for call in seen["posteriors"]] == [expected, expected]
        # The likelihood precision returned is that of the image noise alone: the posteriors' one
        # (diag(5, 7) from the stub, computed with the noise times the scale) times the scale.
        np.testing.assert_allclose(
            np.linalg.eigvalsh(posterior_info["likelihood_precision"][0].astype(np.float64)),
            np.sort(np.linalg.eigvalsh(precision_without_scale)) * expected,
            rtol=1e-4,
        )


def _statistics_with_scaled_noise(n_images, q, noise_scale, contrast_std, seed):
    """Latent statistics of ``y = c A (mu + U z) + sqrt(noise_scale) * noise`` for 8-pixel images."""
    rng = np.random.default_rng(seed)
    rotation = np.linalg.qr(rng.normal(size=(q, q)))[0]
    B_true = rotation @ np.diag(4.0 ** -np.arange(q, dtype=np.float64)) @ rotation.T * 4.0
    # Columns: the projected mean, then the projected components; another scale for every image.
    A = rng.normal(size=(n_images, 8, q + 1)) * rng.uniform(0.5, 2.0, size=(n_images, 1, 1))
    z = rng.normal(size=(n_images, q)) @ np.linalg.cholesky(B_true).T
    c = 1.0 + contrast_std * rng.normal(size=n_images)
    theta = c[:, None] * np.concatenate([np.ones((n_images, 1)), z], axis=1)
    y = np.einsum("npk,nk->np", A, theta) + np.sqrt(noise_scale) * rng.normal(size=(n_images, 8))
    mean_projection, components = A[:, :, 0], A[:, :, 1:]
    stats = {
        "H": np.einsum("npi,npj->nij", components, components),
        "g": np.einsum("npi,np->ni", components, y),
        "h": np.einsum("npi,np->ni", components, mean_projection),
        "t": np.sum(mean_projection * y, axis=1),
        "nu": np.sum(mean_projection**2, axis=1),
        "y_norm_sq": np.sum(y**2, axis=1),
    }
    return stats, B_true


@pytest.mark.parametrize("contrast_std", [0.0, 0.2])
def test_fit_latent_covariance_estimates_the_noise_scale_of_the_statistic(contrast_std):
    from recovar.ppca import ppca as ppca_impl
    from recovar.ppca.contrast_posterior import make_contrast_quadrature

    q, noise_scale = 3, 3.0
    stats, B_true = _statistics_with_scaled_noise(4000, q, noise_scale, contrast_std, seed=3)
    arguments = {}
    if contrast_std > 0:
        nodes, weights = make_contrast_quadrature(rule="gauss_legendre", interval=(0.0, 2.0), n_nodes=24)
        arguments = dict(
            contrast_mode="marginalize",
            contrast_grid=np.array(nodes),
            contrast_weights=np.array(weights),
            contrast_variance=0.1,
            learn_contrast_prior=True,
        )

    fit = ppca_impl._fit_latent_covariance(stats, np.eye(q), learn_noise_scale=True, **arguments)
    np.testing.assert_allclose(fit.noise_scale, noise_scale, rtol=0.1)
    np.testing.assert_allclose(fit.B, B_true, atol=0.12 * np.trace(B_true))
    if contrast_std > 0:
        np.testing.assert_allclose(fit.contrast_variance, contrast_std**2, rtol=0.3)

    # Without the scale the unexplained variance of the statistic goes to the latent covariance.
    plain = ppca_impl._fit_latent_covariance(stats, np.eye(q), **arguments)
    assert plain.noise_scale == 1.0
    assert np.trace(plain.B) > 1.15 * np.trace(B_true) > 1.15 * 0.85 * np.trace(fit.B)

    # Noise at the nominal scale: the estimate is one and the covariance is that of the plain fit.
    stats_nominal, B_nominal = _statistics_with_scaled_noise(4000, q, 1.0, contrast_std, seed=4)
    fit_nominal = ppca_impl._fit_latent_covariance(stats_nominal, np.eye(q), learn_noise_scale=True, **arguments)
    plain_nominal = ppca_impl._fit_latent_covariance(stats_nominal, np.eye(q), **arguments)
    np.testing.assert_allclose(fit_nominal.noise_scale, 1.0, rtol=0.1)
    np.testing.assert_allclose(fit_nominal.B, plain_nominal.B, atol=0.05 * np.trace(B_nominal))


@pytest.mark.parametrize("contrast_std", [0.0, 0.2])
def test_fit_latent_covariance_noise_scale_is_at_least_one(contrast_std):
    """Statistics with less noise than the images say: the scale stays at 1 and the fit is the plain one."""
    from recovar.ppca import ppca as ppca_impl
    from recovar.ppca.contrast_posterior import make_contrast_quadrature

    q = 3
    stats, _ = _statistics_with_scaled_noise(4000, q, 0.5, contrast_std, seed=5)
    arguments = {}
    if contrast_std > 0:
        nodes, weights = make_contrast_quadrature(rule="gauss_legendre", interval=(0.0, 2.0), n_nodes=24)
        arguments = dict(
            contrast_mode="marginalize",
            contrast_grid=np.array(nodes),
            contrast_weights=np.array(weights),
            contrast_variance=0.1,
            learn_contrast_prior=True,
        )

    fit = ppca_impl._fit_latent_covariance(stats, np.eye(q), learn_noise_scale=True, **arguments)
    plain = ppca_impl._fit_latent_covariance(stats, np.eye(q), **arguments)

    assert fit.noise_scale == 1.0
    np.testing.assert_allclose(fit.B, plain.B, rtol=1e-12)


@pytest.mark.parametrize("contrast_std", [0.0, 0.2])
def test_fit_latent_covariance_noise_scale_is_a_stationary_point_of_the_likelihood(contrast_std):
    """The EM step of the noise scale stops where the likelihood of the statistic is flat in it.

    The likelihood is computed here from the Gaussian law of the statistic, ``s | c ~ N(c Gamma e_0,
    c^2 Gamma_z B Gamma_z^T + tau Gamma)``, without the posterior moments the EM step uses.
    """
    from recovar.ppca import ppca as ppca_impl
    from recovar.ppca.contrast_posterior import make_contrast_quadrature

    q = 3
    stats, _ = _statistics_with_scaled_noise(4000, q, 3.0, contrast_std, seed=3)
    nodes, weights = np.ones(1), np.ones(1)
    arguments = {}
    if contrast_std > 0:
        nodes, weights = (np.array(x) for x in make_contrast_quadrature("gauss_legendre", (0.0, 2.0), 24))
        arguments = dict(
            contrast_mode="marginalize",
            contrast_grid=nodes,
            contrast_weights=weights,
            contrast_variance=0.1,
            learn_contrast_prior=True,
        )
    fit = ppca_impl._fit_latent_covariance(stats, np.eye(q), learn_noise_scale=True, **arguments)
    assert fit.noise_scale > 2.0

    H, h = stats["H"].astype(np.float64), stats["h"].astype(np.float64)
    if contrast_std > 0:
        gram = np.block([[stats["nu"][:, None, None], h[:, None, :]], [h[:, :, None], H]])
        statistic = np.concatenate([stats["t"][:, None], stats["g"]], axis=1)
        log_prior = -0.5 * (nodes - 1.0) ** 2 / fit.contrast_variance
    else:
        gram, statistic, log_prior = H, stats["g"] - h, np.zeros(1)
    loadings = gram[:, :, -q:]
    signal = np.einsum("nik,kl,njl->nij", loadings, fit.B, loadings)

    def log_likelihood(noise_scale):
        per_node = []
        for c in nodes:
            covariance = c**2 * signal + noise_scale * gram
            residual = statistic - (c * gram[:, :, 0] if contrast_std > 0 else 0.0)
            solved = np.linalg.solve(covariance, residual[..., None])[..., 0]
            per_node.append(-0.5 * (np.linalg.slogdet(covariance)[1] + np.sum(residual * solved, axis=1)))
        per_node = np.stack(per_node, axis=1) + log_prior + np.log(weights)
        peak = per_node.max(axis=1, keepdims=True)
        return float(np.sum(peak[:, 0] + np.log(np.sum(np.exp(per_node - peak), axis=1))))

    step = 0.05
    centre, above, below = (log_likelihood(fit.noise_scale * np.exp(shift)) for shift in (0.0, step, -step))
    assert above < centre and below < centre
    # Newton estimate of the distance, in log tau, to the maximum over tau at this (B, s2).
    distance = 0.5 * step * (above - below) / (2.0 * centre - above - below)
    assert abs(distance) < 5e-3


def test_fit_latent_covariance_noise_scale_does_not_depend_on_the_scale_of_the_components():
    """Components 1e4 times smaller than the mean, as volumes are: the Gram matrix of the statistic
    has a condition number near 1e9, and the estimate must be that of the well-scaled problem."""
    from recovar.ppca import ppca as ppca_impl
    from recovar.ppca.contrast_posterior import make_contrast_quadrature

    q, noise_scale, component_scale = 3, 3.0, 1e-4
    stats, B_true = _statistics_with_scaled_noise(4000, q, noise_scale, 0.2, seed=3)
    scaled = dict(stats)
    scaled["H"] = stats["H"] * component_scale**2
    scaled["g"] = stats["g"] * component_scale
    scaled["h"] = stats["h"] * component_scale
    nodes, weights = make_contrast_quadrature(rule="gauss_legendre", interval=(0.0, 2.0), n_nodes=24)
    arguments = dict(
        contrast_mode="marginalize",
        contrast_grid=np.array(nodes),
        contrast_weights=np.array(weights),
        contrast_variance=0.1,
        learn_contrast_prior=True,
        learn_noise_scale=True,
    )

    fit = ppca_impl._fit_latent_covariance(stats, np.eye(q), **arguments)
    fit_scaled = ppca_impl._fit_latent_covariance(scaled, np.eye(q) / component_scale**2, **arguments)

    np.testing.assert_allclose(fit_scaled.noise_scale, noise_scale, rtol=0.1)
    np.testing.assert_allclose(fit_scaled.noise_scale, fit.noise_scale, rtol=0.02)
    np.testing.assert_allclose(fit_scaled.B * component_scale**2, fit.B, atol=0.02 * np.trace(fit.B))


def test_fit_latent_covariance_refuses_a_noise_scale_with_a_profiled_contrast():
    from recovar.ppca import ppca as ppca_impl

    stats, _ = _statistics_with_scaled_noise(20, 2, 1.0, 0.1, seed=0)
    with pytest.raises(ValueError, match="profiled contrast"):
        ppca_impl._fit_latent_covariance(stats, np.eye(2), contrast_mode="profile", learn_noise_scale=True)


def test_em_crossfit_passes_the_learned_contrast_prior_to_the_posteriors(monkeypatch):
    ppca_impl, dataset, W_initial, _W_step, _B, seen = _crossfit_em_fixture(monkeypatch)

    # The contrast is modelled from the fourth iteration on.
    _, _, _, _, _, posterior_info = ppca_impl.EM(
        dataset,
        np.zeros(64, dtype=np.complex64),
        W_initial,
        np.ones((64, 2), dtype=np.float32),
        EM_iter=4,
        return_posterior_info=True,
        contrast_mode="marginalize",
        crossfit_images=np.arange(10),
    )

    assert seen["fit_kwargs"]["contrast_mode"] == "marginalize"
    assert posterior_info["crossfit"]["contrast_variance"] == 0.04
    for call in seen["posteriors"]:
        assert call["kwargs"]["contrast_mode"] == "marginalize"
        assert call["kwargs"]["contrast_mean"] == 1.0 and call["kwargs"]["contrast_variance"] == 0.04


def test_em_crossfit_in_a_multi_mask_fit_keeps_the_mask_groups(monkeypatch):
    ppca_impl, dataset, W_initial, _W_step, _B, seen = _crossfit_em_fixture(monkeypatch)
    assignment = np.array([0, 1], dtype=np.int32)

    ppca_impl.EM(
        dataset,
        np.zeros(64, dtype=np.complex64),
        W_initial,
        np.ones((64, 2), dtype=np.float32),
        EM_iter=1,
        masks=np.ones((2, 4, 4, 4), dtype=np.float32),
        pc_mask_assignment=assignment,
        crossfit_images=np.array([2, 3]),
    )
    np.testing.assert_array_equal(seen["fit_kwargs"]["block_assignment"], assignment)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"refitb_every": 1}, "cannot be combined"),
        ({"projcov_every": 1}, "cannot be combined"),
        ({"update_noise": True}, "noise update"),
        ({"crossfit_images": np.arange(0, 10, 2)}, "both half-sets"),
        ({"crossfit_images": np.array([], dtype=np.int64)}, "both half-sets"),
    ],
)
def test_em_refuses_unsupported_combinations_with_crossfit(monkeypatch, overrides, message):
    ppca_impl, dataset, W_initial, _W_step, _B, _seen = _crossfit_em_fixture(monkeypatch)
    arguments = {"crossfit_images": np.array([2, 3]), **overrides}
    with pytest.raises(ValueError, match=message):
        ppca_impl.EM(
            dataset,
            np.zeros(64, dtype=np.complex64),
            W_initial,
            np.ones((64, 2), dtype=np.float32),
            EM_iter=1,
            **arguments,
        )


def _tilt_particle_statistics(rng, n_tilts=3, n_pixels=40, volume_size=12, q=2, contrast=1.15, signal=0.35):
    """Whitened tilt images of one particle, ``y_j = c A_j (mu + W z) + noise``, and their summed statistics."""
    W = signal * rng.normal(size=(volume_size, q))
    mu = rng.normal(size=volume_size)
    A = [rng.normal(size=(n_pixels, volume_size)) / np.sqrt(volume_size) for _ in range(n_tilts)]
    z = rng.normal(size=q)
    y = [contrast * a @ (mu + W @ z) + rng.normal(size=n_pixels) for a in A]
    AW = [a @ W for a in A]
    Amu = [a @ mu for a in A]
    stats = {
        "H": sum(m.T @ m for m in AW)[None],
        "g": sum(m.T @ yj for m, yj in zip(AW, y))[None],
        "h": sum(m.T @ v for m, v in zip(AW, Amu))[None],
        "t": np.array([sum(yj @ v for yj, v in zip(y, Amu))]),
        "nu": np.array([sum(v @ v for v in Amu)]),
        "y_norm_sq": np.array([sum(yj @ yj for yj in y)]),
    }
    return stats, np.concatenate(AW), np.concatenate(Amu), np.concatenate(y)


def test_posteriors_from_statistics_is_the_posterior_of_the_particle_with_one_shared_contrast():
    """The summed statistics give the posterior of (z, c) shared by the tilt images, computed here by brute force
    on the stacked images: z marginalised in closed form, c on a fine grid of [0, 2] under its prior N(1, s2)."""
    from recovar.ppca import ppca as ppca_impl
    from recovar.ppca.contrast_posterior import make_contrast_quadrature

    rng = np.random.default_rng(3)
    stats, AW, Amu, y = _tilt_particle_statistics(rng)
    q = AW.shape[1]
    s2 = 0.09
    grid = np.linspace(1e-4, 2.0, 8001)
    log_post, mean_z_c, second_z_c = [], [], []
    for c in grid:
        covariance = c**2 * AW @ AW.T + np.eye(y.size)
        residual = y - c * Amu
        sign, logdet = np.linalg.slogdet(covariance)
        log_post.append(-0.5 * (residual @ np.linalg.solve(covariance, residual) + logdet) - 0.5 * (c - 1) ** 2 / s2)
        posterior_covariance = np.linalg.inv(np.eye(q) + c**2 * AW.T @ AW)
        mean = posterior_covariance @ (c * AW.T @ residual)
        mean_z_c.append(mean)
        second_z_c.append(posterior_covariance + np.outer(mean, mean))
    weights = np.exp(np.array(log_post) - np.max(log_post))
    weights /= np.trapezoid(weights, grid) if hasattr(np, "trapezoid") else np.trapz(weights, grid)

    def integrate(values):
        trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        return trapezoid(weights.reshape(-1, *([1] * (np.ndim(values) - 1))) * values, grid, axis=0)

    expected_c = integrate(grid)
    expected_z = integrate(np.array(mean_z_c))
    expected_zz = integrate(np.array(second_z_c))

    nodes, quadrature = make_contrast_quadrature(rule="gauss_legendre", interval=(0.0, 2.0))
    result = ppca_impl._posteriors_from_statistics(
        stats,
        contrast_mode="marginalize",
        contrast_grid=nodes,
        contrast_weights=quadrature,
        contrast_mean=1.0,
        contrast_variance=s2,
    )
    np.testing.assert_allclose(result.mean_c[0], expected_c, rtol=1e-3)
    np.testing.assert_allclose(result.mean[0], expected_z, rtol=2e-3, atol=2e-3)
    np.testing.assert_allclose(result.second_moment[0], expected_zz, rtol=2e-3, atol=2e-3)
    c = result.mean_c[0]
    np.testing.assert_allclose(result.likelihood_precision[0], c**2 * stats["H"][0], rtol=1e-12)
    np.testing.assert_allclose(
        result.likelihood_mean[0],
        np.linalg.solve(c**2 * stats["H"][0], c * stats["g"][0] - c**2 * stats["h"][0]),
        rtol=1e-6,
    )

    # Without a contrast model: the Gaussian posterior of z given all the tilt images at c = 1; a noise scale
    # tau is the noise variance multiplied by tau.
    tau = 2.0
    plain = ppca_impl._posteriors_from_statistics(
        stats, contrast_mode="none", contrast_grid=None, contrast_weights=None, contrast_mean=1.0,
        contrast_variance=np.inf, noise_scale=tau,
    )  # fmt: skip
    covariance = np.linalg.inv(np.eye(q) + AW.T @ AW / tau)
    np.testing.assert_allclose(plain.mean[0], covariance @ (AW.T @ (y - Amu)) / tau, rtol=1e-10)
    np.testing.assert_allclose(plain.mean_c, [1.0])


def test_particles_of_fold_maps_fold_particles_to_parent_particles():
    from recovar.ppca import ppca as ppca_impl

    particle_of_image = np.array([0, 0, 1, 2, 1, 2, 3])
    fold_images = np.array([2, 3, 4, 5])  # particles 1 and 2 of the parent
    fold = SimpleNamespace(tilt_particles=[np.array([1, 3]), np.array([0, 2])])
    np.testing.assert_array_equal(ppca_impl._particles_of_fold(fold, fold_images, particle_of_image), [2, 1])
    split = SimpleNamespace(tilt_particles=[np.array([0, 1]), np.array([2, 3])])
    with pytest.raises(ValueError, match="belong to particles"):
        ppca_impl._particles_of_fold(split, fold_images, particle_of_image)


def test_em_crossfit_gives_tilt_series_one_posterior_per_particle(monkeypatch):
    ppca_impl, dataset, W_initial, _W_step, _B, seen = _crossfit_em_fixture(monkeypatch)
    # Half-sets of the fixture: even and odd images. Particles keep their tilt images in one half-set.
    particles = [np.array(p) for p in ([0, 2], [4, 6, 8], [1, 3], [5], [7, 9])]

    def with_particles(indices):
        indices = np.asarray(indices)
        position = {int(i): j for j, i in enumerate(indices)}
        local = [np.array([position[int(i)] for i in p]) for p in particles if int(p[0]) in position]
        return SimpleNamespace(
            indices=indices, volume_shape=(4, 4, 4), image_shape=(4, 4), tilt_series_flag=True, tilt_particles=local,
            n_images=indices.size,
        )  # fmt: skip

    halfsets = [np.arange(0, 10, 2), np.arange(1, 10, 2)]
    dataset.tilt_series_flag = True
    dataset.tilt_particles = particles
    dataset.n_images = 10
    dataset.materialize_halfset_datasets = lambda: [with_particles(i) for i in halfsets]
    dataset.subset = with_particles
    parent_of_image = np.empty(10, dtype=np.int64)
    for p, images in enumerate(particles):
        parent_of_image[images] = p

    def fake_statistics(fold, _mean, _U_half, *_args, **_kwargs):
        # One row per particle of the fold; the row remembers its parent particle.
        parents = np.array([parent_of_image[fold.indices[local[0]]] for local in fold.tilt_particles])
        return {"H": np.zeros((parents.size, 2, 2)), "parent": parents}

    calls = []

    def fake_particle_posteriors(stats, **kwargs):
        calls.append(kwargs)
        parents = stats["parent"].astype(np.float64)
        n = parents.size
        return ppca_impl.LatentPosteriors(
            mean=parents[:, None] * np.array([[1.0, 2.0]]),
            second_moment=np.tile(np.eye(2), (n, 1, 1)),
            mean_c=parents,
            likelihood_mean=np.zeros((n, 2)),
            likelihood_precision=np.tile(np.eye(2), (n, 1, 1)),
        )

    monkeypatch.setattr(ppca_impl, "_latent_statistics", fake_statistics)
    monkeypatch.setattr(ppca_impl, "_posteriors_from_statistics", fake_particle_posteriors)
    *_, posterior_info = ppca_impl.EM(
        dataset,
        np.zeros(64, dtype=np.complex64),
        W_initial,
        np.ones((64, 2), dtype=np.float32),
        EM_iter=1,
        return_posterior_info=True,
        crossfit_images=np.arange(10),
        crossfit_noise_scale=True,
    )
    particles_info = posterior_info["particles"]
    np.testing.assert_array_equal(particles_info["mean_c"], np.arange(5))
    # The means are rotated to the stored basis together: row p is p times row 1.
    np.testing.assert_allclose(particles_info["mean"], np.arange(5)[:, None] * particles_info["mean"][1][None])
    # The likelihood precision is that of the particle's own noise (times the noise scale of the latent statistic).
    np.testing.assert_allclose(np.trace(particles_info["likelihood_precision"], axis1=1, axis2=2), 2 * 2.5, rtol=1e-6)
    assert len(calls) == 2 and all(call["noise_scale"] == 2.5 for call in calls)
    assert all(call["contrast_mode"] == calls[0]["contrast_mode"] for call in calls)


def test_latent_statistics_add_up_over_the_tilt_images_of_a_particle(monkeypatch):
    from recovar.ppca import ppca as ppca_impl

    q = 2
    image_batches = [np.array([0, 1, 2]), np.array([3, 4])]
    dataset = SimpleNamespace(
        tilt_series_flag=True,
        n_images=5,
        tilt_particles=[np.array([0, 3]), np.array([1, 2, 4])],
        voxel_size=1.0,
        image_shape=(4, 4),
        volume_shape=(4, 4, 4),
        ctf_evaluator=None,
        noise=SimpleNamespace(get_half=lambda indices: None),
    )

    def fake_batches(_dataset, _batch_size):
        for indices in image_batches:
            yield indices, None, None, None, indices

    def fake_inner(batch, *_args):
        values = np.asarray(batch, dtype=np.float64)
        H = values[:, None, None] * np.ones((1, q, q))
        vector = values[:, None] * np.ones((1, q))
        return (None,) * 7 + (H, vector, 2 * vector, values, 3 * values, 4 * values, None)

    monkeypatch.setattr(ppca_impl, "_iter_processed_batches_half", fake_batches)
    monkeypatch.setattr(ppca_impl, "_e_step_half_inner", fake_inner)

    stats = ppca_impl._latent_statistics(
        dataset, None, np.zeros((8, q), dtype=np.complex64), 4, disc_type_mean="cubic", disc_type="linear_interp"
    )

    np.testing.assert_allclose(stats["t"], [0 + 3, 1 + 2 + 4])
    np.testing.assert_allclose(stats["H"][:, 0, 1], [3, 7])
    np.testing.assert_allclose(stats["h"][:, 1], [6, 14])
    np.testing.assert_allclose(stats["y_norm_sq"], [12, 28])
    dataset.tilt_series_flag = False
    stats = ppca_impl._latent_statistics(
        dataset, None, np.zeros((8, q), dtype=np.complex64), 4, disc_type_mean="cubic", disc_type="linear_interp"
    )
    np.testing.assert_allclose(stats["t"], [0, 1, 2, 3, 4])


def _run_e_step_no_stats(d, **kwargs):
    from recovar.ppca.ppca import E_M_step_batch_half, _tri_size

    lhs_init = jnp.zeros((d["half_volume_size"], _tri_size(d["basis_size"])), dtype=np.float32)
    rhs_init = jnp.zeros((d["half_volume_size"], d["basis_size"]), dtype=np.complex64)
    return E_M_step_batch_half(
        d["images_half"], lhs_init, rhs_init, d["mean_full"], d["W_half"], d["CTF_params"],
        d["rotation_matrices"], d["translations"], d["image_shape"], d["volume_shape"], d["grid_size"],
        d["voxel_size"], d["noise_variance_half"], d["ctf_evaluator"], compute_ll=True, compute_stats=False,
        **kwargs,
    )  # fmt: skip


def _e_step_inner_outputs(d, compute_ll=True):
    from recovar.ppca.ppca import _e_step_half_inner

    return _e_step_half_inner(
        jnp.asarray(d["images_half"]), jnp.asarray(d["mean_full"]), jnp.asarray(d["W_half"]), d["CTF_params"],
        d["rotation_matrices"], d["translations"], d["voxel_size"], d["noise_variance_half"], d["image_shape"],
        d["volume_shape"], d["ctf_evaluator"], compute_ll, "cubic", "linear_interp",
        jnp.ones(d["basis_size"], dtype=np.float32),
    )  # fmt: skip


def _per_image_statistics(d):
    return [np.asarray(x, dtype=np.float64) for x in _e_step_inner_outputs(d)[7:13]]  # H, g, h, t, nu, y_norm_sq


def _give_images_a_contrast(d, contrasts, rng, noise=0.05):
    """Replace the images by contrast * projected mean + noise, so that the contrast is identifiable."""
    d["translations"] = np.zeros_like(np.asarray(d["translations"]))
    whitened_mean = np.asarray(_e_step_inner_outputs(d, compute_ll=False)[4])
    scale = np.sqrt(np.mean(np.abs(whitened_mean) ** 2))
    perturbation = rng.normal(size=whitened_mean.shape) + 1j * rng.normal(size=whitened_mean.shape)
    whitened = np.asarray(contrasts)[:, None] * whitened_mean + noise * scale * perturbation
    d["images_half"] = (whitened * np.sqrt(np.asarray(d["noise_variance_half"]))).astype(np.complex64)
    return d


def test_E_M_step_batch_half_groups_share_one_latent():
    """Tilt series: the images of one particle share a latent, whose posterior uses the summed statistics."""
    rng = np.random.default_rng(7)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=6, basis_size=2)
    group_ids = np.array([0, 0, 0, 1, 1, 2], dtype=np.int32)

    _, _, ez, smz, _, _, mean_c, _, _, _ = _run_e_step_no_stats(d, group_ids=group_ids)
    ez, smz = np.asarray(ez, dtype=np.float64), np.asarray(smz, dtype=np.float64)

    H, g, h, _t, _nu, _y = _per_image_statistics(d)
    for group in range(3):
        members = group_ids == group
        precision = H[members].sum(0) + np.eye(2)
        expected = np.linalg.solve(precision, (g[members] - h[members]).sum(0))
        second = np.linalg.inv(precision) + np.outer(expected, expected)
        for image in np.flatnonzero(members):
            np.testing.assert_allclose(ez[image], expected, rtol=2e-4, atol=1e-5)
            np.testing.assert_allclose(smz[image], second, rtol=2e-4, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(mean_c), 1.0)

    # One image per group is the single-particle E-step.
    _, _, ez_single, smz_single, *_ = _run_e_step_no_stats(d)
    _, _, ez_own, smz_own, *_ = _run_e_step_no_stats(d, group_ids=np.arange(6, dtype=np.int32))
    np.testing.assert_allclose(np.asarray(ez_own), np.asarray(ez_single), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(np.asarray(smz_own), np.asarray(smz_single), rtol=1e-5, atol=1e-6)
    # Sharing a latent changes the answer.
    assert not np.allclose(ez, np.asarray(ez_single), rtol=1e-2)


def test_E_M_step_batch_half_groups_add_the_loading_covariance_of_every_image():
    """Variational E-step of a group: the loading-covariance precision of its images adds up too."""
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(11)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=5, basis_size=2)
    group_ids = np.array([0, 0, 1, 1, 1], dtype=np.int32)
    n_shells = ppca_impl._n_loading_covariance_shells(d["image_shape"])
    cov_shell = jnp.asarray(np.tile(np.array([[0.1, 0.025], [0.025, 0.05]], dtype=np.float32), (n_shells, 1, 1)))

    _, _, ez, smz, *_ = _run_e_step_no_stats(d, group_ids=group_ids, loading_cov_shell=cov_shell)

    ctf_squared = (
        d["ctf_evaluator"](d["CTF_params"], d["image_shape"], d["voxel_size"], half_image=True) ** 2
        / d["noise_variance_half"]
    )
    added = np.asarray(
        ppca_impl._loading_covariance_latent_precision(ctf_squared, cov_shell, d["image_shape"]), dtype=np.float64
    )
    H, g, h, _t, _nu, _y = _per_image_statistics(d)
    for group in range(2):
        members = group_ids == group
        precision = (H[members] + added[members]).sum(0) + np.eye(2)
        expected = np.linalg.solve(precision, (g[members] - h[members]).sum(0))
        for image in np.flatnonzero(members):
            np.testing.assert_allclose(np.asarray(ez)[image], expected, rtol=2e-4, atol=1e-5)
            np.testing.assert_allclose(
                np.asarray(smz)[image], np.linalg.inv(precision) + np.outer(expected, expected), rtol=2e-4, atol=1e-5
            )


def test_E_M_step_batch_half_groups_share_one_contrast():
    """With a contrast model, a group gets one contrast posterior from its summed statistics."""
    from recovar.ppca import contrast_posterior

    rng = np.random.default_rng(8)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=5, basis_size=2)
    d = _give_images_a_contrast(d, [0.7, 0.7, 1.3, 1.3, 1.3], rng)
    group_ids = np.array([0, 0, 1, 1, 1], dtype=np.int32)
    nodes, weights = contrast_posterior.make_contrast_quadrature(rule="gauss_legendre", interval=(0.0, 2.0))
    kwargs = dict(contrast_mode="marginalize", contrast_grid=jnp.asarray(nodes), contrast_weights=jnp.asarray(weights))

    moments = {}
    _, _, ez, _, _, _, mean_c, marginal_ll, _, _ = _run_e_step_no_stats(
        d, group_ids=group_ids, moments_out=moments, **kwargs
    )

    stats = _per_image_statistics(d)
    summed = [np.stack([x[group_ids == k].sum(0) for k in range(2)]).astype(np.float32) for x in stats]
    reference = contrast_posterior.solve_latent_posterior(
        H=jnp.asarray(summed[0]), g=jnp.asarray(summed[1]), h=jnp.asarray(summed[2]), t=jnp.asarray(summed[3]),
        nu=jnp.asarray(summed[4]), y_norm_sq=jnp.asarray(summed[5]), lambdas=jnp.ones(2), contrast_mode="marginalize",
        contrast_nodes=jnp.asarray(nodes), contrast_weights=jnp.asarray(weights), contrast_mean=1.0,
        contrast_variance=np.inf,
    )  # fmt: skip
    np.testing.assert_allclose(np.asarray(mean_c), np.asarray(reference.mean_c)[group_ids], rtol=2e-3, atol=1e-4)
    np.testing.assert_allclose(np.asarray(ez), np.asarray(reference.mean_z)[group_ids], rtol=2e-3, atol=1e-4)
    np.testing.assert_allclose(float(marginal_ll), float(np.sum(reference.marginal_ll)), rtol=1e-4)
    np.testing.assert_allclose(np.asarray(mean_c), [0.7, 0.7, 1.3, 1.3, 1.3], atol=0.1)
    np.testing.assert_allclose(
        np.asarray(moments["second_moment_c"]), np.asarray(reference.second_moment_c)[group_ids], rtol=2e-3
    )
    # The statistics for fixed loadings stay one row per image.
    np.testing.assert_allclose(np.asarray(moments["H"]), stats[0], rtol=1e-5, atol=1e-6)


def test_em_rejects_an_unknown_tilt_latent():
    from recovar.ppca import ppca as ppca_impl

    with pytest.raises(ValueError, match="tilt_latent must be"):
        ppca_impl.EM(None, None, np.zeros((8, 2)), np.ones((8, 2)), tilt_latent="tilt")


def test_mean_contrast_posterior_is_the_joint_gaussian_of_contrast_and_latent():
    """y = c m + B z + noise: the moments are those of the Gaussian in (c, z), solved densely here."""
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(21)
    n, d, q = 3, 40, 2
    prior_mean, prior_variance = 1.0, 0.09
    B = rng.normal(size=(n, d, q))
    m = rng.normal(size=(n, d))
    y = rng.normal(size=(n, d)) + 1.3 * m
    H = np.einsum("ndk,ndl->nkl", B, B)
    g, h = np.einsum("ndk,nd->nk", B, y), np.einsum("ndk,nd->nk", B, m)
    t, nu = np.einsum("nd,nd->n", y, m), np.einsum("nd,nd->n", m, m)

    out = ppca_impl._mean_contrast_posterior(
        *(jnp.asarray(x, dtype=np.float64) for x in (H, g, h, t, nu)), prior_mean, prior_variance
    )
    mean_c, second_c, mean_z, mean_cz, second_z = (np.asarray(x, dtype=np.float64) for x in out)

    for i in range(n):
        design = np.concatenate([m[i][:, None], B[i]], axis=1)  # y = design @ (c, z) + noise
        precision = design.T @ design + np.diag([1.0 / prior_variance, *np.ones(q)])
        covariance = np.linalg.inv(precision)
        mean = covariance @ (design.T @ y[i] + np.array([prior_mean / prior_variance, *np.zeros(q)]))
        second = covariance + np.outer(mean, mean)
        np.testing.assert_allclose(mean_c[i], mean[0], rtol=1e-4)
        np.testing.assert_allclose(second_c[i], second[0, 0], rtol=1e-4)
        np.testing.assert_allclose(mean_z[i], mean[1:], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(mean_cz[i], second[0, 1:], rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(second_z[i], second[1:, 1:], rtol=1e-4, atol=1e-6)


def test_undetermined_loadings_bias_the_particle_contrast_low_but_not_the_mean_contrast():
    """Loadings known only through a wide posterior, images with little signal (m^H m about 20): with
    y = c A (mu + W z) the evidence of the latent falls with c (as c^-q) and pulls the contrast far below
    the truth; with y = c A mu + A W z it does not."""
    from recovar.ppca import contrast_posterior
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(31)
    q = 6
    d = _make_em_step_test_data(rng, grid_size=8, n_images=64, basis_size=q)
    d["W_half"] = jnp.zeros_like(d["W_half"])  # nothing learned yet
    d["translations"] = np.zeros_like(np.asarray(d["translations"]))
    # Scale the mean so that each whitened projection has m^H m = 20 on average, then draw
    # images = contrast * projection + unit whitened noise.
    nu = _per_image_statistics(d)[4]
    d["mean_full"] = d["mean_full"] * np.sqrt(20.0 / np.mean(nu)).astype(np.float32)
    whitened_mean = np.asarray(_e_step_inner_outputs(d, compute_ll=False)[4])
    truth = 1.0 + 0.2 * rng.standard_normal(64)
    noise = (rng.normal(size=whitened_mean.shape) + 1j * rng.normal(size=whitened_mean.shape)) / np.sqrt(2.0)
    whitened = truth[:, None] * whitened_mean + noise
    d["images_half"] = (whitened * np.sqrt(np.asarray(d["noise_variance_half"]))).astype(np.complex64)

    n_shells = ppca_impl._n_loading_covariance_shells(d["image_shape"])
    cov_shell = jnp.asarray(np.tile(1.0e3 * np.eye(q, dtype=np.float32), (n_shells, 1, 1)))
    nodes, weights = contrast_posterior.make_contrast_quadrature(rule="gauss_legendre", interval=(0.0, 2.0))
    kwargs = dict(
        contrast_mode="marginalize", contrast_grid=jnp.asarray(nodes), contrast_weights=jnp.asarray(weights),
        contrast_mean=1.0, contrast_variance=0.25, loading_cov_shell=cov_shell,
    )  # fmt: skip

    particle = np.asarray(_run_e_step_no_stats(d, **kwargs)[6])
    mean_only = np.asarray(_run_e_step_no_stats(d, contrast_scales="mean", **kwargs)[6])

    _H, _g, _h, t, nu, _y = _per_image_statistics(d)
    least_squares = (t + 1.0 / 0.25) / (nu + 1.0 / 0.25)  # posterior mean of c when W = 0
    np.testing.assert_allclose(mean_only, least_squares, rtol=1e-3)
    assert abs(np.mean(mean_only) - 1.0) < 0.1
    assert np.mean(particle) < 0.8


def test_E_M_step_batch_half_mean_contrast_with_groups():
    """Groups and the mean-only contrast: one Gaussian posterior per group from the summed statistics."""
    from recovar.ppca import ppca as ppca_impl

    rng = np.random.default_rng(41)
    d = _make_em_step_test_data(rng, grid_size=8, n_images=5, basis_size=2)
    d = _give_images_a_contrast(d, [0.7, 0.7, 1.3, 1.3, 1.3], rng)
    group_ids = np.array([0, 0, 1, 1, 1], dtype=np.int32)
    moments = {}
    _, _, ez, smz, _, _, mean_c, _, _, _ = _run_e_step_no_stats(
        d, group_ids=group_ids, contrast_mode="marginalize", contrast_scales="mean", contrast_variance=0.09,
        moments_out=moments,
    )  # fmt: skip

    stats = _per_image_statistics(d)
    summed = [np.stack([x[group_ids == k].sum(0) for k in range(2)]) for x in stats[:5]]
    reference = ppca_impl._mean_contrast_posterior(*(jnp.asarray(x, dtype=np.float32) for x in summed), 1.0, 0.09)
    np.testing.assert_allclose(np.asarray(mean_c), np.asarray(reference[0])[group_ids], rtol=2e-3)
    np.testing.assert_allclose(np.asarray(moments["second_moment_c"]), np.asarray(reference[1])[group_ids], rtol=2e-3)
    np.testing.assert_allclose(np.asarray(ez), np.asarray(reference[2])[group_ids], rtol=2e-3, atol=1e-4)
    np.testing.assert_allclose(np.asarray(smz), np.asarray(reference[4])[group_ids], rtol=2e-3, atol=1e-4)
    np.testing.assert_allclose(np.asarray(mean_c), [0.7, 0.7, 1.3, 1.3, 1.3], atol=0.1)


def test_em_rejects_an_unknown_contrast_scaling():
    from recovar.ppca import ppca as ppca_impl

    with pytest.raises(ValueError, match="contrast_scales must be"):
        ppca_impl.EM(None, None, np.zeros((8, 2)), np.ones((8, 2)), contrast_scales="both")


def _premultiplied(d):
    """``d`` with every image multiplied by its CTF, and the dataset that stores such images."""
    ctf_half = np.asarray(d["ctf_evaluator"](d["CTF_params"], d["image_shape"], d["voxel_size"], half_image=True))
    stored = SimpleNamespace(
        premultiplied_ctf=True,
        ctf_evaluator=d["ctf_evaluator"],
        image_shape=d["image_shape"],
        voxel_size=d["voxel_size"],
        noise=SimpleNamespace(
            get_half=lambda indices: d["noise_variance_half"][np.asarray(indices)],
            get=lambda indices: d["noise_variance"][np.asarray(indices)],
        ),
    )
    return {**d, "images_half": (np.asarray(d["images_half"]) * ctf_half).astype(np.complex64)}, stored, ctf_half


def test_premultiplied_images_get_the_squared_ctf_and_the_noise_times_the_squared_ctf():
    from recovar.ppca import ppca as ppca_impl

    d = _make_em_step_test_data(np.random.default_rng(3), grid_size=8, n_images=4, basis_size=2)
    _, stored, ctf_half = _premultiplied(d)
    indices = np.array([2, 0, 3])
    params = d["CTF_params"][indices]
    floor = ppca_impl.PREMULTIPLIED_NOISE_FLOOR
    assert 0 < floor <= 1e-3

    evaluator = ppca_impl._image_ctf_evaluator(stored)
    np.testing.assert_allclose(
        np.asarray(evaluator(params, d["image_shape"], d["voxel_size"], half_image=True)),
        ctf_half[indices] ** 2,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(ppca_impl._image_noise_variance(stored, indices, params)),
        d["noise_variance_half"][indices] * (ctf_half[indices] ** 2 + floor),
        rtol=1e-6,
    )
    ctf_full = np.asarray(d["ctf_evaluator"](params, d["image_shape"], d["voxel_size"]))
    np.testing.assert_allclose(np.asarray(evaluator(params, d["image_shape"], d["voxel_size"])), ctf_full**2, rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(ppca_impl._image_noise_variance(stored, indices, params, half_image=False)),
        d["noise_variance"][indices] * (ctf_full**2 + floor),
        rtol=1e-6,
    )

    # Images stored as recorded keep the objects of the dataset: that path does not change.
    stored.premultiplied_ctf = False
    noise = object()
    stored.noise = SimpleNamespace(get_half=lambda indices: noise)
    assert ppca_impl._image_ctf_evaluator(stored) is stored.ctf_evaluator
    assert ppca_impl._image_noise_variance(stored, indices, params) is noise
    del stored.premultiplied_ctf
    assert ppca_impl._image_ctf_evaluator(stored) is stored.ctf_evaluator
    assert ppca_impl._image_noise_variance(stored, indices, params) is noise


@pytest.mark.parametrize("floor", [1e-10, None])
def test_e_step_of_premultiplied_images_is_that_of_the_images_before_the_multiplication(monkeypatch, floor):
    """``C y`` with the CTF ``C^2`` and the noise ``(C^2 + floor) sigma^2`` has the statistics of ``y`` with ``C``
    and the noise ``(1 + floor / C^2) sigma^2``: the images before the multiplication, with more noise where the
    CTF is small (none without the floor). The floor moves the statistics by up to 0.4% in this example, so the
    comparison with ``sigma^2`` itself would test the example and not the code."""
    from recovar.ppca import ppca as ppca_impl

    rtol = 2e-4
    if floor is not None:
        monkeypatch.setattr(ppca_impl, "PREMULTIPLIED_NOISE_FLOOR", floor)
    d = _make_em_step_test_data(np.random.default_rng(19), grid_size=8, n_images=5, basis_size=2)
    multiplied, stored, ctf_half = _premultiplied(d)
    more_noise = 1 + ppca_impl.PREMULTIPLIED_NOISE_FLOOR / ctf_half.astype(np.float64) ** 2
    before = {**d, "noise_variance_half": (np.asarray(d["noise_variance_half"]) * more_noise).astype(np.float32)}
    recorded = _per_image_statistics(before)
    outputs = _run_e_step_no_stats(before, contrast_mode="marginalize", contrast_scales="mean", contrast_variance=0.09)

    indices = np.arange(d["n_images"])
    multiplied["noise_variance_half"] = np.asarray(ppca_impl._image_noise_variance(stored, indices, d["CTF_params"]))
    multiplied["ctf_evaluator"] = ppca_impl._image_ctf_evaluator(stored)
    premultiplied = _per_image_statistics(multiplied)
    premultiplied_outputs = _run_e_step_no_stats(
        multiplied, contrast_mode="marginalize", contrast_scales="mean", contrast_variance=0.09
    )

    for name, expected, actual in zip(("H", "g", "h", "t", "nu"), recorded[:5], premultiplied[:5]):
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol * np.abs(expected).max(), err_msg=name)
    for index, name in ((2, "E[z]"), (3, "E[z z^T]"), (6, "E[c]")):
        expected = np.asarray(outputs[index], dtype=np.float64)
        np.testing.assert_allclose(
            np.asarray(premultiplied_outputs[index], dtype=np.float64),
            expected,
            rtol=5 * rtol,
            atol=5 * rtol * np.abs(expected).max(),
            err_msg=name,
        )


@pytest.mark.gpu
def test_m_step_sums_of_premultiplied_images_are_those_of_the_images_before_the_multiplication(gpu_device):
    from recovar.ppca import ppca as ppca_impl

    assert jax.devices()[0] == gpu_device, "Run this native test with a GPU default backend"
    d = _make_em_step_test_data(np.random.default_rng(23), grid_size=8, n_images=5, basis_size=2)
    multiplied, stored, _ = _premultiplied(d)
    indices = np.arange(d["n_images"])
    multiplied["noise_variance_half"] = np.asarray(ppca_impl._image_noise_variance(stored, indices, d["CTF_params"]))
    multiplied["ctf_evaluator"] = ppca_impl._image_ctf_evaluator(stored)

    def sums(inputs):
        lhs = jnp.zeros((inputs["half_volume_size"], ppca_impl._tri_size(inputs["basis_size"])), dtype=np.float32)
        rhs = jnp.zeros((inputs["half_volume_size"], inputs["basis_size"]), dtype=np.complex64)
        out = ppca_impl.E_M_step_batch_half(
            inputs["images_half"], lhs, rhs, inputs["mean_full"], inputs["W_half"], inputs["CTF_params"],
            inputs["rotation_matrices"], inputs["translations"], inputs["image_shape"], inputs["volume_shape"],
            inputs["grid_size"], inputs["voxel_size"], inputs["noise_variance_half"], inputs["ctf_evaluator"],
            compute_ll=False,
        )  # fmt: skip
        return np.asarray(out[0], dtype=np.float64), np.asarray(out[1])

    for expected, actual in zip(sums(d), sums(multiplied)):
        np.testing.assert_allclose(actual, expected, rtol=3e-3, atol=3e-3 * np.abs(expected).max())


def test_em_refuses_the_residual_noise_update_for_premultiplied_images():
    from recovar.ppca import ppca as ppca_impl

    stored = SimpleNamespace(premultiplied_ctf=True)
    with pytest.raises(NotImplementedError, match="premultiplied"):
        ppca_impl.EM(stored, None, np.zeros((8, 2)), np.ones((8, 2)), update_noise=True)
