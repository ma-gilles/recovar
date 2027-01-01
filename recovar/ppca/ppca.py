"""Direct PPCA implementation ported onto the current recovar APIs."""

import functools
import logging
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

import recovar.core.fourier_transform_utils as ftu
from recovar import core, utils
from recovar.core import linalg
from recovar.ppca.triangular import _tri_size, unpack_tri_to_full

logger = logging.getLogger(__name__)


def _materialize_halfsets(dataset):
    """Split a CryoEMDataset into its two halfset datasets.

    Called once at the start of :func:`EM`; the returned list is reused
    across all iterations so that file handles, mmaps, and noise models
    stay stable.
    """
    if hasattr(dataset, "materialize_halfset_datasets"):
        return list(dataset.materialize_halfset_datasets())
    raise TypeError(f"Expected a CryoEMDataset with halfset support, got {type(dataset).__name__}")


def _prepare_mean_estimate_for_slicing(mean_estimate, mean_estimate_raw, volume_shape, disc_type_mean):
    """Return the mean representation expected by ``slice_volume``.

    ``slice_volume(..., disc_type="cubic")`` expects cubic B-spline
    coefficients, not raw Fourier samples. Callers can either pass raw Fourier
    data via ``mean_estimate_raw`` or pass precomputed coefficients directly via
    ``mean_estimate``.
    """
    if disc_type_mean != "cubic":
        return mean_estimate
    if mean_estimate_raw is None:
        return mean_estimate
    return core.precompute_cubic_coefficients(mean_estimate_raw, volume_shape)


def compute_Cz_from_second_moments(second_moment_zs):
    """
    Compute the empirical posterior covariance Ĉ_z = (1/N) Σ_n E[z_n z_n^T | y_n].

    Args:
        second_moment_zs: Array of shape (N, q, q) containing E[z_n z_n^T | y_n] for each sample
                          where E[z_n z_n^T | y_n] = Σ_n + μ_n μ_n^T

    Returns:
        C_z: The empirical posterior covariance of shape (q, q)
    """
    return jnp.mean(second_moment_zs, axis=0)


batch_over_vol_slice_volume = jax.vmap(core.slice_volume, in_axes=(1, None, None, None, None), out_axes=1)


batch_over_vol_adjoint_slice_volume = jax.vmap(
    core.adjoint_slice_volume, in_axes=(-1, None, None, None, None), out_axes=-1
)


_half_slice_volume = functools.partial(core.slice_volume, half_volume=True, half_image=True)
batch_over_vol_slice_volume_half = jax.vmap(_half_slice_volume, in_axes=(1, None, None, None, None), out_axes=1)

_half_adjoint_slice_volume = functools.partial(core.adjoint_slice_volume, half_image=True, half_volume=True)
batch_over_vol_adjoint_slice_volume_half = jax.vmap(
    _half_adjoint_slice_volume, in_axes=(-1, None, None, None, None), out_axes=-1
)


def _e_step_half_inner(
    images_half,
    mean,
    W_half,
    CTF_params,
    rotation_matrices,
    translations,
    voxel_size,
    noise_variance_half,
    image_shape,
    volume_shape,
    ctf_evaluator,
    compute_ll,
    disc_type_mean,
    disc_type,
    z_prior_precision_diag,  # (q,) array of 1/var per dim. Use jnp.ones(q) for identity prior.
    mean_for_statistics=None,
):
    """JIT'd E-step core: computes sufficient stats and c=1 posterior.

    ``mean_for_statistics`` (prepared like ``mean``): the mean in the statistics ``h``, ``t`` and
    ``nu``, when it is not the one the M-step subtracts (``mean``, whose whitened projection is
    returned). See ``statistics_means`` of :func:`EM`.

    Returns sufficient statistics (H, g, h, t, nu, y_norm_sq) plus
    noise-whitened images/mean/CTF for backprojection, and the standard
    (c=1) posterior moments.

    Contrast dispatch happens OUTSIDE JIT in E_M_step_batch_half.
    """
    w_1d = linalg.half_spectrum_last_axis_weights(image_shape[1])
    rfft_w = jnp.tile(w_1d, (image_shape[0], 1)).reshape(-1)

    images_half = core.translate_images(images_half, translations, image_shape, half_image=True) / jnp.sqrt(
        noise_variance_half
    )
    CTF_half = ctf_evaluator(CTF_params, image_shape, voxel_size, half_image=True) / jnp.sqrt(noise_variance_half)

    projected_mean_half = core.slice_volume(
        mean, rotation_matrices, image_shape, volume_shape, disc_type_mean, half_image=True
    )
    projected_mean_half = (
        projected_mean_half
        * ctf_evaluator(CTF_params, image_shape, voxel_size, half_image=True)
        / jnp.sqrt(noise_variance_half)
    )

    statistics_mean_half = projected_mean_half
    if mean_for_statistics is not None:
        statistics_mean_half = (
            core.slice_volume(
                mean_for_statistics, rotation_matrices, image_shape, volume_shape, disc_type_mean, half_image=True
            )
            * ctf_evaluator(CTF_params, image_shape, voxel_size, half_image=True)
            / jnp.sqrt(noise_variance_half)
        )

    ctf_squared_half = CTF_half**2

    PW_half = batch_over_vol_slice_volume_half(W_half, rotation_matrices, image_shape, volume_shape, disc_type)
    PW_half *= CTF_half[:, None, :]

    PW_w = jnp.conj(PW_half) * rfft_w[None, None, :]

    # Sufficient statistics for latent posterior
    H = (PW_w @ PW_half.transpose(0, 2, 1)).real
    g = (PW_w @ images_half[..., None]).real.squeeze(-1)
    h = (PW_w @ statistics_mean_half[..., None]).real.squeeze(-1)
    t = jnp.sum(rfft_w * jnp.real(jnp.conj(images_half) * statistics_mean_half), axis=-1)
    nu = jnp.sum(rfft_w * jnp.real(jnp.conj(statistics_mean_half) * statistics_mean_half), axis=-1)
    y_norm_sq = jnp.sum(rfft_w * jnp.real(jnp.conj(images_half) * images_half), axis=-1)

    # Standard c=1 posterior (always computed — used for LL and as fallback).
    # Caller always supplies z_prior_precision_diag (a (q,) array). For the
    # default identity prior z ~ N(0, I), pass jnp.ones(q). For a calibrated
    # prior z ~ N(0, diag(eig)), pass 1/eig.
    M_n = H + jnp.diag(z_prior_precision_diag)
    b_n = (g - h)[..., None]
    M_n_inv = jax.numpy.linalg.pinv(M_n, hermitian=True)
    expected_zs = (M_n_inv @ b_n).squeeze(-1)
    second_moment_zs = M_n_inv + linalg.broadcast_outer(expected_zs, jnp.conj(expected_zs))

    ll_sum = jnp.array(0.0, dtype=images_half.dtype)
    if compute_ll:
        u = b_n.squeeze(-1)
        quad = jnp.real(jnp.sum(jnp.conj(u) * (M_n_inv @ u[..., None]).squeeze(-1), axis=-1))
        r2 = jnp.sum(rfft_w * jnp.real(jnp.conj(images_half) * images_half), axis=-1)
        centered_half = images_half - statistics_mean_half
        r2 = jnp.sum(rfft_w * jnp.real(jnp.conj(centered_half) * centered_half), axis=-1)
        L = jnp.linalg.cholesky(M_n)
        logdetM = 2.0 * jnp.sum(jnp.log(jnp.real(jnp.diagonal(L, axis1=1, axis2=2))), axis=-1)
        d_n = np.prod(image_shape)
        ll_per_image = -0.5 * (d_n * jnp.log(2.0 * jnp.pi) + r2 - quad + logdetM)
        ll_sum = jnp.sum(ll_per_image)

    # Whitened residual power per half-pixel, summed over batch (c=1 approximation).
    # Used by the noise update: new_σ²(k) ≈ σ²_old(k) * <|r_w|²>_shell.
    Wz = jnp.einsum("bqp,bq->bp", PW_half, expected_zs)
    residual_w = images_half - projected_mean_half - Wz
    residual_power_half = jnp.sum(jnp.real(jnp.conj(residual_w) * residual_w), axis=0)

    return (
        expected_zs,
        second_moment_zs,
        ctf_squared_half,
        images_half,
        projected_mean_half,
        CTF_half,
        ll_sum,
        H,
        g,
        h,
        t,
        nu,
        y_norm_sq,
        residual_power_half,
    )


def E_M_step_batch_half(
    images_half,
    lhs_summed,
    rhs_summed,
    mean,
    W_half,
    CTF_params,
    rotation_matrices,
    translations,
    image_shape,
    volume_shape,
    grid_size,
    voxel_size,
    noise_variance_half,
    ctf_evaluator,
    compute_ll,
    disc_type_mean="cubic",
    disc_type="linear_interp",
    compute_stats=True,
    contrast_mode="none",
    contrast_grid=None,
    contrast_weights=None,
    eigenvalues=None,
    contrast_mean=1.0,
    contrast_variance=np.inf,
    loading_cov_shell=None,
    moments_out=None,
    group_ids=None,
    contrast_scales="particle",
    mean_for_statistics=None,
):
    """Half-spectrum, upper-triangular-LHS variant of :func:`E_M_step_batch`.

    ``mean_for_statistics``: the mean the E-step compares the images with (statistics ``h``,
    ``t``, ``nu``) when it differs from ``mean``, which the right-hand side of the M-step
    subtracts (``statistics_means`` of :func:`EM`).

    E-step is JIT'd. LHS backprojection uses the fused CUDA kernel.
    When contrast_mode != "none", uses contrast-weighted moments:
      LHS += CTF² ⊗ E[c²zz^T],  RHS += CTF·y·E[cz]^T - CTF·Aμ·E[c²z]^T

    ``loading_cov_shell`` ``(n_shells, q, q)``: shell-averaged posterior covariance of the
    loadings. When given, the E-step is variational: the latent precision is averaged over the
    posterior of W (:func:`_loading_covariance_latent_precision`).

    ``moments_out``: optional dict; receives ``second_moment_c`` (``E[c^2 | y]`` per image) and the
    statistics ``H``, ``g``, ``h`` of the latent likelihood for fixed loadings (``H`` without the
    loading-covariance term).

    ``group_ids`` (one integer in ``[0, batch)`` per image): images with the same id share one
    latent variable and one contrast, as the tilt images of a cryo-ET particle do. Their
    statistics add up, the posterior is that of the group, and every image enters the M-step
    sums with the posterior moments of its group. The moments are still returned per image.

    ``contrast_scales`` (with a contrast model): ``"particle"`` is ``y = c A (mu + W z)``, solved
    by quadrature over ``c``. ``"mean"`` is ``y = c A mu + A W z``: the contrast multiplies the
    mean only and the latent carries the amplitude of the deviation (:func:`_mean_contrast_posterior`).
    """
    basis_size = W_half.shape[1]
    tri_i, tri_j = np.triu_indices(basis_size)

    from recovar.ppca import contrast_posterior

    # --- JIT'd E-step: sufficient stats + c=1 posterior ---
    # When `eigenvalues` is provided AND contrast_mode == "none", use it as the
    # c=1 prior variance per component (z_k ~ N(0, eigenvalues[k])). Otherwise
    # default to the identity prior (jnp.ones).
    if eigenvalues is not None and contrast_mode == "none":
        z_prior_precision_diag = 1.0 / jnp.maximum(jnp.asarray(eigenvalues, dtype=W_half.real.dtype), 1e-12)
    else:
        z_prior_precision_diag = jnp.ones(basis_size, dtype=W_half.real.dtype)
    (
        expected_zs,
        second_moment_zs,
        ctf_squared_half,
        images_half_w,
        projected_mean_half_w,
        CTF_half,
        ll_sum,
        H,
        g,
        h,
        t,
        nu,
        y_norm_sq,
        residual_power_half,
    ) = _e_step_half_inner(
        images_half,
        mean,
        W_half,
        CTF_params,
        rotation_matrices,
        translations,
        voxel_size,
        noise_variance_half,
        image_shape,
        volume_shape,
        ctf_evaluator,
        compute_ll,
        disc_type_mean,
        disc_type,
        z_prior_precision_diag,
        mean_for_statistics=mean_for_statistics,
    )
    H_fixed_loadings = H
    if loading_cov_shell is not None:
        H = H + _loading_covariance_latent_precision(ctf_squared_half, loading_cov_shell, image_shape).astype(H.dtype)
    # Statistics of the latent likelihood, one row per image; with group_ids one row per group
    # slot (as many slots as images, the unused ones zero, so the compiled shapes do not change).
    H_latent, g_latent, h_latent, t_latent, nu_latent, y_norm_sq_latent = H, g, h, t, nu, y_norm_sq
    if group_ids is not None:
        group_ids = jnp.asarray(group_ids, dtype=jnp.int32)
        H_latent, g_latent, h_latent, t_latent, nu_latent, y_norm_sq_latent = (
            jax.ops.segment_sum(stat, group_ids, num_segments=H.shape[0]) for stat in (H, g, h, t, nu, y_norm_sq)
        )
    if contrast_mode == "none" and (loading_cov_shell is not None or group_ids is not None):
        M_inv = jnp.linalg.inv(H_latent + jnp.diag(z_prior_precision_diag)[None])
        expected_zs = jnp.einsum("bkl,bl->bk", M_inv, g_latent - h_latent)
        second_moment_zs = M_inv + linalg.broadcast_outer(expected_zs, jnp.conj(expected_zs))
        if group_ids is not None:
            expected_zs, second_moment_zs = expected_zs[group_ids], second_moment_zs[group_ids]
    ## TODO: WHY IS THIS OUTSIDE OF JIT?
    # --- Contrast dispatch (outside JIT) ---
    marginal_ll_batch = None
    if contrast_mode == "none":
        mean_cz = expected_zs
        mean_c2z = expected_zs
        second_moment_czz = second_moment_zs
        mean_c = jnp.ones(expected_zs.shape[0])
        second_moment_c = mean_c
    elif contrast_scales == "mean":
        mean_c, second_moment_c, expected_zs, mean_c2z, second_moment_zs = _mean_contrast_posterior(
            H_latent, g_latent, h_latent, t_latent, nu_latent, contrast_mean, contrast_variance
        )
        # M-step sums of y = c A mu + A W z: lhs CTF^2 E[z z^T], rhs CTF y E[z]^T - CTF A mu E[c z]^T.
        mean_cz, second_moment_czz = expected_zs, second_moment_zs
        if group_ids is not None:
            mean_c, second_moment_c, expected_zs, mean_cz, mean_c2z, second_moment_zs, second_moment_czz = (
                moment[group_ids]
                for moment in (
                    mean_c,
                    second_moment_c,
                    expected_zs,
                    mean_cz,
                    mean_c2z,
                    second_moment_zs,
                    second_moment_czz,
                )
            )
    else:
        if eigenvalues is None:
            eigenvalues = jnp.ones(basis_size)
        result = contrast_posterior.solve_latent_posterior(
            H=H_latent,
            g=g_latent,
            h=h_latent,
            t=t_latent,
            nu=nu_latent,
            y_norm_sq=y_norm_sq_latent,
            lambdas=eigenvalues,
            contrast_mode=contrast_mode,
            contrast_nodes=contrast_grid,
            contrast_weights=contrast_weights,
            contrast_mean=contrast_mean,
            contrast_variance=contrast_variance,
        )
        expected_zs = result.mean_z
        second_moment_zs = result.second_moment_z
        mean_cz = result.mean_cz
        mean_c2z = result.mean_c2z
        second_moment_czz = result.second_moment_czz
        mean_c = result.mean_c
        second_moment_c = result.second_moment_c
        marginal_ll_batch = result.marginal_ll
        if group_ids is not None:
            # Every image carries the posterior of its group; a group's likelihood counts once.
            expected_zs, second_moment_zs, mean_cz, mean_c2z, second_moment_czz, mean_c, second_moment_c = (
                moment[group_ids]
                for moment in (
                    expected_zs,
                    second_moment_zs,
                    mean_cz,
                    mean_c2z,
                    second_moment_czz,
                    mean_c,
                    second_moment_c,
                )
            )
            marginal_ll_batch = marginal_ll_batch[jnp.asarray(np.unique(np.asarray(group_ids)))]
    if moments_out is not None:
        moments_out["second_moment_c"] = second_moment_c
        moments_out.update(H=H_fixed_loadings, g=g, h=h)

    # --- backprojection ---
    if compute_stats:
        half_volume_size = lhs_summed.shape[0]
        # LHS uses E[c²zz^T] (= E[zz^T] when c=1)
        second_moment_tri = second_moment_czz[:, tri_i, tri_j]
        ctf_squared_full = ftu.half_image_to_full_image(ctf_squared_half, image_shape)
        _max_r = image_shape[0] // 2 - 1

        n_images = ctf_squared_full.shape[0]
        real_dtype = lhs_summed.dtype
        from recovar.cuda_backproject import per_image_backproject

        ctf2_bp = per_image_backproject(
            jnp.zeros((half_volume_size, n_images), dtype=real_dtype),
            ctf_squared_full.real.astype(real_dtype),
            jnp.asarray(rotation_matrices),
            image_shape,
            volume_shape,
            max_r=_max_r,
        )  # (half_vol, n_images)

        # LHS accumulation: (half_vol, batch) @ (batch, tri_sz) → (half_vol, tri_sz).
        # The matmul result is the same size as lhs_summed.  At 256³/30 PCs
        # lhs_summed is 15.7 GB, so the unchunked matmul needs 2×15.7 = 31 GB
        # (old + new) which can OOM on 80 GB GPUs.
        #
        # Strategy: if the matmul result fits comfortably on GPU (<10 GB),
        # do the fast all-GPU path.  Otherwise, chunk and accumulate on CPU.
        _smt_real = second_moment_tri.real.astype(real_dtype)
        _matmul_bytes = half_volume_size * _smt_real.shape[1] * 4
        _GPU_MATMUL_BUDGET = 10e9  # 10 GB threshold

        if _matmul_bytes <= _GPU_MATMUL_BUDGET:
            # Fast path: full GPU matmul (small PC count)
            lhs_summed = lhs_summed + (ctf2_bp @ _smt_real)
        else:
            # Memory-safe path: chunk and accumulate on CPU
            _VCHUNK = max(1, int(2e9 / (4 * _smt_real.shape[1])))
            lhs_cpu = np.array(lhs_summed)
            for _v0 in range(0, half_volume_size, _VCHUNK):
                _v1 = min(_v0 + _VCHUNK, half_volume_size)
                lhs_cpu[_v0:_v1] += np.asarray(ctf2_bp[_v0:_v1] @ _smt_real)
            lhs_summed = lhs_cpu

        # The W-update always uses the basis adjoint P_W*, so both RHS terms
        # must backproject through the basis interpolation disc_type. For c=1
        # this collapses to the original centered residual CTF · (y - Aμ) · E[z]^T.
        rhs_residual = (
            images_half_w[..., None] * jnp.conj(mean_cz)[:, None, :]
            - projected_mean_half_w[..., None] * jnp.conj(mean_c2z)[:, None, :]
        )
        before_rhs = (CTF_half[..., None] * rhs_residual).transpose(2, 0, 1)
        bp_rhs = core.batch_adjoint_slice_volume(
            before_rhs,
            rotation_matrices,
            image_shape,
            volume_shape,
            disc_type,
            half_image=True,
            half_volume=True,
        )
        rhs_summed = rhs_summed + bp_rhs.T

    ll_per_image = jnp.zeros((0,), dtype=images_half.dtype)
    marginal_ll_sum = jnp.sum(marginal_ll_batch) if marginal_ll_batch is not None else None
    n_images_batch = images_half.shape[0]
    return (
        lhs_summed,
        rhs_summed,
        expected_zs,
        second_moment_zs,
        ll_sum,
        ll_per_image,
        mean_c,
        marginal_ll_sum,
        residual_power_half,
        n_images_batch,
    )


batch1_symmetrize_ft_volume = jax.vmap(utils.symmetrize_ft_volume, in_axes=(1, None), out_axes=1)


# ═════════════════════════════════════════════════════════════════════════
# Masked PCG hard M-step solver (K-internalised, support-restricted)
#
# Solves   min_V  (KV)^T A (KV) + V^T Λ V   subject to  V ⊂ supp(mask)
# in real-space reduced coordinates V = E Z where E gathers the mask
# support, with circulant Fourier preconditioner. K = sinc² is the
# trilinear gridding kernel; baking it into the operator means the
# returned W is already mask-zeroed AND deconvolved — no post-EM cleanup
# needed.
#
# Adapted from bench_mstep.py (the masked-mstep benchmark). See
# docs/math/masked_mstep.md for the derivation.
# ═════════════════════════════════════════════════════════════════════════

_MSTEP_PC_BATCH = 4
_MSTEP_CHUNK = 100_000


def _compute_gridding_kernel(volume_shape):
    """K(x) = sinc²(x/D), the inverse of trilinear interpolation in Fourier."""
    D = volume_shape[0]
    c = np.arange(D, dtype=np.float32) - D / 2
    n = c / D

    def sinc(a):
        s = np.where(np.abs(a) < 1e-8, 1.0, a)
        return np.where(np.abs(a) < 1e-8, 1.0, np.sin(np.pi * s) / (np.pi * s))

    g = sinc(n) ** 2
    return jnp.array((g[:, None, None] * g[None, :, None] * g[None, None, :]).astype(np.float32))


def _mstep_batched_rfft(V, vs):
    """(q, D, D, D) real → (half_vol, q) complex."""
    q = V.shape[0]
    hvs = ftu.get_real_fft_packed_shape(vs)
    hv = int(np.prod(hvs))
    parts = []
    for j0 in range(0, q, _MSTEP_PC_BATCH):
        j1 = min(j0 + _MSTEP_PC_BATCH, q)
        parts.append(ftu.get_dft3_real(V[j0:j1]).reshape(j1 - j0, hv).T)
    return jnp.concatenate(parts, axis=1)


def _mstep_batched_irfft(W_h, vs, q):
    """(half_vol, q) complex → (q, D, D, D) real."""
    hvs = ftu.get_real_fft_packed_shape(vs)
    parts = []
    for j0 in range(0, q, _MSTEP_PC_BATCH):
        j1 = min(j0 + _MSTEP_PC_BATCH, q)
        parts.append(ftu.get_idft3_real(W_h[:, j0:j1].T.reshape(j1 - j0, *hvs), vs))
    return jnp.concatenate(parts, axis=0)


def _mstep_A_mul_fourier(W_h, lhs_tri, q, unpack_fn):
    """A(ξ) · W(ξ), chunked. ``lhs_tri`` is upper-tri-packed (hv, tri_sz)."""
    hv = W_h.shape[0]
    out = jnp.zeros_like(W_h)
    for i0 in range(0, hv, _MSTEP_CHUNK):
        i1 = min(i0 + _MSTEP_CHUNK, hv)
        L = unpack_fn(lhs_tri[i0:i1], q)
        if L.ndim == 2:
            L = L[:, :, None]
        out = out.at[i0:i1].set(jnp.einsum("vij,vj->vi", L, W_h[i0:i1]))
    return out


def _mstep_AL_solve_fourier(W_h, lhs_tri, reg_diag, q, unpack_fn, lhs_scale=1.0):
    """(scale·A(ξ) + Λ(ξ))^{-1} · W(ξ), chunked — used by the preconditioner."""
    hv = W_h.shape[0]
    parts = []
    for i0 in range(0, hv, _MSTEP_CHUNK):
        i1 = min(i0 + _MSTEP_CHUNK, hv)
        L = unpack_fn(lhs_tri[i0:i1], q)
        if L.ndim == 2:
            L = L[:, :, None]
        if lhs_scale != 1.0:
            L = lhs_scale * L
        D = L.at[:, jnp.arange(q), jnp.arange(q)].add(reg_diag[i0:i1])
        parts.append(jnp.linalg.solve(D, W_h[i0:i1, :, None])[..., 0])
    return jnp.concatenate(parts, axis=0)


def _mstep_apply_fourier_op(V_real, lhs_tri, reg_diag, q, vs, unpack_fn, G):
    """Real-space matvec   K · iFFT[(A + Λ) · FFT[K · V]]."""
    KV = G[None] * V_real
    KV_h = _mstep_batched_rfft(KV, vs)
    AKV_h = _mstep_A_mul_fourier(KV_h, lhs_tri, q, unpack_fn)
    result_h = AKV_h + reg_diag * KV_h
    result = _mstep_batched_irfft(result_h, vs, q)
    return G[None] * result


def _mstep_cg_projected(matvec, b, x0, maxiter, tol, precond, project, trace=None):
    """Projected preconditioned CG for multi-mask M-step.

    Applies ``project`` after each update to enforce
    per-PC support constraints. When ``project`` is identity this reduces to
    standard PCG. ``trace``, if a list, receives ``(iteration, pAp, rz, rr)`` per iteration
    (diagnostics for a non-finite solve).
    """
    x = project(x0)
    r = project(b - matvec(x))
    z = project(precond(r)) if precond is not None else r
    p = z
    rz = float(jnp.sum(r * z))
    b2 = max(float(jnp.sum(b * b)), 1e-30)
    if trace is not None:
        trace.append((-1, float("nan"), rz, b2))
    for iteration in range(maxiter):
        Ap = project(matvec(p))
        pAp = float(jnp.sum(p * Ap))
        if pAp < 1e-30:
            break
        alpha = rz / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rr = float(jnp.sum(r * r))
        if trace is not None:
            trace.append((iteration, pAp, rz, rr))
        if jnp.sqrt(rr / b2) < tol:
            break
        z = project(precond(r)) if precond is not None else r
        rz_new = float(jnp.sum(r * z))
        p = z + (rz_new / max(abs(rz), 1e-30)) * p
        rz = rz_new
    return x


def _build_pc_mask_projection(masks, pc_mask_assignment, sup, q, vol):
    """Build a per-PC mask indicator on the union support.

    For each union-support voxel ``i`` and PC ``k``, returns True iff voxel
    ``i`` lies inside the mask assigned to PC ``k``.  Used by ``project_pc``
    in the CG loop to zero out each PC outside its assigned region, which is
    what actually enforces multi-mask localization (the union support alone
    just defines the shared index set).

    Returns
    -------
    pc_sup_mask : (n_sup, q) bool array
        True where PC k is allowed at union-support voxel i.
    """
    masks_flat = jnp.asarray(masks).reshape(len(masks), vol)
    # For each (support_voxel, pc): is that voxel in the PC's assigned mask?
    assignment = jnp.asarray(pc_mask_assignment)  # (q,)
    # masks_flat[assignment[k], sup[i]] > 0.5
    pc_sup_mask = masks_flat[assignment][:, sup].T  # (n_sup, q)
    return pc_sup_mask > 0.5


def _pcg_hard_mstep(
    lhs_tri,
    rhs_h,
    reg_diag,
    mask,
    vs,
    q,
    unpack_fn,
    W0_real=None,
    maxiter=20,
    tol=1e-4,
    masks=None,
    pc_mask_assignment=None,
    trace=None,
):
    """Masked, K-internalised PCG hard M-step.

    Solves the masked PPCA M-step in support-restricted coordinates Z, with
    the gridding kernel K = sinc² baked into the operator. The returned W
    is real-space (q, D, D, D), already mask-zeroed and K-deconvolved —
    callers feed it straight into rfft (no post-mask, no post-gridding).

    Multi-mask support
    ------------------
    When ``masks`` (M, D, D, D) and ``pc_mask_assignment`` (q,) are provided,
    the solver runs projected CG: after each iteration, each PC k is zeroed
    outside its assigned mask via a per-PC binary projection.

    The CG state lives in "support coordinates" — a compressed vector of size
    ``n_sup * q`` where ``n_sup`` is the number of voxels in the union of all
    masks.  This is inherited from the single-mask code path (which avoids
    putting signal outside the molecule support).  The union just defines the
    common index set so all PCs share one gather/scatter pair; the actual
    per-PC localization comes from ``project_pc`` which zeros each PC at
    union-support voxels that are outside that PC's assigned mask.

    Note: the matvec still touches the full N³ grid (scatter → FFT-domain op
    → gather), so the union only saves memory on the CG state vectors, not
    on the operator application.  Working in full N³ with per-PC binary masks
    would be equivalent but slightly more memory-hungry.
    """
    G = _compute_gridding_kernel(vs)
    vol = int(np.prod(vs))
    N = vol

    # Determine support: union of all masks if multi-mask, else single mask
    if masks is not None and pc_mask_assignment is not None:
        union_mask = jnp.any(jnp.asarray(masks).reshape(len(masks), vol) > 0.5, axis=0)
        sup = jnp.where(union_mask)[0]
    else:
        sup = jnp.where(jnp.asarray(mask).ravel() > 0.5)[0]

    n_sup = sup.shape[0]
    k_eff_sq = float(jnp.sum(G**2)) / N

    # Per-PC projection mask (None = no per-PC restriction)
    pc_proj = None
    if masks is not None and pc_mask_assignment is not None:
        pc_proj = _build_pc_mask_projection(masks, pc_mask_assignment, sup, q, vol)

    def project_pc(Z_flat):
        """Zero out PCs at voxels outside their assigned mask."""
        if pc_proj is None:
            return Z_flat
        Z = Z_flat.reshape(n_sup, q)
        return (Z * pc_proj).ravel()

    def scatter(Z_flat):
        Z = Z_flat.reshape(n_sup, q)
        f = jnp.zeros((q, vol), dtype=jnp.float32)
        return f.at[:, sup].set(Z.T).reshape(q, *vs)

    def gather(V):
        return V.reshape(q, vol)[:, sup].T.ravel()

    def matvec(Z_flat):
        V = scatter(Z_flat)
        return gather(_mstep_apply_fourier_op(V, lhs_tri, reg_diag, q, vs, unpack_fn, G))

    # RHS = E^T K iFFT[d]
    d_real = _mstep_batched_irfft(rhs_h, vs, q)
    rhs_flat = gather(G[None] * d_real).astype(jnp.float32)
    rhs_flat = project_pc(rhs_flat)

    # Circulant preconditioner: E^T iFFT[(k_eff² A + Λ)^{-1} FFT[E Z]]
    prec_reg = k_eff_sq * reg_diag

    def precond(Z_flat):
        V = scatter(Z_flat)
        V_h = _mstep_batched_rfft(V, vs)
        S_h = _mstep_AL_solve_fourier(V_h, lhs_tri, prec_reg, q, unpack_fn, lhs_scale=k_eff_sq)
        return project_pc(gather(_mstep_batched_irfft(S_h, vs, q)))

    # Initial guess: warmstart from previous iter (in support coords) or
    # per-voxel Wiener (with K^{-1}) gathered to the support.
    if W0_real is not None:
        x0 = gather(jnp.asarray(W0_real, dtype=jnp.float32).reshape(q, *vs))
    else:
        W0_h = _mstep_AL_solve_fourier(rhs_h, lhs_tri, reg_diag, q, unpack_fn)
        W0_r = _mstep_batched_irfft(W0_h, vs, q) / jnp.maximum(G[None], 0.01)
        x0 = gather(W0_r).astype(jnp.float32)
    x0 = project_pc(x0)

    Z_flat = _mstep_cg_projected(matvec, rhs_flat, x0, maxiter, tol, precond, project_pc, trace=trace)
    return scatter(Z_flat).astype(jnp.float32)


def _support_fraction_per_component(mask, masks, pc_mask_assignment, basis_size):
    """Fraction of the box inside the support of each component (its own mask under multi-mask)."""
    if masks is not None and pc_mask_assignment is not None:
        inside = np.asarray(masks).reshape(len(masks), -1) > 0.5
        return np.asarray([inside[int(a)].mean() for a in np.asarray(pc_mask_assignment)], dtype=np.float64)
    return np.full(basis_size, float((np.asarray(mask).reshape(-1) > 0.5).mean()))


def _n_loading_covariance_shells(image_shape):
    """Number of integer Fourier radii an image pixel can have (image corners included)."""
    return int(np.ceil(np.sqrt(2.0) * max(image_shape) / 2)) + 2


def _shell_averaged_loading_covariance(
    lhs_tri, reg_diag, volume_shape, image_shape, basis_size, support_fraction, return_prior_fraction=False
):
    """Shell average of the posterior covariance of the loadings given the latent moments.

    Given the latent moments, the M-step objective is quadratic in W with precision
    ``A(xi) + Lambda(xi)`` per Fourier voxel (``A = sum_i CTF_i^2 / sigma^2 E[c^2 z z^T]``,
    ``Lambda = 1 / prior variance``), so ``Cov(W(xi)) = (A + Lambda)^-1`` for an unconstrained W.
    A component restricted to a support that fills a fraction f of the box keeps a fraction f of
    that variance in each Fourier voxel. See docs/math/ppca_loading_uncertainty.md.

    Returns ``(n_shells, q, q)``; shell index = rounded Fourier radius in voxels. With
    ``return_prior_fraction`` also ``(n_shells, q)``: the shell mean of each component's posterior
    variance over its prior variance, ``Cov(W(xi))_kk Lambda_k(xi)`` (1 where the data say nothing,
    0 where they fix the loading; the support fraction cancels), for the update of
    :func:`_per_component_shell_prior`.
    """
    n_shells = _n_loading_covariance_shells(image_shape)
    radius = ftu.full_volume_to_half_volume(
        ftu.get_grid_of_radial_distances(volume_shape).astype(jnp.float32).reshape(1, -1), volume_shape
    ).reshape(-1)
    radius = jnp.clip(jnp.round(radius.real).astype(jnp.int32), 0, n_shells - 1)
    total = jnp.zeros((n_shells, basis_size, basis_size), dtype=jnp.float32)
    prior_fraction = jnp.zeros((n_shells, basis_size), dtype=jnp.float32)
    count = jnp.zeros((n_shells,), dtype=jnp.float32)
    diagonal = jnp.arange(basis_size)
    for i0 in range(0, lhs_tri.shape[0], _MSTEP_CHUNK):
        i1 = min(i0 + _MSTEP_CHUNK, lhs_tri.shape[0])
        precision = unpack_tri_to_full(jnp.asarray(lhs_tri[i0:i1]), basis_size)
        if precision.ndim == 2:
            precision = precision[:, :, None]
        precision = precision.at[:, diagonal, diagonal].add(reg_diag[i0:i1])
        inverse = jnp.linalg.inv(precision)
        total = total.at[radius[i0:i1]].add(inverse)
        if return_prior_fraction:
            ratio = jnp.real(jnp.diagonal(inverse, axis1=1, axis2=2)) * jnp.real(reg_diag[i0:i1])
            prior_fraction = prior_fraction.at[radius[i0:i1]].add(ratio.astype(jnp.float32))
        count = count.at[radius[i0:i1]].add(1.0)
    fraction = np.asarray(support_fraction, dtype=np.float64)
    scale = jnp.asarray(np.sqrt(fraction[:, None] * fraction[None, :]), dtype=jnp.float32)
    covariance = scale[None] * total / jnp.maximum(count, 1.0)[:, None, None]
    if return_prior_fraction:
        return covariance, prior_fraction / jnp.maximum(count, 1.0)[:, None]
    return covariance


def _shell_index_half(volume_shape, n_shells):
    """Rounded Fourier radius of every half-volume voxel, clipped to ``n_shells - 1``."""
    radius = ftu.full_volume_to_half_volume(
        ftu.get_grid_of_radial_distances(volume_shape).astype(jnp.float32).reshape(1, -1), volume_shape
    ).reshape(-1)
    return jnp.clip(jnp.round(radius.real).astype(jnp.int32), 0, n_shells - 1)


def _shell_values_to_volume(values, volume_shape):
    """(q, n_shells) per-shell values -> (volume, q) full-volume array (rounded radius, clipped)."""
    values = np.asarray(values)
    radius = np.asarray(ftu.get_grid_of_radial_distances(volume_shape)).reshape(-1)
    shell = np.clip(np.round(radius).astype(np.int64), 0, values.shape[1] - 1)
    return values[:, shell].T


def _prior_shell_floor(W_prior, volume_shape, n_shells, fraction):
    """``fraction`` times the shell mean of the first column of a prior (one value per shell)."""
    radius = np.asarray(ftu.get_grid_of_radial_distances(volume_shape)).reshape(-1)
    shell = np.clip(np.round(radius).astype(np.int64), 0, n_shells - 1)
    column = np.asarray(W_prior)[:, 0].astype(np.float64)
    total = np.bincount(shell, weights=column, minlength=n_shells)
    count = np.bincount(shell, minlength=n_shells)
    return fraction * total / np.maximum(count, 1)


def _per_component_shell_prior(W, loading_cov_shell, volume_shape, floor, support_fraction, prior_fraction=None):
    """Per-component shell prior variances of the loadings by type-II maximum likelihood.

    The prior ``W_k(xi) ~ N(0, tau2_k(|xi|))`` gets one variance per component and Fourier shell in
    place of one per shell shared by all components. Its EM update under the factorised posterior
    ``q(W)`` (``loading_uncertainty``) is the posterior second moment of the component averaged over
    the shell, ``tau2_k(s) = mean_{|xi| = s} |E W_k(xi)|^2 + Cov(W(xi))_kk``: variational Bayesian PCA
    with automatic relevance determination (Bishop 1999), here per shell. A component with no signal
    in a shell has its variance driven towards zero there, so its noise is shrunk away; a shared prior
    is the total shell variance divided by the number of components and is far too wide for a weak
    component. See docs/math/ppca_loading_uncertainty.md.

    A component restricted to a real-space support filling a fraction ``f`` of the box has about
    ``f`` times as many free Fourier coefficients per shell, and a draw from its prior has
    ``E|W(xi)|^2 = f tau2``; the update is the shell second moment divided by ``f`` (without it a
    shell with no data would lose a factor ``f`` per iteration).

    With ``prior_fraction`` ((n_shells, q), the shell mean of ``Cov(W(xi))_kk / tau2_k`` under the
    prior the M-step used) the update is MacKay's (1992) in place of EM's,
    ``tau2_k(s) = mean |E W_k|^2 / (f gamma)`` with ``gamma = 1 - prior_fraction`` the fraction of
    the shell's coefficients the data determine. Both have the same fixed points (where the shell
    marginal likelihood is stationary), but where a voxel's signal-to-noise ratio ``x`` (data
    precision times prior variance) is small, each iteration shrinks the distance to the fixed
    point by a factor ``1 - O(x^2)`` with EM and ``1 - O(x)`` with MacKay's update, so EM leaves the
    high shells and weak components near their starting variance for hundreds of iterations
    (docs/math/ppca_loading_uncertainty.md). A shell where the data determine less than one of the component's coefficients
    (``f |S_s| gamma < 1``, e.g. beyond the images' Nyquist) keeps the EM update there, which
    leaves its variance unchanged.

    ``W``: (half_vol, q) half-Fourier loadings. ``loading_cov_shell``: (n_shells, q, q), from the
    same M-step. ``floor``: (n_shells,) lower bound of every variance (keeps the M-step solve
    well conditioned). ``support_fraction``: (q,) ``f`` of each component, as given to
    :func:`_shell_averaged_loading_covariance`. Returns the full-volume prior (volume, q) and
    ``tau2`` (q, n_shells).
    """
    n_shells = loading_cov_shell.shape[0]
    shell = _shell_index_half(volume_shape, n_shells)
    count = jax.ops.segment_sum(jnp.ones(shell.shape, jnp.float32), shell, num_segments=n_shells)
    power = jax.ops.segment_sum(jnp.abs(jnp.asarray(W)) ** 2, shell, num_segments=n_shells)
    mean_power = power / jnp.maximum(count, 1.0)[:, None]
    second = mean_power + jnp.diagonal(jnp.asarray(loading_cov_shell), axis1=1, axis2=2)
    fraction = np.asarray(support_fraction, dtype=np.float64)[:, None]
    second = np.asarray(second, dtype=np.float64).T / fraction
    if prior_fraction is not None:
        determined = 1.0 - np.asarray(prior_fraction, dtype=np.float64).T
        n_determined = fraction * np.asarray(count, dtype=np.float64)[None, :] * determined
        mackay = (np.asarray(mean_power, dtype=np.float64).T / fraction) / np.maximum(determined, 1e-30)
        second = np.where(n_determined >= 1.0, mackay, second)
    tau2 = np.maximum(second, np.asarray(floor, dtype=np.float64)[None, :])
    return _shell_values_to_volume(tau2, volume_shape).astype(np.float32), tau2


def _component_shell_statistics(loadings, volume_shape, n_shells):
    """Per-component shell power of loadings and, for two sets in the same coordinates, their FSC.

    ``loadings``: list of (half_vol, q) half-Fourier loadings. Returns ``power`` (set, q, n_shells)
    and, with two sets, ``fsc`` (q, n_shells): the Fourier shell correlation of each component
    between the two sets (independent half-set fits in the cross-fit), a direct measure of the
    resolution up to which a component is signal rather than noise.
    """
    shell = _shell_index_half(volume_shape, n_shells)
    sets = [jnp.asarray(x) for x in loadings]
    power = [jax.ops.segment_sum(jnp.abs(x) ** 2, shell, num_segments=n_shells).T for x in sets]
    out = {"power": np.stack([np.asarray(p, dtype=np.float64) for p in power])}
    if len(sets) == 2:
        cross = jax.ops.segment_sum((sets[0] * jnp.conj(sets[1])).real, shell, num_segments=n_shells).T
        denom = jnp.sqrt(power[0] * power[1])
        out["fsc"] = np.asarray(jnp.where(denom > 0, cross / jnp.where(denom > 0, denom, 1.0), 0.0), dtype=np.float64)
    return out


def _loading_covariance_latent_precision(ctf_squared_half, loading_cov_shell, image_shape):
    """Latent precision contributed by the uncertainty of the loadings.

    ``E_q(W)[W^T P_i^T C_i^2 P_i W] / sigma^2 = H_i(E[W]) + sum_p C_i(p)^2 / sigma^2(p) Cov(W)(R_i p)``.
    With a shell-averaged ``Cov(W)`` the second term does not depend on the pose.

    ``ctf_squared_half`` is ``(B, n_half_pixels)``, already divided by the noise variance.
    Returns ``(B, q, q)``.
    """
    n_shells = loading_cov_shell.shape[0]
    basis_size = loading_cov_shell.shape[-1]
    w_1d = linalg.half_spectrum_last_axis_weights(image_shape[1])
    rfft_w = jnp.tile(w_1d, (image_shape[0], 1)).reshape(-1)
    radius = ftu.full_image_to_half_image(
        ftu.get_grid_of_radial_distances(image_shape).astype(jnp.float32).reshape(1, -1), image_shape
    ).reshape(-1)
    radius = jnp.clip(jnp.round(radius.real).astype(jnp.int32), 0, n_shells - 1)
    dtype = loading_cov_shell.dtype
    one_hot = jax.nn.one_hot(radius, n_shells, dtype=dtype)
    radial_weight = (ctf_squared_half.real.astype(dtype) * rfft_w[None, :].astype(dtype)) @ one_hot
    return (radial_weight @ loading_cov_shell.reshape(n_shells, -1)).reshape(-1, basis_size, basis_size)


# Premultiplied images: variance of the noise that the CTF did not multiply, as a fraction of the
# noise variance (docs/math/ppca_loading_uncertainty.md, "Premultiplied CTFs"). It keeps the
# whitening defined at the zeros of the CTF, where a pixel then carries no weight.
PREMULTIPLIED_NOISE_FLOOR = 1e-4


class _SquaredCTF(eqx.Module):
    """CTF of the model image in a premultiplied image: the square of the dataset's CTF."""

    ctf: eqx.Module

    def __call__(self, ctf_params, image_shape, voxel_size, *, half_image=False):
        return self.ctf(ctf_params, image_shape, voxel_size, half_image=half_image) ** 2


def _image_ctf_evaluator(dataset):
    """The CTF that multiplies the model image in the stored images of ``dataset``.

    An image stored after multiplication by its CTF ``C`` (``dataset.premultiplied_ctf``) is
    ``C^2 P (mu + W z)`` plus noise of variance ``C^2 sigma^2``: the E- and M-steps then run
    unchanged with the CTF ``C^2`` and the noise of :func:`_image_noise_variance`.
    """
    if getattr(dataset, "premultiplied_ctf", False):
        return _SquaredCTF(dataset.ctf_evaluator)
    return dataset.ctf_evaluator


def _image_noise_variance(dataset, image_indices, ctf_params, *, half_image=True):
    """Noise variance of the stored images, per pixel (half spectrum unless ``half_image=False``).

    The noise model of the dataset, times ``C^2 + PREMULTIPLIED_NOISE_FLOOR`` for premultiplied
    images (see :func:`_image_ctf_evaluator`).
    """
    noise_variance = dataset.noise.get_half(image_indices) if half_image else dataset.noise.get(image_indices)
    if not getattr(dataset, "premultiplied_ctf", False):
        return noise_variance
    ctf = dataset.ctf_evaluator(ctf_params, dataset.image_shape, dataset.voxel_size, half_image=half_image)
    return noise_variance * (ctf**2 + PREMULTIPLIED_NOISE_FLOOR)


def _iter_processed_batches_half(experiment_dataset, batch_size):
    """Yield processed half-spectrum images, CTF parameters, poses and image indices.

    Tilt series are read in batches that pack whole particles up to ``batch_size`` images (the
    default tilt-series iteration yields one particle per batch, which is many small GPU calls).
    Whole particles per batch are what lets the E-step give the tilt images of a particle one
    latent and one contrast (``tilt_latent="particle"`` of :func:`EM_step_half`); with
    ``tilt_latent="image"`` every tilt image is an independent sample
    (docs/math/contrast_in_ppca_em.md, "Tilt series").
    """
    tilt_series = bool(getattr(experiment_dataset, "tilt_series_flag", False))
    for (
        batch,
        rotation_matrices,
        translations,
        ctf_params,
        _noise_variance,
        _particle_indices,
        image_indices,
    ) in experiment_dataset.iter_batches(batch_size, by_image=not tilt_series, pack_groups=tilt_series):
        yield (
            experiment_dataset.process_images_half(batch, apply_image_mask=False),
            ctf_params,
            rotation_matrices,
            translations,
            image_indices,
        )


@jax.jit
def _mean_contrast_posterior(H, g, h, t, nu, contrast_mean, contrast_variance):
    """Posterior moments of ``(c, z)`` for ``y = c m + B z + noise``, ``z ~ N(0, I)``, ``c ~ N(c0, s2)``.

    Whitened statistics, one row per image (or group): ``H = B^H B`` (plus the loading-covariance
    precision), ``g = B^H y``, ``h = B^H m``, ``t = y^H m``, ``nu = m^H m``. ``(c, z)`` is jointly
    Gaussian with precision ``[[nu + 1/s2, h^T], [h, I + H]]`` and linear term ``[t + c0/s2, g]``.
    Unlike ``y = c (m + B z)`` the evidence of the latent does not depend on ``c``, so components
    whose loadings are still undetermined do not pull the contrast down.

    Returns ``E[c]``, ``E[c^2]``, ``E[z]``, ``E[c z]``, ``E[z z^T]``.
    """
    q = H.shape[-1]
    prior_precision = jnp.where(jnp.isfinite(contrast_variance), 1.0 / contrast_variance, 0.0)
    A = jnp.linalg.inv(H + jnp.eye(q, dtype=H.dtype)[None])
    Ah = jnp.einsum("bkl,bl->bk", A, h)
    Ag = jnp.einsum("bkl,bl->bk", A, g)
    # Rows without data (unused group slots) and no contrast prior have zero precision.
    precision_c = jnp.maximum(nu + prior_precision - jnp.einsum("bk,bk->b", h, Ah), 1e-30)
    variance_c = 1.0 / precision_c
    mean_c = variance_c * (t + contrast_mean * prior_precision - jnp.einsum("bk,bk->b", h, Ag))
    mean_z = Ag - mean_c[:, None] * Ah
    covariance_cz = -variance_c[:, None] * Ah
    covariance_z = A + variance_c[:, None, None] * Ah[:, :, None] * Ah[:, None, :]
    return (
        mean_c,
        variance_c + mean_c**2,
        mean_z,
        covariance_cz + mean_c[:, None] * mean_z,
        covariance_z + mean_z[:, :, None] * mean_z[:, None, :],
    )


def _particle_of_each_image(dataset):
    """Particle of every image of a tilt-series dataset (indices local to ``dataset``)."""
    particle_of_image = np.full(dataset.n_images, -1, dtype=np.int64)
    for particle, images in enumerate(dataset.tilt_particles):
        particle_of_image[np.asarray(images, dtype=np.int64)] = particle
    if np.any(particle_of_image < 0):
        raise ValueError("some tilt images belong to no particle")
    return particle_of_image


def EM_step_half(
    halfset_datasets,
    mean_estimate,
    W_estimate,
    batch_size,
    W_prior,
    disc_type_mean="cubic",
    disc_type="linear_interp",
    recompute_ll=False,
    mean_estimate_raw=None,
    volume_mask=None,
    pcg_maxiter=20,
    W_prev_real=None,
    contrast_mode="none",
    contrast_grid=None,
    contrast_weights=None,
    eigenvalues=None,
    contrast_mean=1.0,
    contrast_variance=np.inf,
    return_mean_c=False,
    masks=None,
    pc_mask_assignment=None,
    loading_cov_shell=None,
    extras_out=None,
    tilt_latent="image",
    contrast_scales="particle",
    statistics_means=None,
):
    """Half-spectrum EM step for L2-regularized PPCA.

    ``statistics_means``: one mean (full Fourier volume) per dataset of ``halfset_datasets``, the
    mean its images are compared with in the E-step (``statistics_means`` of :func:`EM`). None:
    ``mean_estimate``.

    ``tilt_latent``: ``"particle"`` gives the tilt images of a cryo-ET particle one latent
    variable and one contrast in the E-step (``group_ids`` of :func:`E_M_step_batch_half`);
    ``"image"`` treats every tilt image as an independent sample. No effect on single particles.

    ``loading_cov_shell``: shell-averaged posterior covariance of the loadings from the previous
    M-step; makes the E-step variational (see :func:`E_M_step_batch_half`).
    ``extras_out``: optional dict; receives ``second_moment_c`` (``E[c^2 | y]`` per image, in the
    order of the returned posteriors) and ``loading_cov_shell`` (the covariance implied by this
    step's latent moments, for the next E-step).

    Parameters
    ----------
    halfset_datasets : list[CryoEMDataset]
        Pre-materialized halfset datasets (typically two).  Created once
        by :func:`EM` and reused across iterations.

    Accumulates ``lhs`` (half_vol, tri_sz) and ``rhs`` (half_vol, q) in
    half-volume / upper-triangular format, then runs the K-internalised
    masked PCG hard solver to produce the new W. The returned W is in
    half-Fourier shape, already mask-zeroed and gridding-corrected — the
    outer EM loop does not need any post-step cleanup.
    """
    ref = halfset_datasets[0]
    basis_size = W_estimate.shape[-1]
    volume_shape = ref.volume_shape
    half_volume_shape = ftu.volume_shape_to_half_volume_shape(volume_shape)
    half_volume_size = int(np.prod(half_volume_shape))
    tri_sz = _tri_size(basis_size)

    # W_estimate can be either (volume_size, q) full Fourier or (half_vol, q) half-volume.
    # Detect and convert if needed.
    if W_estimate.shape[0] == half_volume_size:
        W_half = W_estimate  # already half-volume
    else:
        W_half = ftu.full_volume_to_half_volume(W_estimate.T, volume_shape).T

    mean_for_slicing = _prepare_mean_estimate_for_slicing(
        mean_estimate,
        mean_estimate_raw,
        volume_shape,
        disc_type_mean,
    )
    if statistics_means is None:
        statistics_means_for_slicing = [None] * len(halfset_datasets)
    else:
        if len(statistics_means) != len(halfset_datasets):
            raise ValueError(f"{len(statistics_means)} statistics means for {len(halfset_datasets)} datasets")
        statistics_means_for_slicing = [
            _prepare_mean_estimate_for_slicing(mean, mean, volume_shape, disc_type_mean) for mean in statistics_means
        ]

    # Half-volume accumulators.  lhs scales as O(half_vol × q²) — at 256³ it
    # is 7.1 GB for 20 PCs but 15.7 GB for 30 PCs.  For small lhs we keep
    # it on GPU for speed; for large lhs we start on CPU and transfer to
    # GPU only at the M-step.  The threshold matches E_M_step_batch_half.
    _lhs_bytes = half_volume_size * tri_sz * 4
    if _lhs_bytes <= 10e9:
        lhs_summed = jnp.zeros((half_volume_size, tri_sz), dtype=ref.dtype_real)
    else:
        lhs_summed = np.zeros((half_volume_size, tri_sz), dtype=np.float32)
    rhs_summed = jnp.zeros((half_volume_size, basis_size), dtype=ref.dtype)

    ll_sum = jnp.array(0.0, dtype=ref.dtype)
    marginal_ll_sum = 0.0
    expected_zs = []
    second_moment_zs = []
    mean_cs = []
    second_moment_cs = []
    residual_power_sum = None
    n_images_total = 0

    for ds, mean_for_statistics in zip(halfset_datasets, statistics_means_for_slicing):
        particle_of_image = None
        if tilt_latent == "particle" and getattr(ds, "tilt_series_flag", False):
            particle_of_image = _particle_of_each_image(ds)
        for batch_half, ctf_params, rotation_matrices, translations, batch_image_ind in _iter_processed_batches_half(
            ds, batch_size
        ):
            noise_variance_half = _image_noise_variance(ds, batch_image_ind, ctf_params)
            _moments = {}
            group_ids = None
            if particle_of_image is not None:
                # Batches pack whole particles: number the particles of this batch from 0.
                group_ids = np.unique(particle_of_image[np.asarray(batch_image_ind)], return_inverse=True)[1]
            (
                lhs_summed,
                rhs_summed,
                ez_batch,
                smz_batch,
                ll_batch,
                _,
                _mc,
                _mll_batch,
                _res_pow,
                _n_batch,
            ) = E_M_step_batch_half(
                batch_half,
                lhs_summed,
                rhs_summed,
                mean_for_slicing,
                W_half,
                ctf_params,
                rotation_matrices,
                translations,
                ds.image_shape,
                ds.volume_shape,
                ds.grid_size,
                ds.voxel_size,
                noise_variance_half,
                _image_ctf_evaluator(ds),
                compute_ll=True,
                disc_type_mean=disc_type_mean,
                disc_type=disc_type,
                compute_stats=True,
                contrast_mode=contrast_mode,
                contrast_grid=contrast_grid,
                contrast_weights=contrast_weights,
                eigenvalues=eigenvalues,
                contrast_mean=contrast_mean,
                contrast_variance=contrast_variance,
                loading_cov_shell=loading_cov_shell,
                moments_out=_moments,
                group_ids=group_ids,
                contrast_scales=contrast_scales,
                mean_for_statistics=mean_for_statistics,
            )
            second_moment_cs.append(np.array(_moments["second_moment_c"]))
            expected_zs.append(np.array(ez_batch))
            second_moment_zs.append(np.array(smz_batch))
            if residual_power_sum is None:
                residual_power_sum = jnp.zeros_like(_res_pow)
            residual_power_sum = residual_power_sum + _res_pow
            n_images_total += int(_n_batch)
            mean_cs.append(np.array(_mc))
            ll_sum += ll_batch
            if _mll_batch is not None:
                marginal_ll_sum += float(_mll_batch)

    expected_zs = np.concatenate(expected_zs, axis=0)
    second_moment_zs = np.concatenate(second_moment_zs, axis=0)
    mean_cs = np.concatenate(mean_cs, axis=0)
    expected_zs_mean = np.mean(expected_zs, axis=0)
    expected_zs_var = np.var(expected_zs, axis=0)

    # ------------------------------------------------------------------
    # M-step solve: K-internalised PCG hard solver in support-restricted
    # real-space coordinates. The output W_real is already mask-zeroed and
    # K-deconvolved — callers feed it straight into rfft. No post-EM
    # mask projection or gridding correction is needed.
    # ------------------------------------------------------------------
    W_prior_half = ftu.full_volume_to_half_volume(W_prior.T, volume_shape).T
    reg_half = 1 / (W_prior_half + 1e-16)
    mask = (
        jnp.array(volume_mask).reshape(volume_shape)
        if volume_mask is not None
        else jnp.ones(volume_shape, dtype=jnp.float32)
    )

    W0 = None
    if W_prev_real is not None:
        W0 = jnp.array(W_prev_real.T.reshape(basis_size, *volume_shape))

    # Ensure lhs is on GPU for the M-step solve (no-op if already there).
    if not isinstance(lhs_summed, jnp.ndarray):
        lhs_summed = jnp.asarray(lhs_summed)
    cg_trace = []
    W_real = _pcg_hard_mstep(
        lhs_summed,
        rhs_summed,
        reg_half,
        mask,
        volume_shape,
        basis_size,
        unpack_tri_to_full,
        W0_real=W0,
        maxiter=pcg_maxiter,
        tol=1e-4,
        masks=masks,
        pc_mask_assignment=pc_mask_assignment,
        trace=cg_trace,
    )
    # (q, D, D, D) real → (half_vol, q) half-Fourier
    W = ftu.get_dft3_real(W_real).reshape(basis_size, -1).T

    if extras_out is not None:
        extras_out["second_moment_c"] = np.concatenate(second_moment_cs, axis=0)
        extras_out["loading_cov_shell"], extras_out["loading_prior_fraction"] = _shell_averaged_loading_covariance(
            lhs_summed,
            reg_half,
            volume_shape,
            ref.image_shape,
            basis_size,
            _support_fraction_per_component(mask, masks, pc_mask_assignment, basis_size),
            return_prior_fraction=True,
        )

    if jnp.any(jnp.isnan(W)):
        # Say where the non-finite values first appear: the accumulated statistics, the
        # regulariser, the warm start, or the conjugate-gradient iterations themselves.
        def _describe(name, array):
            array = np.asarray(array)
            finite = np.isfinite(array)
            largest = float(np.max(np.abs(array[finite]))) if finite.any() else float("nan")
            return f"{name}: finite={bool(finite.all())} max_abs={largest:.3e}"

        details = "; ".join(
            [
                _describe("lhs", lhs_summed),
                _describe("rhs", rhs_summed),
                _describe("regulariser", reg_half),
                _describe("posterior_mean", expected_zs),
                "warm_start: none" if W0 is None else _describe("warm_start", W0),
                "cg (iteration, pAp, rz, rr) first/last: " + repr(cg_trace[:3] + cg_trace[-3:]),
            ]
        )
        logger.error("EM_step_half: NaN in W after M-step. %s", details)
        raise ValueError(f"NaN in W after M-step ({details})")

    # ------------------------------------------------------------------
    # Log-likelihood (uses E-step LL with OLD W; recompute_ll is handled in EM loop)
    # ------------------------------------------------------------------
    W_prior_half = (
        ftu.full_volume_to_half_volume(W_prior.T, volume_shape).T if W_prior.shape[0] != W.shape[0] else W_prior
    )
    ll_prior = jnp.linalg.norm(W / jnp.sqrt(W_prior_half + 1e-16)) ** 2
    neg_ll_total = float(-ll_sum.real + ll_prior.real)
    neg_ll_data = float(-ll_sum.real)
    neg_ll_prior = float(ll_prior.real)
    # Marginalized LL (only meaningful when contrast_mode != "none")
    neg_marginal_ll = float(-marginal_ll_sum) if marginal_ll_sum != 0.0 else None

    if jnp.isnan(W).any():
        logger.error("EM_step_half produced NaN in W")
        raise ValueError("EM_step_half produced NaN in W")

    if return_mean_c:
        return (
            W,
            expected_zs,
            second_moment_zs,
            expected_zs_mean,
            expected_zs_var,
            neg_ll_total,
            neg_ll_data,
            neg_ll_prior,
            mean_cs,
            neg_marginal_ll,
            residual_power_sum,
            n_images_total,
        )
    return (
        W,
        expected_zs,
        second_moment_zs,
        expected_zs_mean,
        expected_zs_var,
        neg_ll_total,
        neg_ll_data,
        neg_ll_prior,
        neg_marginal_ll,
        residual_power_sum,
        n_images_total,
    )


# @functools.partial(jax.jit, static_argnums = [5])


def batch_vec(x):
    return x.swapaxes(-1, -2).reshape(-1, x.shape[-1] ** 2)


def batch_unvec(x):
    n = np.sqrt(x.shape[-1]).astype(int)
    return x.reshape(-1, n, n).swapaxes(-1, -2)


# Device memory of one EM step, in bytes per half-volume voxel (measured 2026-12-16 on an A100 at fitting box 192 with
# 10 components: peak live memory 7.1-8.4 GiB with 200 images per batch, 5.3-6.5 GiB with 100 and 5.1-6.5 GiB with 50,
# where terms that do not depend on the batch set the peak). The accumulators and loadings take about three copies of
# the float32 upper-triangle LHS (T = q(q+1)/2 entries) and eight complex64 q-columns; each image of a batch takes its
# float32 backprojected CTF² column plus image-sized arrays. The model under-predicts small batches by about 1 GiB at
# this box, which the budget fraction below covers.
_EM_BYTES_PER_VOXEL_PER_TRI_ENTRY = 3 * 4
_EM_BYTES_PER_VOXEL_PER_COMPONENT = 8 * 8
_EM_BYTES_PER_VOXEL_PER_IMAGE = 6
# Fraction of the GPU budget one EM step may plan for. The fold fits of the cross-fit run while the joint fit's state
# is resident, and the per-image backprojection needs one contiguous buffer: with 200 images at box 192 (a 2.7 GiB
# buffer) the fold fit failed in a preallocated 13.9 GB pool whose peak live memory was 8.4 GiB.
_EM_BUDGET_FRACTION = 0.5
_EM_MIN_BATCH = 16


def _em_step_memory_bytes(half_volume_size, n_components, batch_size):
    """Predicted peak device memory of one EM step (see the constants above)."""
    tri = n_components * (n_components + 1) // 2
    fixed = half_volume_size * (
        tri * _EM_BYTES_PER_VOXEL_PER_TRI_ENTRY + n_components * _EM_BYTES_PER_VOXEL_PER_COMPONENT
    )
    return fixed + batch_size * half_volume_size * _EM_BYTES_PER_VOXEL_PER_IMAGE


def _em_batch_size(volume_shape, n_components=None, gpu_memory_gb=None, requested=200):
    """Images per EM batch: ``requested``, lowered where the per-image backprojection would overflow
    or where one EM step would not fit in half of the GPU memory budget.

    The LHS accumulation backprojects every image of a batch into its own half-volume column
    (:func:`recovar.cuda_backproject.per_image_backproject`), whose kernel index is 32-bit. With 200
    images that overflows from a fitting box of about 278 upwards (seen as CUDA_ERROR_ILLEGAL_ADDRESS
    at box 318).

    With ``n_components`` and ``gpu_memory_gb`` (the pipeline's effective budget), the batch is the
    largest whose predicted step memory (:func:`_em_step_memory_bytes`) is at most
    ``_EM_BUDGET_FRACTION`` of the budget, and at least ``_EM_MIN_BATCH`` images. The batch size only
    changes the order of the float32 sums over images.
    """
    from recovar.cuda_backproject import max_images_per_image_backproject

    half_volume_size = int(np.prod(ftu.volume_shape_to_half_volume_shape(tuple(volume_shape))))
    batch = int(min(requested, max_images_per_image_backproject(half_volume_size)))
    if n_components is None or gpu_memory_gb is None:
        return batch
    allowed = _EM_BUDGET_FRACTION * float(gpu_memory_gb) * 1e9
    fixed = _em_step_memory_bytes(half_volume_size, n_components, 0)
    fitting = int((allowed - fixed) // (half_volume_size * _EM_BYTES_PER_VOXEL_PER_IMAGE))
    if fitting < batch:
        batch = max(_EM_MIN_BATCH, fitting)
        logger.info(
            "PPCA: %d images per EM batch for a %.1f GB GPU budget (predicted step memory %.1f GB, box %s, %d components)",
            batch,
            float(gpu_memory_gb),
            _em_step_memory_bytes(half_volume_size, n_components, batch) / 1e9,
            "x".join(str(int(n)) for n in volume_shape),
            n_components,
        )
        if fitting < _EM_MIN_BATCH:
            logger.warning(
                "PPCA: one EM step is predicted to need %.1f GB, more than half of the %.1f GB GPU budget; "
                "it may run out of memory. A smaller --ppca-zdim or a coarser fitting resolution "
                "(--ppca-downsample-resolution) lowers it.",
                _em_step_memory_bytes(half_volume_size, n_components, batch) / 1e9,
                float(gpu_memory_gb),
            )
    return batch


def _rotate_posteriors_to_basis(expected_zs, second_moment_zs, Vt):
    """Express latent posteriors of ``W`` in the coordinates of its orthonormalised basis.

    ``W = U diag(sqrt(s)) Vt``, so ``W z = U diag(sqrt(s)) (Vt z)``: the coordinates that go with the
    returned ``(U, s)`` are ``Vt z``, with second moment ``Vt E[z z^T] Vt^T``.
    """
    Vt = np.asarray(Vt, dtype=np.float64)
    mean = np.asarray(expected_zs).real @ Vt.T
    second = np.einsum("ab,nbc,dc->nad", Vt, np.asarray(second_moment_zs).real, Vt)
    return mean.astype(np.float32), second.astype(np.float32)


def _orthonormalize_W_to_basis(W_half, volume_shape):
    """Orthonormalise a half-Fourier loading matrix in real space.

    Returns ``(U_real, s, Vt)`` where ``U_real`` has shape
    ``(q, *volume_shape)`` and is orthonormal in the PPCA Fourier convention
    (i.e. real-space norm = 1/√vol_size, Fourier-space norm = 1), and
    ``s`` are the corresponding eigenvalues (squared singular values in
    the Fourier convention). Used by :func:`EM` to take a clean basis
    snapshot for projected-covariance refinement.
    """
    vs = volume_shape
    half_vs = ftu.volume_shape_to_half_volume_shape(vs)
    q = W_half.shape[1]
    vol_size = int(np.prod(vs))

    # half-Fourier rfft → real space, all q columns at once
    W_half_arr = np.asarray(W_half).T.reshape(q, *half_vs)
    W_real_vol = np.asarray(ftu.get_idft3_real(W_half_arr, vs))
    W_real = W_real_vol.reshape(q, vol_size).T.astype(np.float32)

    U_flat, S_real, Vt = np.linalg.svd(W_real, full_matrices=False)
    s = (S_real**2 * vol_size).astype(np.float32)
    U_flat = U_flat / np.sqrt(vol_size)
    U_real = U_flat.T.reshape(q, *vs).astype(np.float32)
    return U_real, s, Vt


def _orthonormalize_W_to_basis_multimask(W_half, volume_shape, pc_mask_assignment):
    """Per-mask-block SVD: orthonormalise each mask group independently.

    This preserves mask localization that the projected CG M-step enforces.
    PCs assigned to different masks are never mixed by the SVD.

    Returns ``(U_real, s, Vt)`` like :func:`_orthonormalize_W_to_basis`; ``Vt`` is block diagonal
    over the mask groups, so ``W = U diag(sqrt(s)) Vt`` column group by column group.
    """
    vs = volume_shape
    half_vs = ftu.volume_shape_to_half_volume_shape(vs)
    q = W_half.shape[1]
    vol_size = int(np.prod(vs))
    assignment = np.asarray(pc_mask_assignment)

    W_half_arr = np.asarray(W_half).T.reshape(q, *half_vs)
    W_real_vol = np.asarray(ftu.get_idft3_real(W_half_arr, vs))
    W_real = W_real_vol.reshape(q, vol_size).T.astype(np.float32)

    U_out = np.zeros_like(W_real)
    s_out = np.zeros(q, dtype=np.float32)
    Vt_out = np.zeros((q, q), dtype=np.float32)

    for mask_idx in range(int(assignment.max()) + 1):
        cols = np.where(assignment == mask_idx)[0]
        if len(cols) == 0:
            continue
        W_block = W_real[:, cols]
        U_block, S_block, Vt_block = np.linalg.svd(W_block, full_matrices=False)
        Vt_out[np.ix_(cols, cols)] = Vt_block
        s_block = (S_block**2 * vol_size).astype(np.float32)
        U_block = U_block / np.sqrt(vol_size)
        # Place back into the original column order
        for i, c in enumerate(cols):
            U_out[:, c] = U_block[:, i]
            s_out[c] = s_block[i]

    U_real = U_out.T.reshape(q, *vs).astype(np.float32)
    return U_real, s_out, Vt_out


# ─────────────────────────────────────────────────────────────────────────
# RefitB helpers (used inside EM when refitb_every > 0)
# ─────────────────────────────────────────────────────────────────────────


@jax.jit
def _refitb_Gi_hi_batch(PU, centered_images):
    """G_i = conj(PU) @ PU^T,  h_i = conj(PU) @ y. Real-valued, per batch."""
    G_batch = (jnp.conj(PU) @ PU.transpose(0, 2, 1)).real
    h_batch = (jnp.conj(PU) @ centered_images[..., None]).real.squeeze(-1)
    return G_batch, h_batch


def _refitb_compute_Gi_hi_from_U_real(
    dataset,
    mean_fourier,
    U_real,
    volume_shape,
    voxel_size,
    batch_size,
    disc_type,
    disc_type_mean,
    apply_image_mask=True,
):
    """Per-image G_i, h_i in the orthonormal basis ``U_real``.

    Notes
    -----
    The basis is passed un-masked / un-gridded; mixing a masked-basis fit
    with the un-masked rebake step would be undefined (multiplication by
    a real-space mask is not invertible). The data fit absorbs the mask
    via the dataset's image mask just like the rest of the EM.
    """
    image_shape = tuple(volume_shape[:2])
    q = int(U_real.shape[0])
    vol_size = int(np.prod(volume_shape))

    U_fourier = np.zeros((vol_size, q), dtype=np.complex64)
    for j in range(q):
        U_fourier[:, j] = ftu.get_dft3(U_real[j]).reshape(-1)
    U_jax = jnp.array(U_fourier)

    mean_for_slicing = core.precompute_cubic_coefficients(mean_fourier, volume_shape)
    mean_jax = jnp.array(mean_for_slicing)

    n_images = dataset.n_images
    G_all = np.zeros((n_images, q, q), dtype=np.float64)
    h_all = np.zeros((n_images, q), dtype=np.float64)

    for (
        batch,
        rotation_matrices,
        translations,
        ctf_params,
        _noise_var,
        _particle_indices,
        image_indices,
    ) in dataset.iter_batches(
        batch_size,
        by_image=not getattr(dataset, "tilt_series_flag", False),
    ):
        images = dataset.process_images(batch, apply_image_mask=apply_image_mask)
        noise_variance = _image_noise_variance(dataset, image_indices, ctf_params, half_image=False)

        images = core.translate_images(images, translations, image_shape) / jnp.sqrt(noise_variance)
        CTF = _image_ctf_evaluator(dataset)(ctf_params, image_shape, voxel_size) / jnp.sqrt(noise_variance)

        projected_mean = (
            core.slice_volume(
                mean_jax,
                rotation_matrices,
                image_shape,
                volume_shape,
                disc_type_mean,
            )
            * CTF
        )
        centered_images = images - projected_mean

        PU = batch_over_vol_slice_volume(
            U_jax,
            rotation_matrices,
            image_shape,
            volume_shape,
            disc_type,
        )
        PU = PU * CTF[:, None, :]

        G_batch, h_batch = _refitb_Gi_hi_batch(PU, centered_images)
        indices = np.asarray(image_indices)
        G_all[indices] = np.asarray(G_batch, dtype=np.float64)
        h_all[indices] = np.asarray(h_batch, dtype=np.float64)

    return G_all, h_all


def _refitb_coordinate_change(s_before, Vt_before, R_refit, s_refit, eps=1e-30):
    """Map latent coordinates of ``W = U diag(sqrt(s_before)) Vt_before`` to those of the refitted loadings.

    The refit replaces ``W`` by ``(U R_refit) diag(sqrt(s_refit))``. ``W z`` is unchanged for
    ``z' = diag(1 / sqrt(s_refit)) R_refit^T diag(sqrt(s_before)) Vt_before z``.
    """
    scale_before = np.sqrt(np.maximum(np.asarray(s_before, dtype=np.float64), 0.0))
    scale_refit = np.sqrt(np.maximum(np.asarray(s_refit, dtype=np.float64), eps))
    R = np.asarray(R_refit, dtype=np.float64)
    return (R.T * scale_before[None, :]) @ np.asarray(Vt_before, dtype=np.float64) / scale_refit[:, None]


def _refitb_em_steps(G_all, h_all, B_init, n_inner_iters=3, eps=1e-8, B_prior=None, kappa=0.0):
    """A few EM iterations on B in a fixed span.

    Optionally regularises with an inverse-Wishart-style ridge:
        B_new = (Σ T_i + κ B_prior) / (n + κ)
    """
    n, q, _ = G_all.shape
    B = np.array(B_init, dtype=np.float64)
    if B_prior is None:
        B_prior = np.eye(q, dtype=np.float64)
    else:
        B_prior = np.array(B_prior, dtype=np.float64)

    for _ in range(n_inner_iters):
        B_inv = np.linalg.inv(B)
        P_all = np.linalg.inv(B_inv[None] + G_all)
        m_all = np.einsum("nij,nj->ni", P_all, h_all)
        T_all = P_all + np.einsum("ni,nj->nij", m_all, m_all)
        sum_T = np.sum(T_all, axis=0)
        if kappa > 0:
            B = (sum_T + kappa * B_prior) / (n + kappa)
        else:
            B = sum_T / n
        B = 0.5 * (B + B.T) + eps * np.eye(q)
    return B


# ─────────────────────────────────────────────────────────────────────────
# Cross-fitted latent covariance, contrast prior and posteriors
# (docs/math/ppca_crossfit.md)
# ─────────────────────────────────────────────────────────────────────────


class LatentPosteriors(NamedTuple):
    """Per-image output of :func:`_latent_posteriors`."""

    mean: np.ndarray
    second_moment: np.ndarray
    mean_c: np.ndarray
    likelihood_mean: np.ndarray
    likelihood_precision: np.ndarray


class LatentCovarianceFit(NamedTuple):
    """Output of :func:`_fit_latent_covariance`."""

    B: np.ndarray
    n_iterations: int
    contrast_variance: float
    log_likelihood: float
    noise_scale: float = 1.0
    # False when the last stage of the fit stopped at its limit of EM steps.
    converged: bool = True


def _dataset_of_images(dataset, local_image_indices):
    """``dataset`` restricted to some of its images, built the way its half-set datasets are.

    Image ``j`` of the result is image ``local_image_indices[j]`` of ``dataset``.
    """
    if dataset.prefers_independent_halfset_datasets():
        return dataset.reload_from_original_images(dataset.original_image_indices_from_local(local_image_indices))
    return dataset.subset(local_image_indices)


def _crossfit_folds(dataset, n_folds, seed=0):
    """Folds of the cross-fit: for each fold, its local image indices in each of the two half-sets.

    Two folds are the two half-sets. More folds split each half-set at random into ``n_folds``
    parts of nearly equal size, fold ``f`` being part ``f`` of both half-sets, so that a fit without
    a fold keeps images of both. The tilt images of a particle stay in one fold.
    """
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError(f"cross-fitting needs at least two folds, got {n_folds}")
    halves = [np.asarray(dataset.halfset_local_image_indices(k), dtype=np.int64) for k in range(2)]
    if n_folds == 2:
        empty = np.zeros(0, dtype=np.int64)
        return [[halves[0], empty], [empty, halves[1]]]
    rng = np.random.default_rng(seed)
    tilt_series = bool(getattr(dataset, "tilt_series_flag", False))
    folds = [[None, None] for _ in range(n_folds)]
    for k in range(2):
        if tilt_series:
            particles = dataset.tilt_particles
            units = [np.asarray(particles[int(p)], dtype=np.int64) for p in dataset.halfset_local_group_indices(k)]
        else:
            units = halves[k]
        if len(units) < n_folds:
            raise ValueError(f"half-set {k} has {len(units)} particles, fewer than the {n_folds} cross-fit folds")
        for fold, part in zip(folds, np.array_split(rng.permutation(len(units)), n_folds)):
            fold[k] = np.sort(np.concatenate([units[int(u)] for u in part]) if tilt_series else units[part])
    return folds


def _latent_posteriors(
    dataset,
    mean_for_slicing,
    W_half,
    batch_size,
    *,
    disc_type_mean,
    disc_type,
    contrast_mode,
    contrast_grid,
    contrast_weights,
    contrast_mean,
    contrast_variance,
    loading_cov_shell,
    noise_scale=1.0,
):
    """E-step alone, for every image of ``dataset``, in the coordinates of ``W_half``.

    Returns a :class:`LatentPosteriors`: the posterior moments ``E[z | y]``, ``E[z z^T | y]`` and
    ``E[c | y]``, and the likelihood of the latent on its own at the posterior-mean contrast ``c``.
    ``p(y | z, c)`` is Gaussian in ``z`` with precision ``c^2 H`` and mean
    ``(c^2 H)^-1 (c g - c^2 h)``: the estimate and precision with no latent prior, which is what a
    density estimator that deconvolves the per-image noise needs. ``noise_scale`` multiplies the
    noise variance of every image (the scale estimated by :func:`_fit_latent_covariance`).
    """
    means, second_moments, mean_cs, likelihood_means, likelihood_precisions = [], [], [], [], []
    for batch_half, ctf_params, rotation_matrices, translations, image_indices in _iter_processed_batches_half(
        dataset, batch_size
    ):
        moments = {}
        noise_variance = _image_noise_variance(dataset, image_indices, ctf_params)
        if noise_scale != 1.0:
            noise_variance = noise_variance * noise_scale
        _, _, ez_batch, smz_batch, _, _, mean_c, _, _, _ = E_M_step_batch_half(
            batch_half,
            None,
            None,
            mean_for_slicing,
            W_half,
            ctf_params,
            rotation_matrices,
            translations,
            dataset.image_shape,
            dataset.volume_shape,
            dataset.grid_size,
            dataset.voxel_size,
            noise_variance,
            _image_ctf_evaluator(dataset),
            compute_ll=False,
            disc_type_mean=disc_type_mean,
            disc_type=disc_type,
            compute_stats=False,
            contrast_mode=contrast_mode,
            contrast_grid=contrast_grid,
            contrast_weights=contrast_weights,
            contrast_mean=contrast_mean,
            contrast_variance=contrast_variance,
            loading_cov_shell=loading_cov_shell,
            moments_out=moments,
        )
        means.append(np.array(ez_batch))
        second_moments.append(np.array(smz_batch))
        mean_cs.append(np.array(mean_c))
        c = np.asarray(mean_c, dtype=np.float64)
        precision = c[:, None, None] ** 2 * np.asarray(moments["H"], dtype=np.float64)
        linear = c[:, None] * np.asarray(moments["g"], dtype=np.float64) - c[:, None] ** 2 * np.asarray(
            moments["h"], dtype=np.float64
        )
        q = precision.shape[-1]
        # A relative ridge keeps the solve defined for an image that does not constrain a direction.
        ridge = 1e-8 * np.trace(precision, axis1=1, axis2=2)[:, None, None] / q * np.eye(q)
        likelihood_means.append(np.linalg.solve(precision + ridge, linear[..., None])[..., 0])
        likelihood_precisions.append(precision)
    return LatentPosteriors(
        mean=np.concatenate(means, axis=0),
        second_moment=np.concatenate(second_moments, axis=0),
        mean_c=np.concatenate(mean_cs),
        likelihood_mean=np.concatenate(likelihood_means, axis=0),
        likelihood_precision=np.concatenate(likelihood_precisions, axis=0),
    )


def _posteriors_from_statistics(
    stats,
    *,
    contrast_mode,
    contrast_grid,
    contrast_weights,
    contrast_mean,
    contrast_variance,
    noise_scale=1.0,
):
    """Posterior moments of the latent ``z ~ N(0, I)`` and the contrast from the statistics of
    :func:`_latent_statistics`, one row per entry (an image, or a particle of a tilt series).

    Model: ``y = c A (mu + W z) + noise``, with the statistics computed along the loadings ``W``.
    For a particle of a tilt series the statistics are sums over its tilt images, so the latent
    and the contrast are those of the particle, shared by its tilt images: the model with which
    :func:`_fit_latent_covariance` fits the latent covariance and the contrast prior. The contrast
    is ``N(contrast_mean, contrast_variance)``, marginalised or profiled as in the E-step of
    :func:`EM` (``contrast_mode``), or one with ``contrast_mode="none"``. ``noise_scale``
    multiplies the noise variance (it divides every statistic).

    Returns a :class:`LatentPosteriors`; its likelihood terms are those of :func:`_latent_posteriors`:
    precision ``c^2 H`` and mean ``(c^2 H)^-1 (c g - c^2 h)`` at the posterior-mean contrast ``c``.
    See docs/math/ppca_crossfit.md, "Tilt series".
    """
    H = np.asarray(stats["H"], dtype=np.float64) / noise_scale
    g = np.asarray(stats["g"], dtype=np.float64) / noise_scale
    h = np.asarray(stats["h"], dtype=np.float64) / noise_scale
    q = H.shape[-1]
    if contrast_mode == "none":
        covariance = np.linalg.inv(np.eye(q)[None] + H)
        mean = np.einsum("nij,nj->ni", covariance, g - h)
        second_moment = covariance + mean[:, :, None] * mean[:, None, :]
        mean_c = np.ones(H.shape[0])
    else:
        from recovar.ppca import contrast_posterior

        result = contrast_posterior.solve_latent_posterior(
            H=jnp.asarray(H, dtype=jnp.float64),
            g=jnp.asarray(g, dtype=jnp.float64),
            h=jnp.asarray(h, dtype=jnp.float64),
            lambdas=jnp.ones(q, dtype=jnp.float64),
            contrast_mode=contrast_mode,
            contrast_nodes=None if contrast_grid is None else jnp.asarray(contrast_grid),
            contrast_weights=None if contrast_weights is None else jnp.asarray(contrast_weights),
            contrast_mean=contrast_mean,
            contrast_variance=contrast_variance,
            **{
                name: jnp.asarray(np.asarray(stats[name], dtype=np.float64) / noise_scale, dtype=jnp.float64)
                for name in ("t", "nu", "y_norm_sq")
            },
        )
        mean = np.asarray(result.mean_z, dtype=np.float64)
        second_moment = np.asarray(result.second_moment_z, dtype=np.float64)
        mean_c = np.asarray(result.mean_c, dtype=np.float64)
    precision = mean_c[:, None, None] ** 2 * H
    linear = mean_c[:, None] * g - mean_c[:, None] ** 2 * h
    # A relative ridge keeps the solve defined for an entry that does not constrain a direction.
    ridge = 1e-8 * np.trace(precision, axis1=1, axis2=2)[:, None, None] / q * np.eye(q)
    return LatentPosteriors(
        mean=mean,
        second_moment=second_moment,
        mean_c=mean_c,
        likelihood_mean=np.linalg.solve(precision + ridge, linear[..., None])[..., 0],
        likelihood_precision=precision,
    )


def _particles_of_fold(dataset, fold_images, particle_of_image):
    """Particle (of the parent dataset) of each particle of a tilt-series fold dataset.

    Image ``j`` of the fold dataset is image ``fold_images[j]`` of the parent, whose particle is
    ``particle_of_image``. A particle must have all its tilt images in the fold.
    """
    parent_images = np.asarray(fold_images, dtype=np.int64)
    out = np.empty(len(dataset.tilt_particles), dtype=np.int64)
    for local, images in enumerate(dataset.tilt_particles):
        parents = np.unique(particle_of_image[parent_images[np.asarray(images, dtype=np.int64)]])
        if parents.size != 1:
            raise ValueError(f"tilt images of fold particle {local} belong to particles {parents.tolist()}")
        out[local] = parents[0]
    return out


def _latent_statistics(dataset, mean_for_slicing, U_half, batch_size, *, disc_type_mean, disc_type):
    """Per-image sufficient statistics of the latent posterior in the basis ``U_half``.

    With ``A_i = CTF_i P_i / sigma`` and whitened image ``y_i``: ``H = (A U)^T (A U)``,
    ``g = (A U)^T y``, ``h = (A U)^T A mu``, ``t = y^T A mu``, ``nu = |A mu|^2``,
    ``y_norm_sq = |y|^2``. Same image processing as the E-step of :func:`EM`.

    For tilt series the rows are particles: the statistics are summed over the tilt images of a
    particle, which share one latent variable.
    """
    names = ("H", "g", "h", "t", "nu", "y_norm_sq")
    collected = {name: [] for name in names}
    image_order = []
    prior_precision = jnp.ones(U_half.shape[1], dtype=U_half.real.dtype)
    for batch_half, ctf_params, rotation_matrices, translations, image_indices in _iter_processed_batches_half(
        dataset, batch_size
    ):
        out = _e_step_half_inner(
            batch_half,
            mean_for_slicing,
            U_half,
            ctf_params,
            rotation_matrices,
            translations,
            dataset.voxel_size,
            _image_noise_variance(dataset, image_indices, ctf_params),
            dataset.image_shape,
            dataset.volume_shape,
            _image_ctf_evaluator(dataset),
            False,
            disc_type_mean,
            disc_type,
            prior_precision,
        )
        for name, value in zip(names, out[7:13]):
            collected[name].append(np.asarray(value, dtype=np.float64))
        image_order.append(np.asarray(image_indices))
    stats = {name: np.concatenate(values, axis=0) for name, values in collected.items()}
    if not getattr(dataset, "tilt_series_flag", False):
        return stats
    # One latent (and one contrast) per particle: the statistics of its tilt images add up.
    image_order = np.concatenate(image_order)
    particles = dataset.tilt_particles
    particle_of_image = np.empty(dataset.n_images, dtype=np.int64)
    for particle, images in enumerate(particles):
        particle_of_image[images] = particle
    rows = particle_of_image[image_order]
    summed = {}
    for name, values in stats.items():
        summed[name] = np.zeros((len(particles), *values.shape[1:]), dtype=np.float64)
        np.add.at(summed[name], rows, values)
    return summed


@jax.jit
def _gaussian_latent_moments(rotated_H, rotated):
    """``mean_i E[z z^T | y_i]`` and the log-likelihood (up to a constant) for ``z ~ N(0, I)``.

    Per image the posterior precision is ``I + rotated_H`` and the linear term ``rotated``.
    """
    q = rotated_H.shape[-1]
    precision = jnp.eye(q, dtype=rotated_H.dtype)[None] + rotated_H
    covariance = jnp.linalg.inv(precision)
    mean = jnp.einsum("nij,nj->ni", covariance, rotated)
    second_moment = jnp.mean(covariance, axis=0) + jnp.einsum("ni,nj->ij", mean, mean) / rotated.shape[0]
    log_likelihood = 0.5 * (jnp.sum(rotated * mean) - jnp.sum(jnp.linalg.slogdet(precision)[1]))
    # sum_i E[z^T H_i z - 2 l_i^T z | y_i]: the part of the expected residual that depends on z.
    residual = (
        jnp.sum(rotated_H * covariance)
        + jnp.einsum("ni,nij,nj->", mean, rotated_H, mean)
        - 2.0 * jnp.sum(rotated * mean)
    )
    return second_moment, log_likelihood, residual


@jax.jit
def _contrast_expected_residual(
    H, g, h, t, nu, y_norm_sq, mean_c, second_moment_c, mean_cz, mean_c2z, second_moment_czz
):
    """``sum_i E[(s_i - Gamma_i theta)^T Gamma_i^-1 (s_i - Gamma_i theta) | y_i]``, ``theta = (c, c z)``.

    ``s_i = (t, g)`` and ``Gamma_i = [[nu, h^T], [h, H]]``; ``y_norm_sq`` is ``s_i^T Gamma_i^-1 s_i``.
    """
    return (
        jnp.sum(y_norm_sq)
        - 2.0 * (jnp.sum(t * mean_c) + jnp.sum(g * mean_cz))
        + jnp.sum(nu * second_moment_c)
        + 2.0 * jnp.sum(h * mean_c2z)
        + jnp.sum(H * second_moment_czz)
    )


def _fit_latent_covariance(
    stats,
    B_init,
    *,
    contrast_mode="none",
    contrast_grid=None,
    contrast_weights=None,
    contrast_mean=1.0,
    contrast_variance=np.inf,
    learn_contrast_prior=False,
    learn_noise_scale=False,
    block_assignment=None,
    max_iters=5000,
    rtol=1e-6,
):
    """Maximum-likelihood latent covariance ``B`` for fixed loadings, by EM on ``B`` alone.

    Model per image: ``y = c A (mu + U z) + noise``, ``z ~ N(0, B)``, with ``U`` fixed and the
    contrast ``c`` either one or marginalised as in the E-step of :func:`EM`. An EM step sets
    ``B = mean_i E[z z^T | y_i]`` under the current ``B``; this increases the marginal likelihood
    of the images in ``stats`` (:func:`_latent_statistics`).

    ``learn_contrast_prior``: with a contrast model, the contrast prior is ``N(1, s2)`` and ``s2``
    is estimated with ``B`` (EM step ``s2 = mean_i E[(c - 1)^2 | y_i]``), starting from
    ``contrast_variance``.

    ``block_assignment``: group of each component. Components of different groups are kept
    uncorrelated (``B`` block diagonal), which is the constrained maximum-likelihood update.

    ``learn_noise_scale``: the images enter the latent model only through their projection on the
    span of the projected mean and components, the statistic ``s = (t, g)`` with Gram matrix
    ``Gamma = [[nu, h^T], [h, H]]`` (``g - h`` and ``H`` without a contrast). The model says
    ``s ~ N(Gamma theta, Gamma)`` with ``theta = (c, c z)``. Variance that the components leave
    out (heterogeneity outside their span, interpolation error) adds to the noise of ``s``, and a
    fit that does not know it puts it in ``B``. With this option the noise of the statistic is
    ``tau Gamma`` and the scalar ``tau >= 1`` is estimated with ``B`` by maximum likelihood of the
    statistic, in the same EM: the step of ``tau`` is the mean over images and coordinates of the
    expected residual ``E[(s - Gamma theta)^T Gamma^-1 (s - Gamma theta) | y]``, not below 1
    (docs/math/ppca_crossfit.md). ``tau`` is variance added to the image noise, so it is not
    allowed below 1: with a contrast prior and coordinates far from Gaussian the unconstrained
    maximum can be (0.69 on a set of 100 unrelated molecules whose true value is 2.2). The fit
    without a scale is run first; if the step of ``tau`` at its fixed point stays at 1, that fit is
    the constrained maximum and is returned unchanged, otherwise the EM continues from it with
    ``tau`` free. Not available with a profiled contrast, which has no marginal likelihood.
    ``log_likelihood`` is then that of the statistic, and ``n_iterations`` counts the EM steps of
    both stages.

    The EM map of ``(B, log tau)`` is accelerated by squared extrapolation (SQUAREM; Varadhan and
    Roland 2008): two EM steps define an extrapolated point, which is kept only if it is a valid covariance whose
    likelihood is not below that of the first of the two steps. The likelihood therefore never
    decreases and the fixed points are those of EM. A profiled contrast has no marginal likelihood
    to check, so that mode takes plain EM steps. ``n_iterations`` counts EM steps; the fit stops
    when one EM step changes ``B`` (relative Frobenius norm) and ``log tau`` by less than ``rtol``.

    Each stage takes at most ``max_iters`` EM steps. The variance of a component that the images
    do not support goes to zero, and EM approaches a zero variance slowly (its steps fall like
    one over their number, which the extrapolation shortens by a constant factor only): 100,000
    single-particle images without a mask at noise 10 took 1,800 and 1,400 steps for the two
    stages. A stage that reaches the limit is reported with a warning and ``converged=False``;
    what is left to move is then the variance of the weakest components, which is over-stated.

    Returns a :class:`LatentCovarianceFit`.
    """
    H = np.asarray(stats["H"], dtype=np.float64)
    linear = np.asarray(stats["g"], dtype=np.float64) - np.asarray(stats["h"], dtype=np.float64)
    q = H.shape[-1]
    same_block = None
    if block_assignment is not None:
        assignment = np.asarray(block_assignment)
        same_block = assignment[:, None] == assignment[None, :]
    with_contrast = contrast_mode != "none"
    learn_contrast_prior = bool(learn_contrast_prior) and with_contrast
    learn_noise_scale = bool(learn_noise_scale)
    if learn_noise_scale and contrast_mode == "profile":
        raise ValueError("the noise scale of the latent statistic cannot be estimated with a profiled contrast")
    n_images = H.shape[0]

    def restricted_norm(gram, statistic):
        # s^T Gamma^-1 s: the squared norm of the whitened image projected on the span. The mean
        # and the components have unrelated scales (condition number of Gamma near 1e9), so Gamma is
        # first scaled to a unit diagonal. The ridge only keeps the solve defined for an image
        # that does not constrain a direction; it lowers the norm, and a norm below what the fit
        # explains is a likelihood gain proportional to 1/tau, so it has to stay negligible.
        diagonal = np.einsum("nii->ni", gram)
        scale = np.where(diagonal > 0.0, 1.0 / np.sqrt(np.where(diagonal > 0.0, diagonal, 1.0)), 0.0)
        scaled_gram = gram * scale[:, :, None] * scale[:, None, :] + 1e-12 * np.eye(gram.shape[-1])
        scaled_statistic = statistic * scale
        return np.einsum(
            "ni,ni->n", scaled_statistic, np.linalg.solve(scaled_gram, scaled_statistic[..., None])[..., 0]
        )

    if with_contrast:
        from recovar.ppca import contrast_posterior

        g = np.asarray(stats["g"], dtype=np.float64)
        h = np.asarray(stats["h"], dtype=np.float64)
        # Double precision: in single precision the EM steps stop decreasing at a relative change
        # of about 1e-6, the stopping threshold, and the likelihoods cannot be compared.
        scalars = {name: np.asarray(stats[name], dtype=np.float64) for name in ("t", "nu", "y_norm_sq")}
        if learn_noise_scale:
            # Likelihood of the statistic: the image norm is replaced by that of its projection.
            gram = np.zeros((n_images, q + 1, q + 1))
            gram[:, 0, 0] = scalars["nu"]
            gram[:, 0, 1:] = gram[:, 1:, 0] = h
            gram[:, 1:, 1:] = H
            scalars["y_norm_sq"] = restricted_norm(gram, np.concatenate([scalars["t"][:, None], g], axis=1))
        nodes = None if contrast_grid is None else jnp.asarray(contrast_grid)
        weights = None if contrast_weights is None else jnp.asarray(contrast_weights)
    elif learn_noise_scale:
        linear_norm = float(np.sum(restricted_norm(H, linear)))
    statistic_size = q + 1 if with_contrast else q
    if learn_contrast_prior:
        contrast_mean = 1.0

    def em_step(B, s2, noise_scale=1.0, update_noise_scale=False):
        """One EM step from ``(B, s2, noise_scale)``: the updated triple and the log-likelihood there.

        ``noise_scale`` divides every statistic and moves only with ``update_noise_scale``.
        Without ``learn_noise_scale`` the log-likelihood leaves out terms that do not depend on
        ``(B, s2)``; with it the log-likelihood is that of the statistic, up to a constant.
        """
        # Coordinates z = L z' in which the prior of z' is the identity.
        L = np.linalg.cholesky(B)
        s2_new = s2
        residual = None
        # L^T H L of every image as two products over all images at once (a product per image is
        # several times slower); the sums over images are taken on the device.
        H_L = (H.reshape(-1, q) @ L).reshape(n_images, q, q)
        rotated_H = (H_L.transpose(0, 2, 1).reshape(-1, q) @ L).reshape(n_images, q, q).transpose(0, 2, 1)
        rotated_H = jnp.asarray(rotated_H / noise_scale, dtype=jnp.float64)
        if not with_contrast:
            second_moment, log_likelihood, residual = _gaussian_latent_moments(
                rotated_H, jnp.asarray(linear @ L / noise_scale, dtype=jnp.float64)
            )
            second_moment, log_likelihood = np.asarray(second_moment, dtype=np.float64), float(log_likelihood)
            if learn_noise_scale:
                residual = float(residual) + linear_norm / noise_scale
                # Relative to tau = 1, where the fit then follows that without a scale exactly.
                log_likelihood -= 0.5 * linear_norm * (1.0 / noise_scale - 1.0)
        else:
            rotated_g = jnp.asarray(g @ L / noise_scale, dtype=jnp.float64)
            rotated_h = jnp.asarray(h @ L / noise_scale, dtype=jnp.float64)
            scaled = {name: jnp.asarray(value / noise_scale, dtype=jnp.float64) for name, value in scalars.items()}
            result = contrast_posterior.solve_latent_posterior(
                H=rotated_H,
                g=rotated_g,
                h=rotated_h,
                lambdas=jnp.ones(q, dtype=jnp.float64),
                contrast_mode=contrast_mode,
                contrast_nodes=nodes,
                contrast_weights=weights,
                contrast_mean=contrast_mean,
                contrast_variance=s2,
                **scaled,
            )
            second_moment = np.asarray(jnp.mean(result.second_moment_z, axis=0), dtype=np.float64)
            log_likelihood = None
            if result.marginal_ll is not None:
                log_likelihood = float(jnp.sum(result.marginal_ll))
                if np.isfinite(s2):
                    # The solver leaves out the normalisation of the contrast prior N(mean, s2).
                    log_likelihood -= 0.5 * H.shape[0] * np.log(s2)
            if learn_contrast_prior:
                mean_c = float(jnp.mean(result.mean_c))
                second_c = float(jnp.mean(result.second_moment_c))
                s2_new = max(second_c - 2.0 * mean_c + 1.0, 1e-4)
            if update_noise_scale:
                residual = float(
                    _contrast_expected_residual(
                        rotated_H,
                        rotated_g,
                        rotated_h,
                        scaled["t"],
                        scaled["nu"],
                        scaled["y_norm_sq"],
                        result.mean_c,
                        result.second_moment_c,
                        result.mean_cz,
                        result.mean_c2z,
                        result.second_moment_czz,
                    )
                )
        noise_scale_new = noise_scale
        if learn_noise_scale:
            log_likelihood -= 0.5 * n_images * statistic_size * np.log(noise_scale)
        if update_noise_scale:
            # The noise of the statistic is tau Gamma, so the EM step of tau is the mean expected
            # residual per coordinate of the statistic (``residual`` is in units of the current
            # tau). tau >= 1: the scale stands for variance added to the image noise, and the
            # expected log-likelihood has one maximum in tau, so the constrained step clips.
            noise_scale_new = max(noise_scale * residual / (n_images * statistic_size), 1.0)
        B_new = L @ second_moment @ L.T
        if same_block is not None:
            B_new = np.where(same_block, B_new, 0.0)
        return 0.5 * (B_new + B_new.T), s2_new, noise_scale_new, log_likelihood

    def is_covariance(B):
        if not np.all(np.isfinite(B)):
            return False
        try:
            np.linalg.cholesky(B)
        except np.linalg.LinAlgError:
            return False
        return True

    accelerate = contrast_mode != "profile"

    def fit_covariance(B, s2, noise_scale, update_noise_scale):
        """EM from ``(B, s2, noise_scale)`` to a fixed point; the scale moves only with ``update_noise_scale``.

        Returns ``(B, s2, noise_scale, log-likelihood at an earlier iterate, number of EM steps,
        change of the last EM step)``; the fit converged if that change is below ``rtol``.
        """
        log_likelihood = None
        n_iterations = 0
        change = np.inf
        while n_iterations < max_iters:
            B1, s2_1, tau_1, log_likelihood = em_step(B, s2, noise_scale, update_noise_scale)
            n_iterations += 1
            log_first = np.log(tau_1 / noise_scale)
            change = max(np.linalg.norm(B1 - B) / np.linalg.norm(B), abs(log_first))
            if change < rtol or n_iterations >= max_iters:
                B, s2, noise_scale = B1, s2_1, tau_1
                break
            B2, s2_2, tau_2, log_likelihood_1 = em_step(B1, s2_1, tau_1, update_noise_scale)
            n_iterations += 1
            log_likelihood = log_likelihood_1
            # Squared extrapolation of the EM map through three iterates of (B, log tau). The
            # contrast variance is not extrapolated: it keeps its value after the two EM steps.
            first = B1 - B
            second = B2 - 2.0 * B1 + B
            log_second = np.log(tau_2 / tau_1) - log_first
            # B and log tau have unrelated scales: a change of log tau counts as a relative change of B.
            unit = np.linalg.norm(B)
            norm_first = np.hypot(np.linalg.norm(first), unit * log_first)
            norm_second = np.hypot(np.linalg.norm(second), unit * log_second)
            accepted = False
            if accelerate and norm_second > 0.0 and n_iterations < max_iters:
                step = max(norm_first / norm_second, 1.0)
                B_try = B + 2.0 * step * first + step**2 * second
                log_tau_try = np.log(noise_scale) + 2.0 * step * log_first + step**2 * log_second
                tau_try = float(np.exp(max(log_tau_try, 0.0))) if update_noise_scale else noise_scale
                if is_covariance(B_try):
                    B3, s2_3, tau_3, log_likelihood_try = em_step(B_try, s2_2, tau_try, update_noise_scale)
                    n_iterations += 1
                    if log_likelihood_try >= log_likelihood_1:
                        B, s2, noise_scale, log_likelihood, accepted = B3, s2_3, tau_3, log_likelihood_try, True
            if not accepted:
                B, s2, noise_scale = B2, s2_2, tau_2
        return B, s2, noise_scale, log_likelihood, n_iterations, change

    B = np.array(B_init, dtype=np.float64)
    B = 0.5 * (B + B.T) + 1e-12 * np.trace(B) / q * np.eye(q)
    # The fit without a scale first: where its EM step of tau stays at the bound, it is the
    # constrained maximum and is returned as it is.
    B, s2, noise_scale, log_likelihood, n_iterations, change = fit_covariance(B, float(contrast_variance), 1.0, False)
    if learn_noise_scale:
        _, _, tau_next, log_likelihood = em_step(B, s2, noise_scale, True)
        n_iterations += 1
        if tau_next > 1.0:
            B, s2, noise_scale, _, n_steps, change = fit_covariance(B, s2, noise_scale, True)
            # The likelihood of the statistic at the returned fit.
            log_likelihood = em_step(B, s2, noise_scale, True)[3]
            n_iterations += n_steps + 1
        if not with_contrast:
            log_likelihood -= 0.5 * linear_norm
    converged = bool(change < rtol)
    if not converged:
        logger.warning(
            "latent covariance fit: stopped at the limit of %d EM steps per stage with a relative step of %.1e "
            "(tolerance %.1e); the variances of the weakest components are over-stated",
            max_iters,
            change,
            rtol,
        )
    return LatentCovarianceFit(
        B=B,
        n_iterations=n_iterations,
        contrast_variance=s2 if with_contrast else float("nan"),
        log_likelihood=float("nan") if log_likelihood is None else log_likelihood,
        noise_scale=noise_scale,
        converged=converged,
    )


def _diagonalize_latent_covariance(B, block_assignment=None):
    """Rotation ``R`` and eigenvalues ``s`` with ``B = R diag(s) R^T``, largest eigenvalue first.

    With ``block_assignment`` every group of components is diagonalised on its own and keeps its
    columns, so that a component stays with its group (``B`` must be block diagonal).
    """
    B = np.asarray(B, dtype=np.float64)
    q = B.shape[0]
    assignment = np.zeros(q, dtype=np.int64) if block_assignment is None else np.asarray(block_assignment)
    R = np.zeros((q, q), dtype=np.float64)
    s = np.zeros(q, dtype=np.float64)
    for group in np.unique(assignment):
        columns = np.where(assignment == group)[0]
        eigenvalues, eigenvectors = np.linalg.eigh(B[np.ix_(columns, columns)])
        order = np.argsort(eigenvalues)[::-1]
        R[np.ix_(columns, columns)] = eigenvectors[:, order]
        s[columns] = eigenvalues[order]
    return R, np.maximum(s, 0.0)


def _fold_span_bases(W_half, U_real, volume_shape, pc_mask_assignment=None):
    """Two bases of the span of ``W_half`` (loadings fitted without a fold), against the basis ``U_real``.

    Returns ``(projected, aligned, cosines)``; the first two are half-Fourier ``(half_vol, q)``
    arrays like ``W_half``:

    - ``projected[:, m]`` is the orthogonal projection of component ``m`` of ``U_real`` on the
      span of ``W_half``: the part of that component the loadings fitted without the fold can
      represent.
    - ``aligned`` is the orthonormal basis of the span nearest to ``U_real`` in the least-squares
      sense (orthogonal Procrustes: the polar factor of the Gram matrix between the two bases).
    - ``cosines`` are the cosines of the principal angles between the two spans.

    Both bases are combinations of the orthonormal basis of the span that the SVD returns, never
    ``W_half`` divided by its singular values, so a component that the fit switched off (singular
    value near zero) does not turn rounding errors into a direction. With mask groups everything is
    done group by group, so that components of different groups are not mixed. ``U_real`` is
    orthonormal in the convention of :func:`_orthonormalize_W_to_basis`. See
    docs/math/ppca_crossfit.md.
    """
    if pc_mask_assignment is None:
        own_real, _, _ = _orthonormalize_W_to_basis(W_half, volume_shape)
        groups = [np.arange(own_real.shape[0])]
    else:
        own_real, _, _ = _orthonormalize_W_to_basis_multimask(W_half, volume_shape, pc_mask_assignment)
        assignment = np.asarray(pc_mask_assignment)
        groups = [np.where(assignment == group)[0] for group in np.unique(assignment)]
    q = own_real.shape[0]
    own = np.asarray(own_real, dtype=np.float32).reshape(q, -1)
    gram = own.astype(np.float64) @ np.asarray(U_real, dtype=np.float64).reshape(q, -1).T
    gram *= float(np.prod(volume_shape))  # orthonormal bases have real-space norm 1 / sqrt(volume size)
    within_groups = np.zeros((q, q))
    rotation = np.zeros((q, q))
    cosines = np.zeros(q)
    for group in groups:
        block = np.ix_(group, group)
        within_groups[block] = gram[block]
        left, singular_values, right_t = np.linalg.svd(gram[block])
        rotation[block] = left @ right_t
        cosines[group] = singular_values

    def half_fourier(coefficients):
        # Column m of the result is the volume sum_i coefficients[i, m] own_i.
        volumes = (coefficients.T.astype(np.float32) @ own).reshape(q, *volume_shape)
        return np.asarray(ftu.get_dft3_real(jnp.asarray(volumes))).reshape(q, -1).T

    # The projection of U_m on the span is sum_i own_i <own_i, U_m>.
    return half_fourier(within_groups), half_fourier(rotation), cosines


def _crossfit_latent_model(
    datasets_and_loadings,
    means_for_slicing,
    W_half,
    volume_shape,
    batch_size,
    *,
    disc_type_mean,
    disc_type,
    pc_mask_assignment=None,
    contrast_mode="none",
    contrast_grid=None,
    contrast_weights=None,
    contrast_mean=1.0,
    contrast_variance=np.inf,
    learn_noise_scale=False,
    max_iters=5000,
):
    """Latent covariance and contrast prior from images whose loadings did not see them.

    ``W = U diag(sqrt(s)) Vt`` with ``U`` orthonormal. The M-step returns the mode of ``W`` under
    its prior, which shrinks ``s``, and the images that selected the components over-state the
    variance along them. ``datasets_and_loadings`` pairs each set of images with loadings
    re-estimated without them (:func:`_fold_span_bases` gives two bases of their span), and
    ``means_for_slicing`` gives the mean each set is compared with, in the same order.

    The covariance ``B`` of the coordinates along ``U`` is fitted with each image measured along
    the orthonormal basis of that span nearest to ``U`` (``aligned``): directions fitted without
    the image, so that the maximum-likelihood ``B`` has neither bias
    (:func:`_fit_latent_covariance`); the scale of the re-estimated loadings (their shrinkage)
    does not enter. With a contrast model the variance of the contrast prior ``N(1, s2)`` is
    estimated with it, and with ``learn_noise_scale`` the noise scale of the latent statistic
    (``info["noise_scale"]``). With ``B = R diag(s_refit) R^T`` the loadings become
    ``(U R) diag(sqrt(s_refit))``.

    The posterior of an image is that of its coordinates along the refitted loadings, the image
    compared with their projection on the span (``projected``): what the loadings re-estimated
    without it can represent. Fitting ``B`` with the projection instead over-states it: the
    variance along a component that the span reproduces with cosine ``c`` comes out divided by
    ``c**2``. See docs/math/ppca_crossfit.md.

    Returns ``(W_half, posterior_loadings, fold_loadings, info)``: the refitted loadings; for each
    entry of ``datasets_and_loadings``, the refitted loadings projected on the span of its loadings
    (what its images are scored with, in the latent coordinates of ``W_half``); the aligned basis
    of that span turned into loadings the same way (what its images were measured with for ``B``,
    and the re-estimated components for the diagnostics); and a summary.
    """
    if pc_mask_assignment is None:
        U_real, s_fit, _ = _orthonormalize_W_to_basis(W_half, volume_shape)
    else:
        U_real, s_fit, _ = _orthonormalize_W_to_basis_multimask(W_half, volume_shape, pc_mask_assignment)
    q = U_real.shape[0]
    projected, aligned, cosines = zip(
        *(_fold_span_bases(loadings, U_real, volume_shape, pc_mask_assignment) for _, loadings in datasets_and_loadings)
    )
    if len(means_for_slicing) != len(datasets_and_loadings):
        raise ValueError(f"{len(means_for_slicing)} means for {len(datasets_and_loadings)} sets of images")
    parts = [
        _latent_statistics(
            dataset,
            mean_for_slicing,
            jnp.asarray(basis),
            batch_size,
            disc_type_mean=disc_type_mean,
            disc_type=disc_type,
        )
        for (dataset, _), basis, mean_for_slicing in zip(datasets_and_loadings, aligned, means_for_slicing)
    ]
    stats = {name: np.concatenate([part[name] for part in parts], axis=0) for name in parts[0]}
    fit = _fit_latent_covariance(
        stats,
        np.diag(np.asarray(s_fit, dtype=np.float64)),
        contrast_mode=contrast_mode,
        contrast_grid=contrast_grid,
        contrast_weights=contrast_weights,
        contrast_mean=contrast_mean,
        contrast_variance=contrast_variance,
        learn_contrast_prior=True,
        learn_noise_scale=learn_noise_scale,
        block_assignment=pc_mask_assignment,
        max_iters=max_iters,
    )
    R, s_refit = _diagonalize_latent_covariance(fit.B, pc_mask_assignment)
    rotated = np.einsum("kxyz,kj->jxyz", np.asarray(U_real), R.astype(np.float32))
    rotated = rotated * np.sqrt(s_refit).astype(np.float32)[:, None, None, None]
    W_refit = ftu.get_dft3_real(jnp.asarray(rotated)).reshape(q, -1).T
    # A basis V in the coordinates of U becomes the loadings (V R) diag(sqrt(s_refit)). The small
    # changes of basis are done on the host: the device matrix product may run in a reduced
    # precision (TF32 on A100), which shows as a 1e-4 loss of orthonormality.
    to_loadings = (R * np.sqrt(s_refit)[None, :]).astype(np.float32)
    posterior_loadings = [jnp.asarray(np.asarray(basis) @ to_loadings) for basis in projected]
    fold_loadings = [jnp.asarray(np.asarray(basis) @ to_loadings) for basis in aligned]
    info = {
        "n_images": int(stats["H"].shape[0]),
        "n_iterations": int(fit.n_iterations),
        "converged": bool(fit.converged),
        "s_fit": np.asarray(s_fit, dtype=np.float64),
        "s_refit": s_refit,
        "contrast_variance": float(fit.contrast_variance) if contrast_mode != "none" else None,
        "log_likelihood": float(fit.log_likelihood),
        "noise_scale": float(fit.noise_scale),
        # Cosines of the principal angles between the span of each re-estimated loadings and that
        # of the loadings fitted on every image.
        "subspace_cosines": np.stack(cosines),
    }
    return W_refit, posterior_loadings, fold_loadings, info


def _update_noise_from_residuals(halfset_datasets, residual_power_sum, n_images_total, image_shape, ema_alpha, iter_i):
    """Update radial noise model from accumulated whitened residual power.

    The whitened residual power per half-pixel is ``|r_w|² = |(y - μ - Wz) / √σ²|²``.
    If the noise model is correct, ``<|r_w|²> ≈ 1`` per pixel. The ratio
    ``<|r_w|²>_shell`` tells us how to scale the current noise estimate:
    ``σ²_new(k) = σ²_old(k) * <|r_w|²>_k``.

    We use EMA smoothing: ``σ² ← α·σ²_new + (1−α)·σ²_old``.

    Supports RadialNoiseModel (single profile) and VariableRadialNoiseModel
    (per-dose-level profiles — all levels scaled by the same ratio).
    ConstantNoiseModel is skipped with a warning.
    """
    from recovar.reconstruction import noise as noise_module

    # Mean whitened residual power per half-pixel
    mean_res_half = np.asarray(residual_power_sum) / n_images_total  # (half_pix,)

    # Bin into radial shells on the half-spectrum
    radial_grid = np.asarray(ftu.get_grid_of_radial_distances_real(image_shape).reshape(-1), dtype=np.int32)
    max_shell = image_shape[0] // 2 - 1
    # Compute per-shell mean of whitened residual power
    shell_sum = np.bincount(radial_grid, weights=mean_res_half.reshape(-1), minlength=max_shell)[:max_shell]
    shell_count = np.bincount(radial_grid, minlength=max_shell)[:max_shell]
    shell_count = np.maximum(shell_count, 1)
    ratio = shell_sum / shell_count  # per-shell correction factor, should be ~1 if noise is correct

    for ds in halfset_datasets:
        noise_model = ds.noise
        if isinstance(noise_model, noise_module.RadialNoiseModel):
            old_radial = np.asarray(noise_model.noise_variance_radial)
            n_shells = min(len(old_radial), len(ratio))
            new_radial = old_radial.copy()
            new_radial[:n_shells] = old_radial[:n_shells] * ratio[:n_shells]
            smoothed = ema_alpha * new_radial + (1 - ema_alpha) * old_radial
            smoothed = np.maximum(smoothed, 1e-16)
            noise_model.set_variance(jnp.asarray(smoothed, dtype=jnp.float32))
            logger.info(
                "  iter %d noise update: ratio range [%.3f, %.3f], mean %.3f",
                iter_i,
                float(ratio[:n_shells].min()),
                float(ratio[:n_shells].max()),
                float(ratio[:n_shells].mean()),
            )
        elif isinstance(noise_model, noise_module.VariableRadialNoiseModel):
            old_radials = np.asarray(noise_model.noise_variance_radials)
            n_shells = min(old_radials.shape[1], len(ratio))
            new_radials = old_radials.copy()
            new_radials[:, :n_shells] = old_radials[:, :n_shells] * ratio[None, :n_shells]
            smoothed = ema_alpha * new_radials + (1 - ema_alpha) * old_radials
            smoothed = np.maximum(smoothed, 1e-16)
            noise_model.set_variance(jnp.asarray(smoothed, dtype=jnp.float32))
            logger.info(
                "  iter %d noise update (variable): ratio range [%.3f, %.3f], mean %.3f",
                iter_i,
                float(ratio[:n_shells].min()),
                float(ratio[:n_shells].max()),
                float(ratio[:n_shells].mean()),
            )
        else:
            logger.warning(
                "  iter %d: noise update skipped — unsupported noise model type %s", iter_i, type(noise_model).__name__
            )


def EM(
    experiment_dataset,
    mean_estimate,
    W_initial,
    W_prior,
    EM_iter=20,
    disc_type_mean="cubic",
    disc_type="linear_interp",
    disc_type_u="linear_interp",
    return_iteration_data=False,
    return_posterior_info=False,
    recompute_ll=False,
    volume_mask=None,
    dilated_volume_mask=None,
    pcg_maxiter=20,
    contrast_mode="none",
    contrast_grid=None,
    contrast_weights=None,
    contrast_mean=1.0,
    contrast_variance=np.inf,
    projcov_every=0,
    projcov_start=0,
    refitb_every=0,
    refitb_start=0,
    refitb_inner_iters=3,
    refitb_kappa=0.0,
    gpu_memory_to_use=40,
    masks=None,
    pc_mask_assignment=None,
    update_noise=False,
    noise_update_ema=0.5,
    loading_uncertainty=False,
    crossfit_images=None,
    crossfit_folds=2,
    crossfit_noise_scale=False,
    crossfit_means=None,
    fit_datasets=None,
    pc_prior="shared",
    pc_prior_start=4,
    pc_prior_update="em",
    pc_prior_fixed=None,
    tilt_latent="image",
    contrast_scales="particle",
    statistics_means=None,
):
    """Run EM for L2-regularized PPCA.

    Args:
        experiment_dataset: List of cryo-EM datasets.
        mean_estimate: Mean volume estimate (Fourier).
        W_initial: Initial loading matrix.
        W_prior: Prior variance for L2 regularization. Larger → less regularization.
        EM_iter: Number of EM iterations.
        disc_type_mean: Interpolation type for mean projection ('cubic' or 'linear_interp').
        return_iteration_data: If True, return per-iteration diagnostics.
        return_posterior_info: If True, also return ``mean_c`` from the final E-step.
        recompute_ll: If True, recompute data log-likelihood using updated W each iter.
        volume_mask: Real-space support mask used by the M-step PCG solver and the
            post-EM mask projection.
        dilated_volume_mask: Mask passed to ``pca_by_projected_covariance``.
        pcg_maxiter: Max CG iterations in the M-step PCG solve.
        soft_penalty_lam: If >0, use soft mask penalty λ||(1-mask)*W||² in PCG M-step.
        loading_uncertainty: If True, the E-step is variational: the latent precision is averaged
            over the posterior of the loadings (shell-averaged covariance from the previous
            M-step), and the contrast prior is N(1, s2) with s2 re-estimated every iteration
            (``s2 = mean E[(c - 1)^2 | y]``) in place of the ``W *= mean(E[c])`` step. The W prior
            otherwise shrinks the scale of every component, the latents inflate to compensate
            and the contrast drifts above one. See docs/math/ppca_loading_uncertainty.md.

        crossfit_images: Image indices of ``experiment_dataset`` (for tilt series: all the tilt images
            of some particles), with images of both half-sets. Turns cross-fitting on
            (docs/math/ppca_crossfit.md). The loadings are fitted on every image as usual, and
            once more on each half-set alone, from the same start. The latent covariance and the
            contrast prior are then the maximum-likelihood ones of ``crossfit_images``, each
            measured along the orthonormal basis of the span of the loadings fitted without its
            half-set nearest to the joint one (:func:`_crossfit_latent_model`), and the returned
            posteriors of every image are an E-step under that model with the
            returned loadings projected on the span of the loadings fitted without its half-set.
            Costs about one more EM run.
        crossfit_folds: Number of folds of the cross-fit. With the default 2 the folds are the
            half-sets, as described above. With more, each half-set is split at random into that
            many parts (:func:`_crossfit_folds`) and "without its half-set" becomes "without its
            fold": the loadings that an image is scored with are fitted on ``(K - 1) / K`` of the
            images in place of half of them, for ``K`` more EM runs in place of two half-size ones.

        crossfit_noise_scale: With cross-fitting, also estimate the noise scale of the latent
            statistic (``learn_noise_scale`` of :func:`_fit_latent_covariance`): variance that the
            components leave out then goes to the noise of each image's latent instead of the
            latent covariance, and the posteriors are computed with the image noise multiplied by
            that scale.
        crossfit_means: With cross-fitting, one mean estimate (Fourier, like ``mean_estimate``) per
            fold: the regularized mean reconstructed without that fold. The images of a fold are
            compared with it wherever the cross-fit computes their statistics (latent covariance,
            contrast prior, posteriors). ``mean_estimate`` holds the noise of every image it was
            reconstructed from, so the least-squares contrast of an image against it is
            ``(c S + L) / (S + L)`` in place of ``c`` (``S`` the power of the true mean in the
            image, ``L`` that of the noise of the mean): the contrasts are compressed towards one.
            Against the posterior mean of the density given the other images the slope is one and
            there is no offset (docs/math/ppca_crossfit.md, "The mean a fold is compared with").
            None (default) compares every fold with ``mean_estimate``. The fits themselves always
            use ``mean_estimate``.

        pc_prior: ``"shared"`` (default): the prior variance of the loadings is ``W_prior``
            throughout. ``"ml"``: from EM iteration ``pc_prior_start`` (0-based) on, one prior
            variance per component and Fourier shell, re-estimated after every M-step by type-II
            maximum likelihood (:func:`_per_component_shell_prior`); needs ``loading_uncertainty``.
            ``"fixed"``: from the same iteration on, the prior is ``pc_prior_fixed`` (a full-volume
            ``(volume, q)`` per-component prior), not re-estimated. The fits without a fold of the
            cross-fit use ``"fixed"`` with the per-component prior learned here on every image: the
            prior is a hyperparameter of the model, fitted once like the noise variance. Learned
            again on a fold's images alone, the update switches off weak components that the fit on
            every image keeps (fewer images, less evidence), the span the fold's images are scored
            with then misses those components, and their coordinates are undetermined
            (docs/math/ppca_crossfit.md).
        statistics_means: One mean (Fourier, like ``mean_estimate``) per fitted dataset (the two
            half-sets, or ``fit_datasets``): the mean its images are compared with in the E-step
            of the fit, in the statistics ``h``, ``t`` and ``nu`` that the posterior of the
            contrast and the latent is computed from. Meant for the regularized mean of the other
            half-set. ``mean_estimate`` is reconstructed from every image, so it holds the noise
            of the image it is compared with: an image gives it about (volume voxels / images)
            degrees of freedom, and its inner product with its own noise in the mean is that many
            noise variances, next to the energy of the projected mean in the image. The contrast
            against such a mean is pulled to one (unregularized mean) or above the truth
            (regularized mean), and the contrast variance left over is fitted by the loadings.
            The E-step needs the expectation of the density given the other images. The M-step
            still subtracts ``mean_estimate``: with a different mean per half-set the residuals of
            the two half-sets are offset against each other and the loadings fit the offset. With
            cross-fitting the fits without a fold use the same means for the images they keep.
        contrast_scales: What the contrast multiplies in the fit of the loadings. ``"particle"``:
            ``y = c A (mu + W z)``. ``"mean"``: ``y = c A mu + A W z``, where the latent carries the
            amplitude of the deviation from the mean; the posterior of ``(c, z)`` is then Gaussian
            and the contrast is not biased low by components whose loadings are undetermined. The
            cross-fitted latent model and its posteriors always use ``y = c A (mu + W z)``.
        tilt_latent: Tilt series only. ``"image"``: every tilt image is an independent sample in
            the fit, with its own latent variable and contrast. ``"particle"``: the tilt images of
            a particle share one latent variable and one contrast, the model the cross-fit and
            the embedding use (docs/math/contrast_in_ppca_em.md, "Tilt series").
        pc_prior_start: First iteration whose M-step result updates the per-component prior.
        pc_prior_update: ``"em"`` (default) or ``"mackay"``: the fixed-point update of the
            per-component prior (:func:`_per_component_shell_prior`); same fixed points, MacKay's
            converges in far fewer iterations where the signal-to-noise ratio is low.

        fit_datasets: Datasets whose images the loadings are fitted on, in place of the two
            half-sets of ``experiment_dataset`` (used for the fits without a half-set). The
            returned posteriors are those of these images, dataset after dataset.

        projcov_every: int, default 0. Run projected covariance after every
            Nth EM iteration. ``0`` = never (plain PPCA). ``1`` = every iter
            (interleaved). ``EM_iter`` = once at the end (single-shot refinement).
        projcov_start: int, default 0. First EM iter (0-indexed) at which a
            projcov pass is allowed.
        gpu_memory_to_use: Memory budget hint for projcov.

    Returns:
        U: Principal components (SVD of W in half-Fourier).
        S: Singular values squared.
        W: Final loading matrix in half-Fourier.
        expected_zs, second_moment_zs: Posterior moments ``E[z | y]`` and ``E[z z^T | y]`` from the last
            E-step, in the coordinates of the returned basis (``W z = U diag(sqrt(S)) z'``),
            ordered half-set after half-set.
        iteration_data (optional), posterior_info (optional). With ``crossfit_images``,
            ``posterior_info`` also holds ``likelihood_mean`` and ``likelihood_precision`` (the
            estimate and precision of each latent with no latent prior, same coordinates and
            order; :func:`_latent_posteriors`) and ``crossfit`` (a summary of the fit).
    """
    # Initialize
    # import jax.random as jr
    # matrix_key, vector_key = jr.split(jr.PRNGKey(0))
    # W = jr.normal(matrix_key, (experiment_dataset.volume_size, basis_size), dtype = experiment_dataset.dtype_real)
    # W = linalg.batch_dft3(W, experiment_dataset.volume_shape, basis_size)
    # eigenvalue = np.ones(basis_size)
    if pc_prior not in ("shared", "ml", "fixed"):
        raise ValueError(f"pc_prior must be 'shared', 'ml' or 'fixed', not {pc_prior!r}")
    if (pc_prior == "fixed") != (pc_prior_fixed is not None):
        raise ValueError("pc_prior_fixed is the prior of pc_prior='fixed' and is given with it only")
    if pc_prior_start < 0:
        raise ValueError(f"pc_prior_start must not be negative, got {pc_prior_start}")
    if tilt_latent not in ("image", "particle"):
        raise ValueError(f"tilt_latent must be 'image' or 'particle', got {tilt_latent!r}")
    if contrast_scales not in ("particle", "mean"):
        raise ValueError(f"contrast_scales must be 'particle' or 'mean', got {contrast_scales!r}")
    if pc_prior_update not in ("em", "mackay"):
        raise ValueError(f"pc_prior_update must be 'em' or 'mackay', not {pc_prior_update!r}")
    if pc_prior_update != "em" and pc_prior != "ml":
        raise ValueError(f"pc_prior_update={pc_prior_update!r} updates the per-component prior: it needs pc_prior='ml'")
    if pc_prior != "shared" and not loading_uncertainty:
        raise ValueError(
            f"pc_prior={pc_prior!r} needs loading_uncertainty: its update uses the posterior covariance of W"
        )
    if pc_prior != "shared" and (projcov_every > 0 or refitb_every > 0):
        raise ValueError(
            f"pc_prior={pc_prior!r} cannot be combined with the projected-covariance or RefitB rotations of W"
        )
    covariance_datasets = None
    if update_noise and getattr(experiment_dataset, "premultiplied_ctf", False):
        raise NotImplementedError(
            "the noise update from the residuals is not available for premultiplied images: their residual "
            "power near the zeros of the CTF is not that of the radial noise model"
        )
    if crossfit_means is not None and crossfit_images is None:
        raise ValueError("crossfit_means needs crossfit_images")
    if crossfit_images is not None:
        if fit_datasets is not None:
            raise ValueError("cross-fitting fits the half-sets itself; fit_datasets cannot be given with it")
        # The fits without a half-set repeat this one: same start, same options.
        fit_arguments = dict(
            EM_iter=EM_iter,
            disc_type_mean=disc_type_mean,
            disc_type=disc_type,
            disc_type_u=disc_type_u,
            recompute_ll=recompute_ll,
            volume_mask=volume_mask,
            dilated_volume_mask=dilated_volume_mask,
            pcg_maxiter=pcg_maxiter,
            contrast_mode=contrast_mode,
            contrast_grid=contrast_grid,
            contrast_weights=contrast_weights,
            contrast_mean=contrast_mean,
            contrast_variance=contrast_variance,
            gpu_memory_to_use=gpu_memory_to_use,
            masks=masks,
            pc_mask_assignment=pc_mask_assignment,
            loading_uncertainty=loading_uncertainty,
            pc_prior=pc_prior,
            pc_prior_start=pc_prior_start,
            pc_prior_update=pc_prior_update,
            tilt_latent=tilt_latent,
            contrast_scales=contrast_scales,
        )
        if projcov_every > 0 or refitb_every > 0:
            raise ValueError("cross-fitting cannot be combined with the projected-covariance or RefitB refinements")
        if update_noise:
            raise ValueError("cross-fitting cannot be combined with the noise update")
        crossfit_images = np.unique(np.asarray(crossfit_images, dtype=np.int64))
        folds = _crossfit_folds(experiment_dataset, crossfit_folds)
        if crossfit_means is not None and len(crossfit_means) != len(folds):
            raise ValueError(f"crossfit_means has {len(crossfit_means)} means for {len(folds)} folds")
        per_fold = [np.intersect1d(np.concatenate(fold), crossfit_images) for fold in folds]
        if min(indices.size for indices in per_fold) == 0:
            raise ValueError(
                f"cross-fitting needs images of {'both half-sets' if len(folds) == 2 else 'every fold'} "
                "to fit the latent covariance"
            )
        covariance_datasets = [_dataset_of_images(experiment_dataset, indices) for indices in per_fold]
    halfset_datasets = _materialize_halfsets(experiment_dataset) if fit_datasets is None else list(fit_datasets)
    if statistics_means is not None and len(statistics_means) != len(halfset_datasets):
        raise ValueError(
            f"statistics_means has {len(statistics_means)} means for {len(halfset_datasets)} fitted datasets"
        )
    if volume_mask is None:
        volume_mask = np.ones(experiment_dataset.volume_shape)
    if dilated_volume_mask is None:
        dilated_volume_mask = volume_mask
    basis_size = W_initial.shape[-1]
    volume_shape = experiment_dataset.volume_shape

    if projcov_every > 0:
        # Lazy import to avoid pulling heterogeneity into the cold path.
        from recovar.heterogeneity import principal_components

    if contrast_grid is None:
        contrast_grid = np.ones([1])
    # Default PC-to-mask assignment: split PCs evenly across masks
    if masks is not None and pc_mask_assignment is None:
        n_masks = len(masks)
        pc_mask_assignment = np.array([k % n_masks for k in range(basis_size)], dtype=np.int32)
    if pc_mask_assignment is not None and (projcov_every > 0 or refitb_every > 0):
        # Both refinements re-orthonormalize all components jointly and replace W by a rotated
        # basis, so a column no longer belongs to the mask it was assigned to.
        raise ValueError("PPCA projected-covariance and RefitB refinements do not support a multi-mask fit")
    # Larger batches amortize per-batch overhead (kernel launches, backprojection).
    # 200 is optimal for 256³/20 PCs on 80 GB GPU (~37 GB peak, 4.6 ms/img); smaller GPUs take
    # smaller batches (_em_batch_size).
    batch_size = _em_batch_size(volume_shape, basis_size, gpu_memory_to_use)
    W = W_initial

    # Keep the raw Fourier mean here. EM_step/EM_step_half precompute cubic
    # spline coefficients once per step, outside the per-batch loops.
    mean_estimate_raw = mean_estimate

    # PCG warmstart state
    _W_prev_real = None

    # Initialize table for collecting iteration data
    iteration_data = []
    posterior_info = None

    # Print table header
    print("\n" + "=" * 140)
    print("EM ALGORITHM CONVERGENCE TABLE")
    print("=" * 140)
    header = f"{'Iter':>4} | {'Neg_LL_Total':>12} | {'Neg_LL_Data':>12} | {'Neg_LL_Prior':>12} | {'Neg_Marg_LL':>12} | {'Exp_ZS_Mean':>12} | {'Exp_ZS_Var':>12}"
    if update_noise:
        header += f" | {'Noise_Mean':>10}"
    print(header)
    print("-" * len(header))

    vs = volume_shape
    half_vs = ftu.volume_shape_to_half_volume_shape(vs)

    loading_cov_shell = None
    pc_prior_shells = None
    pc_prior_floor = None
    # The prior the fit starts from: the fits without a fold of the cross-fit start from it too, and
    # switch to the per-component prior learned here at the same iteration (pc_prior="fixed").
    W_prior_initial = W_prior
    # Support fraction of each component, as in the M-step's posterior covariance of the loadings.
    pc_support_fraction = _support_fraction_per_component(volume_mask, masks, pc_mask_assignment, basis_size)
    for iter_i in range(EM_iter):
        # Contrast warmup: skip contrast for first few iters when random W
        # makes H >> I and causes contrast to collapse to the grid boundary.
        contrast_warmup = 3
        _contrast_mode = contrast_mode if iter_i >= contrast_warmup else "none"

        _step_extras = {}
        (
            W,
            expected_zs,
            second_moment_zs,
            expected_zs_mean,
            expected_zs_var,
            neg_ll_total,
            neg_ll_data,
            neg_ll_prior,
            mean_c,
            neg_marginal_ll,
            _residual_power_sum,
            _n_images_total,
        ) = EM_step_half(
            halfset_datasets,
            mean_estimate,
            W,
            batch_size,
            W_prior,
            disc_type_mean=disc_type_mean,
            disc_type=disc_type,
            recompute_ll=recompute_ll,
            mean_estimate_raw=mean_estimate_raw,
            volume_mask=volume_mask,
            pcg_maxiter=pcg_maxiter,
            W_prev_real=_W_prev_real if iter_i > 0 else None,
            contrast_mode=_contrast_mode,
            contrast_grid=jnp.array(contrast_grid) if contrast_grid is not None else None,
            contrast_weights=jnp.array(contrast_weights) if contrast_weights is not None else None,
            eigenvalues=None,  # Λ=I (z~N(0,I), W absorbs scale)
            contrast_mean=contrast_mean,
            contrast_variance=contrast_variance,
            return_mean_c=True,
            masks=masks,
            pc_mask_assignment=pc_mask_assignment,
            loading_cov_shell=loading_cov_shell,
            extras_out=_step_extras if loading_uncertainty else None,
            tilt_latent=tilt_latent,
            contrast_scales=contrast_scales,
            statistics_means=statistics_means,
        )
        posterior_info = {"mean_c": np.asarray(mean_c, dtype=np.float32)}
        if loading_uncertainty:
            loading_cov_shell = _step_extras["loading_cov_shell"]
            if not bool(jnp.all(jnp.isfinite(loading_cov_shell))):
                raise ValueError("non-finite posterior covariance of the loadings")
            if pc_prior == "ml" and iter_i >= pc_prior_start:
                # Type-II maximum likelihood of one prior variance per component and shell; the next
                # M-step uses it (docs/math/ppca_loading_uncertainty.md).
                if pc_prior_floor is None:
                    pc_prior_floor = _prior_shell_floor(W_prior, vs, loading_cov_shell.shape[0], 1e-6)
                W_prior, pc_prior_shells = _per_component_shell_prior(
                    W,
                    loading_cov_shell,
                    vs,
                    pc_prior_floor,
                    pc_support_fraction,
                    prior_fraction=_step_extras["loading_prior_fraction"] if pc_prior_update == "mackay" else None,
                )
                logger.info(
                    "  iter %d: per-component prior, variance at shell 10 / last shell of each component: %s",
                    iter_i,
                    " ".join(
                        f"{a:.1e}/{b:.1e}"
                        for a, b in zip(
                            pc_prior_shells[:, min(10, pc_prior_shells.shape[1] - 1)], pc_prior_shells[:, -1]
                        )
                    ),
                )
            elif pc_prior == "fixed" and iter_i >= pc_prior_start:
                W_prior = pc_prior_fixed

        # ── Contrast renormalization ──────────────────────────────────────
        # W and c are not jointly identifiable: if E[c] drifts to c_bar,
        # the M-step compensates by shrinking W by ~1/c_bar. This positive
        # feedback loop inflates contrast estimates and deflates eigenvalues.
        # Fix: after each M-step, absorb the mean contrast into W so that
        # the next E-step sees the correctly-scaled model and E[c] ≈ 1.
        if _contrast_mode != "none" and loading_uncertainty:
            # M-step of the contrast prior N(1, s2): s2 = mean E[(c - 1)^2 | y].
            c_bar = float(np.mean(mean_c))
            contrast_mean = 1.0
            contrast_variance = max(float(np.mean(_step_extras["second_moment_c"])) - 2.0 * c_bar + 1.0, 1e-4)
            logger.info("  iter %d: E[c]=%.4f, contrast prior std set to %.4f", iter_i, c_bar, contrast_variance**0.5)
        elif _contrast_mode != "none":
            c_bar = float(np.mean(mean_c))
            if abs(c_bar - 1.0) > 1e-3:
                W = W * c_bar
                logger.info("  iter %d: E[c]=%.4f, rescaled W by c_bar to enforce identifiability", iter_i, c_bar)

        # ── Noise update ──────────────────────────────────────────────────
        # Update radial noise from the c=1 whitened residual power spectrum.
        # new_σ²(k) = EMA(σ²_old(k) * <|r_w|²>_k, σ²_old(k))
        if update_noise and _residual_power_sum is not None and _n_images_total > 0:
            _update_noise_from_residuals(
                halfset_datasets,
                _residual_power_sum,
                _n_images_total,
                experiment_dataset.image_shape,
                noise_update_ema,
                iter_i,
            )

        # The K-internalised PCG hard solver inside EM_step_half returns W
        # in half-Fourier shape, already mask-zeroed and K-deconvolved. No
        # post-step mask projection or gridding correction needed.
        # Cache the real-space form for next iter's CG warmstart.
        W_real_for_warmstart = ftu.get_idft3_real(W.T.reshape(basis_size, *half_vs), vs)
        _W_prev_real = np.asarray(W_real_for_warmstart.reshape(basis_size, -1).T)

        # ── Optional projected-covariance refinement of the spectrum ────────
        # Every Nth iter (starting from projcov_start) we orthonormalise W → U,
        # run pca_by_projected_covariance to get a calibrated spectrum in
        # span(U), and rebake the calibration directly into W as
        # ``W ← U_refined · √projcov_s``. The next E-step then uses this
        # calibrated W and runs unconstrained.
        if projcov_every > 0 and iter_i >= projcov_start and (iter_i - projcov_start) % projcov_every == 0:
            U_real, s_em, _ = _orthonormalize_W_to_basis(W, vs)
            q_loc = U_real.shape[0]
            vol_size = int(np.prod(vs))
            basis_fourier = np.asarray(ftu.get_dft3(U_real)).reshape(q_loc, vol_size).T.astype(np.complex64)
            refined_u, projcov_s = principal_components.pca_by_projected_covariance(
                experiment_dataset,
                basis_fourier,
                mean_estimate_raw,
                dilated_volume_mask,
                disc_type=disc_type,
                disc_type_u=disc_type_u,
                gpu_memory_to_use=gpu_memory_to_use,
                use_mask=True,
                n_pcs_to_compute=q_loc,
            )
            logger.info(
                "  iter %d projcov: s_em=[%.2e,%.2e,..] s_pc=[%.2e,%.2e,..]",
                iter_i + 1,
                float(s_em[0]),
                float(s_em[1]) if len(s_em) > 1 else 0.0,
                float(projcov_s[0]),
                float(projcov_s[1]) if len(projcov_s) > 1 else 0.0,
            )
            # Bake the calibrated spectrum into W (W^T W = diag(projcov_s)),
            # then convert back to half-Fourier for the next E-step.
            W_full = (refined_u * np.sqrt(projcov_s)[None, :]).astype(np.complex64)

            # ── Self-check: rebake fixed point of pca_by_projected_covariance ──
            # If the rebake is consistent, re-running projcov on the
            # scale-carrying W as the "basis" should return eigenvalues ≈ 1
            # (the calibration is a fixed point of the projcov operator).
            # Anything noticeably different from 1 means the projcov pipeline
            # is doing something we don't account for in the rebake math.
            # ⚠ Run-by-default sanity gate — delete once we trust it.
            _, projcov_s_check = principal_components.pca_by_projected_covariance(
                experiment_dataset,
                W_full,
                mean_estimate_raw,
                dilated_volume_mask,
                disc_type=disc_type,
                disc_type_u=disc_type_u,
                gpu_memory_to_use=gpu_memory_to_use,
                use_mask=True,
                n_pcs_to_compute=q_loc,
            )
            logger.info(
                "  iter %d projcov self-check (should be ~1): s_check[:5]=[%s]",
                iter_i + 1,
                ", ".join(f"{float(x):.3f}" for x in projcov_s_check[:5]),
            )

            W_full_grid = W_full.T.reshape(q_loc, *vs)
            W_half_grid = ftu.full_volume_to_half_volume(W_full_grid, vs)
            W = jnp.array(np.asarray(W_half_grid).reshape(q_loc, -1).T)

        # ── Optional RefitB: refit the latent covariance B by EM ────────────
        # Every Nth iter (starting from refitb_start) we orthonormalise W → U,
        # compute per-image (G_i, h_i) in span(U), run a few inner-EM steps to
        # fit B = (1/n) Σ T_i (optionally inverse-Wishart-regularised), then
        # rebake the calibration into W as
        #     W ← (U @ R) · √eigvals(B)
        # where R diagonalises B. This puts the spectrum on a per-image
        # posterior-moment basis instead of a projected-data-covariance basis.
        if refitb_every > 0 and iter_i >= refitb_start and (iter_i - refitb_start) % refitb_every == 0:
            U_real, s_em_rb, Vt_rb = _orthonormalize_W_to_basis(W, vs)
            q_rb = U_real.shape[0]
            vol_size = int(np.prod(vs))
            voxel_size = float(getattr(experiment_dataset, "voxel_size", 1.0))

            G_all, h_all = _refitb_compute_Gi_hi_from_U_real(
                experiment_dataset,
                mean_estimate_raw,
                np.asarray(U_real),
                vs,
                voxel_size,
                batch_size=batch_size,
                disc_type=disc_type,
                disc_type_mean=disc_type_mean,
            )

            B_init = np.diag(s_em_rb.astype(np.float64))
            B_refit = _refitb_em_steps(
                G_all,
                h_all,
                B_init,
                n_inner_iters=refitb_inner_iters,
                kappa=refitb_kappa,
                B_prior=B_init if refitb_kappa > 0 else None,
            )

            eigvals_refit, R_refit = np.linalg.eigh(B_refit)
            order = np.argsort(eigvals_refit)[::-1]
            eigvals_refit = eigvals_refit[order]
            R_refit = R_refit[:, order]
            refit_s = eigvals_refit.astype(np.float32)

            logger.info(
                "  iter %d refitb: s_em=[%.2e,%.2e,..] s_refit=[%.2e,%.2e,..]",
                iter_i + 1,
                float(s_em_rb[0]),
                float(s_em_rb[1]) if len(s_em_rb) > 1 else 0.0,
                float(refit_s[0]),
                float(refit_s[1]) if len(refit_s) > 1 else 0.0,
            )

            # W ← (U @ R) · √refit_s, then back to half-Fourier.
            U_rotated_real = np.einsum("kxyz,kj->jxyz", np.asarray(U_real), R_refit.astype(np.float32))
            U_rotated_full_F = np.asarray(ftu.get_dft3(U_rotated_real)).reshape(q_rb, vol_size).T
            W_full_rb = (U_rotated_full_F * np.sqrt(np.maximum(refit_s, 0.0))[None, :]).astype(np.complex64)
            W_full_rb_grid = W_full_rb.T.reshape(q_rb, *vs)
            W_half_rb_grid = ftu.full_volume_to_half_volume(W_full_rb_grid, vs)
            W = jnp.array(np.asarray(W_half_rb_grid).reshape(q_rb, -1).T)
            # The posteriors of this iteration are in the coordinates of the loadings before the refit.
            # Express them in those of the refitted loadings, so that W z is unchanged.
            expected_zs, second_moment_zs = _rotate_posteriors_to_basis(
                expected_zs, second_moment_zs, _refitb_coordinate_change(s_em_rb, Vt_rb, R_refit, refit_s)
            )

        # Recompute LL with the FINAL W (after mask + gridding) for fair comparison
        if recompute_ll:
            _hv = int(np.prod(ftu.volume_shape_to_half_volume_shape(vs)))
            _tsz = _tri_size(basis_size)
            ll_sum_r = jnp.array(0.0, dtype=jnp.complex64)
            mean_for_slicing = _prepare_mean_estimate_for_slicing(
                mean_estimate,
                mean_estimate_raw,
                volume_shape,
                disc_type_mean,
            )
            for _ds in halfset_datasets:
                for _bh, _cp, _rm, _tr, _bi in _iter_processed_batches_half(_ds, batch_size):
                    _nvh = _image_noise_variance(_ds, _bi, _cp)
                    _, _, _, _, _llb, _, _, _, _, _ = E_M_step_batch_half(
                        _bh,
                        jnp.zeros((_hv, _tsz), dtype=jnp.float32),
                        jnp.zeros((_hv, basis_size), dtype=jnp.complex64),
                        mean_for_slicing,
                        W,
                        _cp,
                        _rm,
                        _tr,
                        _ds.image_shape,
                        _ds.volume_shape,
                        _ds.grid_size,
                        _ds.voxel_size,
                        _nvh,
                        _image_ctf_evaluator(_ds),
                        compute_ll=True,
                        disc_type_mean=disc_type_mean,
                        disc_type=disc_type,
                        compute_stats=False,
                    )
                    ll_sum_r += _llb
            _Wph = ftu.full_volume_to_half_volume(W_prior.T, vs).T if W_prior.shape[0] != W.shape[0] else W_prior
            neg_ll_data = float(-ll_sum_r.real)
            neg_ll_prior = float(jnp.linalg.norm(W / jnp.sqrt(_Wph + 1e-16)) ** 2)
            neg_ll_total = neg_ll_data + neg_ll_prior

        logger.info(f"Done with EM step {iter_i}")

        # Collect iteration data
        C_z = compute_Cz_from_second_moments(second_moment_zs)
        N_z = expected_zs.shape[0]
        E_mean_outer = (
            (expected_zs.T @ np.conj(expected_zs)).real / N_z
            if expected_zs.dtype in (np.complex64, np.complex128)
            else (expected_zs.T @ expected_zs) / N_z
        )
        E_mean_outer = np.asarray(E_mean_outer)
        q = W.shape[1]
        I_q = jnp.eye(q, dtype=W.dtype)
        _mean_c_bar = float(np.mean(mean_c)) if _contrast_mode != "none" else 1.0
        iter_info = {
            "Iteration": iter_i,
            "Neg_LL_Total": float(neg_ll_total),
            "Neg_LL_Data": float(neg_ll_data),
            "Neg_LL_Prior": float(neg_ll_prior),
            "Expected_ZS_Mean": float(np.mean(expected_zs_mean)),
            "Expected_ZS_Var": float(np.mean(expected_zs_var)),
            "W_norm": float(jnp.linalg.norm(W)),
            "trace_Cz": float(jnp.trace(C_z)),
            "constraint_violation": float(jnp.linalg.norm(C_z - I_q)),
            "trace_E_mean_outer": float(np.trace(E_mean_outer)),
            "norm_E_mean_outer_minus_I": float(np.linalg.norm(E_mean_outer - np.eye(q))),
            "mean_c_bar": _mean_c_bar,
            "std_c": float(np.std(mean_c)) if _contrast_mode != "none" else 0.0,
            "contrast_prior_std": float(contrast_variance**0.5) if np.isfinite(contrast_variance) else float("inf"),
        }
        iteration_data.append(iter_info)

        marg_str = f"{neg_marginal_ll:12.6e}" if neg_marginal_ll is not None else f"{'N/A':>12}"
        row = f"{iter_i:>4} | {neg_ll_total:12.6e} | {neg_ll_data:12.6e} | {neg_ll_prior:12.6e} | {marg_str} | {np.mean(expected_zs_mean):12.6e} | {np.mean(expected_zs_var):12.6e}"
        if update_noise:
            _noise_mean = float(np.mean(np.asarray(experiment_dataset.noise.get_average_radial_noise())))
            row += f" | {_noise_mean:10.6f}"
        print(row)

    # Print final summary
    print("=" * 130)
    print("EM ALGORITHM COMPLETED")
    print("=" * 130)

    if covariance_datasets is not None:
        # The mean the images of each fold are compared with: the regularized mean reconstructed
        # without the fold when the caller gives one (crossfit_means in the docstring).
        if crossfit_means is None:
            fold_means_for_slicing = [
                _prepare_mean_estimate_for_slicing(mean_estimate, mean_estimate_raw, volume_shape, disc_type_mean)
            ] * len(folds)
        else:
            fold_means_for_slicing = [
                _prepare_mean_estimate_for_slicing(fold_mean, fold_mean, volume_shape, disc_type_mean)
                for fold_mean in crossfit_means
            ]
        contrast_kwargs = dict(
            contrast_mode=_contrast_mode,
            contrast_grid=jnp.array(contrast_grid) if contrast_grid is not None else None,
            contrast_weights=jnp.array(contrast_weights) if contrast_weights is not None else None,
            contrast_mean=contrast_mean,
            contrast_variance=contrast_variance,
        )
        # Loadings fitted without each fold: the same EM on the other images alone. With two folds
        # these are the two half-sets.
        halfset_images = [
            np.asarray(experiment_dataset.halfset_local_image_indices(k), dtype=np.int64) for k in range(2)
        ]
        # The per-component prior is the one learned above on every image, held fixed
        # (pc_prior="fixed" in the docstring).
        fold_fit_arguments = dict(fit_arguments)
        if pc_prior == "ml":
            fold_fit_arguments.update(pc_prior="fixed", pc_prior_update="em", pc_prior_fixed=W_prior)
        loadings_without_fold = []
        for left_out, fold in enumerate(folds):
            logger.info("cross-fit: fitting the loadings without fold %d of %d", left_out, len(folds))
            # The images a fit keeps are compared with the statistics mean of their half-set.
            if len(folds) == 2:
                other_images = [halfset_datasets[1 - left_out]]
                other_means = None if statistics_means is None else [statistics_means[1 - left_out]]
            else:
                other_images = [
                    _dataset_of_images(experiment_dataset, np.setdiff1d(halfset_images[k], fold[k])) for k in range(2)
                ]
                other_means = statistics_means
            loadings_without_fold.append(
                EM(
                    experiment_dataset,
                    mean_estimate_raw,
                    W_initial,
                    W_prior_initial,
                    fit_datasets=other_images,
                    statistics_means=other_means,
                    **fold_fit_arguments,
                )[2]
            )
            del other_images
        # Latent covariance and contrast prior: fold k of the chosen images under the loadings
        # fitted without fold k.
        W, posterior_loadings, fold_loadings, crossfit_info = _crossfit_latent_model(
            list(zip(covariance_datasets, loadings_without_fold)),
            fold_means_for_slicing,
            W,
            volume_shape,
            batch_size,
            disc_type_mean=disc_type_mean,
            disc_type=disc_type,
            pc_mask_assignment=pc_mask_assignment,
            learn_noise_scale=crossfit_noise_scale,
            **contrast_kwargs,
        )
        if crossfit_info["contrast_variance"] is not None:
            contrast_kwargs.update(contrast_mean=1.0, contrast_variance=crossfit_info["contrast_variance"])
        n_diag_shells = _n_loading_covariance_shells(experiment_dataset.image_shape)
        diag_stats = _component_shell_statistics(list(fold_loadings), volume_shape, n_diag_shells)
        crossfit_info["component_fold_power"] = diag_stats["power"]
        if "fsc" in diag_stats:
            crossfit_info["component_fsc"] = diag_stats["fsc"]
        crossfit_info["component_power"] = _component_shell_statistics([W], volume_shape, n_diag_shells)["power"][0]
        crossfit_info["pc_prior"] = pc_prior
        crossfit_info["pc_prior_update"] = pc_prior_update
        crossfit_info["pc_prior_shells"] = pc_prior_shells
        # Posterior of every image under that model, in the latent coordinates of the returned
        # loadings, each image compared with their projection on the span of the loadings fitted
        # without its fold. The loadings are taken as known here: they do not depend on the
        # image, so averaging over their posterior adds no first-order term
        # (docs/math/ppca_crossfit.md).
        em_order = np.concatenate(halfset_images)
        row_of_image = np.full(int(em_order.max()) + 1, -1, dtype=np.int64)
        row_of_image[em_order] = np.arange(em_order.size)
        fold_of_image = np.full(row_of_image.size, -1, dtype=np.int32)
        parts, rows = [], []
        # Tilt series: also the posterior of every particle, one latent and one contrast shared by
        # its tilt images, the model the latent covariance and contrast prior were fitted with.
        tilt_series = bool(getattr(experiment_dataset, "tilt_series_flag", False))
        if tilt_series:
            particle_of_image = np.full(experiment_dataset.n_images, -1, dtype=np.int64)
            for particle, images in enumerate(experiment_dataset.tilt_particles):
                particle_of_image[np.asarray(images, dtype=np.int64)] = particle
            n_particles = len(experiment_dataset.tilt_particles)
            particle_parts, particle_rows = [], []
        for k, (fold, loadings) in enumerate(zip(folds, posterior_loadings)):
            if len(folds) == 2:
                fold_images, dataset = halfset_images[k], halfset_datasets[k]
            else:
                fold_images = np.sort(np.concatenate(fold))
                dataset = _dataset_of_images(experiment_dataset, fold_images)
            parts.append(
                _latent_posteriors(
                    dataset,
                    fold_means_for_slicing[k],
                    loadings,
                    batch_size,
                    disc_type_mean=disc_type_mean,
                    disc_type=disc_type,
                    loading_cov_shell=None,
                    noise_scale=crossfit_info["noise_scale"],
                    **contrast_kwargs,
                )
            )
            if parts[-1].mean.shape[0] != fold_images.size:
                raise ValueError(
                    f"cross-fit fold {k}: {parts[-1].mean.shape[0]} posteriors for {fold_images.size} images"
                )
            rows.append(row_of_image[fold_images])
            fold_of_image[fold_images] = k
            if tilt_series:
                particle_parts.append(
                    _posteriors_from_statistics(
                        _latent_statistics(
                            dataset,
                            fold_means_for_slicing[k],
                            loadings,
                            batch_size,
                            disc_type_mean=disc_type_mean,
                            disc_type=disc_type,
                        ),
                        noise_scale=crossfit_info["noise_scale"],
                        **contrast_kwargs,
                    )
                )
                particle_rows.append(_particles_of_fold(dataset, fold_images, particle_of_image))
            del dataset
        rows = np.concatenate(rows)

        def in_em_order(name, dtype=None):
            # Row j of the EM's per-image outputs is image j of the half-sets, one after the other.
            values = np.concatenate([np.asarray(getattr(part, name), dtype=dtype) for part in parts], axis=0)
            ordered = np.empty_like(values)
            ordered[rows] = values
            return ordered

        expected_zs = in_em_order("mean")
        second_moment_zs = in_em_order("second_moment")
        crossfit_info.update(n_folds=len(folds), fold_of_image=fold_of_image)
        posterior_info = {
            "mean_c": in_em_order("mean_c", np.float32),
            "likelihood_mean": in_em_order("likelihood_mean"),
            # The likelihood term is reported for the noise of the image alone: the noise scale
            # stands for what the components leave out, part of which is a displacement of each
            # state and not an error of its images (docs/math/ppca_crossfit.md).
            "likelihood_precision": in_em_order("likelihood_precision") * crossfit_info["noise_scale"],
            "crossfit": crossfit_info,
        }
        if tilt_series:
            particle_rows = np.concatenate(particle_rows)
            if not np.array_equal(np.sort(particle_rows), np.arange(n_particles)):
                raise ValueError("the cross-fit folds must hold every particle exactly once")

            def in_particle_order(name, dtype=None):
                values = np.concatenate([np.asarray(getattr(part, name), dtype=dtype) for part in particle_parts])
                ordered = np.empty_like(values)
                ordered[particle_rows] = values
                return ordered

            posterior_info["particles"] = {
                "mean": in_particle_order("mean"),
                "second_moment": in_particle_order("second_moment"),
                "mean_c": in_particle_order("mean_c", np.float32),
                "likelihood_mean": in_particle_order("likelihood_mean"),
                # As for the images: the likelihood precision of the particle's own noise.
                "likelihood_precision": in_particle_order("likelihood_precision") * crossfit_info["noise_scale"],
            }
            logger.info(
                "cross-fit: posteriors of %d particles (latent and contrast shared by the tilt images of a "
                "particle); mean contrast %.4f, std %.4f",
                n_particles,
                float(np.mean(posterior_info["particles"]["mean_c"])),
                float(np.std(posterior_info["particles"]["mean_c"])),
            )
        logger.info(
            "cross-fit: latent covariance from %d images in %d EM steps%s, eigenvalue sum %.3e (fit) -> %.3e; "
            "smallest cosine between the spans of the loadings without a fold and of all images %.3f; "
            "contrast prior std %s; mean contrast %.4f; noise scale of the latent statistic %.3f",
            crossfit_info["n_images"],
            crossfit_info["n_iterations"],
            "" if crossfit_info["converged"] else " (limit reached, not converged)",
            float(np.sum(crossfit_info["s_fit"])),
            float(np.sum(crossfit_info["s_refit"])),
            float(np.min(crossfit_info["subspace_cosines"])),
            "-" if crossfit_info["contrast_variance"] is None else f"{crossfit_info['contrast_variance'] ** 0.5:.4f}",
            float(np.mean(posterior_info["mean_c"])),
            crossfit_info["noise_scale"],
        )

    # W stays in its natural half-Fourier (half_vol, q) shape. For U/S we
    # cannot just SVD W in half-Fourier — that produces a basis that's
    # orthonormal in the rfft-weighted inner product but NOT orthonormal in
    # the full-Fourier (or equivalently real-space) inner product. Downstream
    # consumers (the scorer, the embedding code, the variance volume builder)
    # all assume real-space orthonormality.
    #
    # When multi-mask is active, use per-mask-block SVD to preserve
    # localization: PCs assigned to different masks are never mixed.
    if pc_mask_assignment is not None:
        U_real, S_squared, Vt = _orthonormalize_W_to_basis_multimask(
            W,
            volume_shape,
            pc_mask_assignment,
        )
    else:
        U_real, S_squared, Vt = _orthonormalize_W_to_basis(W, volume_shape)
    expected_zs, second_moment_zs = _rotate_posteriors_to_basis(expected_zs, second_moment_zs, Vt)
    if posterior_info is not None and posterior_info.get("likelihood_mean") is not None:
        # Vt is orthogonal, so a precision rotates like a second moment.
        posterior_info["likelihood_mean"], posterior_info["likelihood_precision"] = _rotate_posteriors_to_basis(
            posterior_info["likelihood_mean"], posterior_info["likelihood_precision"], Vt
        )
    if posterior_info is not None and posterior_info.get("particles") is not None:
        particles = posterior_info["particles"]
        particles["mean"], particles["second_moment"] = _rotate_posteriors_to_basis(
            particles["mean"], particles["second_moment"], Vt
        )
        particles["likelihood_mean"], particles["likelihood_precision"] = _rotate_posteriors_to_basis(
            particles["likelihood_mean"], particles["likelihood_precision"], Vt
        )
    q_out = U_real.shape[0]
    U_half_F = ftu.get_dft3_real(jnp.array(U_real))  # (q, *half_vs)
    U = U_half_F.reshape(q_out, -1).T  # (half_vol, q)
    S = jnp.array(np.sqrt(np.maximum(S_squared, 0.0)).astype(np.float32))

    if return_iteration_data and return_posterior_info:
        return U, S**2, W, expected_zs, second_moment_zs, iteration_data, posterior_info
    if return_iteration_data:
        return U, S**2, W, expected_zs, second_moment_zs, iteration_data
    if return_posterior_info:
        return U, S**2, W, expected_zs, second_moment_zs, posterior_info
    return U, S**2, W, expected_zs, second_moment_zs
