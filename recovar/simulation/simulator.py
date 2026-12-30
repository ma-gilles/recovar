"""Forward-model cryo-EM image simulation from atomic volumes."""

import functools
import logging
import os

import equinox as eqx
import jax
import jax.numpy as jnp
import mrcfile
import numpy as np

import recovar.core.fourier_transform_utils as fourier_transform_utils
import recovar.utils as utils
from recovar import core
from recovar.core.configs import ForwardModelConfig
from recovar.data_io import cryoem_dataset, load_utils
from recovar.reconstruction import noise
from recovar.simulation import solvent_contrast

CONSTANT_CTF = False
logger = logging.getLogger(__name__)

data_path = os.path.join(os.path.dirname(__file__), "..", "assets", "")


# Two generators that load ctf and poses from real datasets
def get_dataset_params(n_images, grid_size, ctf_file, poses_file):
    ctf_params = np.array(load_utils.load_ctf_params(grid_size, ctf_file))

    # Initialize bfactor == 0
    ctf_params = np.concatenate([ctf_params, np.zeros_like(ctf_params[:, 0][..., None])], axis=-1)

    # Initialize constrast == 1
    ctf_params = np.concatenate([ctf_params, np.ones_like(ctf_params[:, 0][..., None])], axis=-1)

    # Ensure tilt-series fields exist (dose, tilt_angle) for compatibility with core.CTFParamIndex
    ctf_params = np.concatenate(
        [ctf_params, np.zeros_like(ctf_params[:, 0][..., None]), np.zeros_like(ctf_params[:, 0][..., None])],
        axis=-1,
    )
    rots, trans, _ = load_utils.load_poses(poses_file, n_images, grid_size, ind=None)
    return ctf_params, np.array(rots), np.array(trans)


def load_first_dataset_params(grid_size):
    n_images = 131899
    ctf_file = os.path.join(data_path, "ctf_10076.pkl")
    poses_file = os.path.join(data_path, "poses_10076.pkl")
    return get_dataset_params(n_images, grid_size, ctf_file, poses_file)


def load_second_dataset_params(grid_size):
    n_images = 327490
    ctf_file = os.path.join(data_path, "ctf_10180.pkl")
    poses_file = os.path.join(data_path, "poses_10180.pkl")
    return get_dataset_params(n_images, grid_size, ctf_file, poses_file)


def set_constant_ctf(ctf_params_data):
    # Set constant CTF
    ctf_params_data[:, 0] = 0
    ctf_params_data[:, 1] = 0
    ctf_params_data[:, 4] = 0.0
    ctf_params_data[:, 5] = -1
    return ctf_params_data


def generate_simulated_params_from_real(n_images, dataset_params_fn, grid_size):

    ctf_params_data, rots_data, trans_data = dataset_params_fn(grid_size)

    # Sample rotations from them:
    ind = np.random.choice(ctf_params_data.shape[0], n_images)
    # Choose random CTFs
    sample_ctf_params = ctf_params_data[ind]

    # Sample rotations independently?
    ind = np.random.choice(ctf_params_data.shape[0], n_images)
    sample_rots = rots_data[ind]

    ind = np.random.choice(ctf_params_data.shape[0], n_images)
    sample_trans = trans_data[ind]

    sample_ctf_params = sample_ctf_params[..., 1:]
    if CONSTANT_CTF:
        sample_ctf_params = set_constant_ctf(sample_ctf_params)
    return sample_ctf_params, sample_rots, sample_trans


def get_params_generator(dataset_params_fn):
    def params_generator(n_images, grid_size):
        return generate_simulated_params_from_real(n_images, dataset_params_fn, grid_size)

    return params_generator


## A uniform pose generator
def random_sampling_scheme(n_images, grid_size, seed=0, uniform=True):

    np.random.seed(seed)
    try:
        dataset_params_fn = load_first_dataset_params
        ctf_params, _, _ = generate_simulated_params_from_real(n_images, dataset_params_fn, grid_size)
    except Exception as e:
        logger.warning("Falling back to synthetic CTF params (could not load dataset params): %s", e)
        ctf_params = np.zeros([n_images, int(core.CTFParamIndex.TILT_ANGLE) + 1], dtype=np.float32)
        ctf_params[:, core.CTFParamIndex.DFU] = 15000.0
        ctf_params[:, core.CTFParamIndex.DFV] = 15000.0
        ctf_params[:, core.CTFParamIndex.DFANG] = 0.0
        ctf_params[:, core.CTFParamIndex.VOLT] = 300.0
        ctf_params[:, core.CTFParamIndex.CS] = 2.7
        ctf_params[:, core.CTFParamIndex.W] = 0.07
        ctf_params[:, core.CTFParamIndex.PHASE_SHIFT] = 0.0
        ctf_params[:, core.CTFParamIndex.BFACTOR] = 0.0
        ctf_params[:, core.CTFParamIndex.CONTRAST] = 1.0
    if uniform:
        rotations = uniform_rotation_sampling(n_images, grid_size, seed=seed)
    else:
        rotations = nonuniform_rotation_sampling(n_images, grid_size, seed=seed)

    translations = np.zeros([n_images, 2])
    return ctf_params, rotations, translations


## A uniform pose generator
def noctf_random_sampling_scheme(n_images, grid_size, seed=0, uniform=True):

    np.random.seed(seed)
    try:
        dataset_params_fn = load_first_dataset_params
        ctf_params, _, _ = generate_simulated_params_from_real(n_images, dataset_params_fn, grid_size)
    except Exception as e:
        logger.warning("Falling back to synthetic CTF params (could not load dataset params): %s", e)
        ctf_params = np.zeros([n_images, int(core.CTFParamIndex.TILT_ANGLE) + 1], dtype=np.float32)

    ctf_params = ctf_params * 0
    ctf_params[:, core.CTFParamIndex.CONTRAST] = 1
    ctf_params[:, core.CTFParamIndex.VOLT] = 300
    ctf_params[:, core.CTFParamIndex.W] = -1
    if uniform:
        rotations = uniform_rotation_sampling(n_images, grid_size, seed=seed)
    else:
        rotations = nonuniform_rotation_sampling(n_images, grid_size, seed=seed)
    translations = np.zeros([n_images, 2])
    return ctf_params, rotations, translations


def uniform_rotation_sampling(n_images, grid_size, seed=0):
    from scipy.spatial.transform import Rotation

    rotations = Rotation.random(n_images, random_state=seed).as_matrix()
    return rotations


def nonuniform_rotation_sampling(n_images, grid_size, seed=0):
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(seed)
    rotation_matrices = []
    for _ in range(n_images):
        y = rng.normal(size=1) * np.pi * 0.02 + np.pi / 2
        x = rng.normal(size=1) * np.pi * 0.1 + np.pi / 2

        random_rot = Rotation.from_euler("xyz", [y[0], x[0], 0])
        rotation_matrices.append(random_rot.as_matrix())

    rotation_matrices = np.array(rotation_matrices)
    return rotation_matrices


## The two main generators
def get_pose_ctf_generator(option):
    if option == "uniform":
        return random_sampling_scheme
    elif option == "noctf":
        return noctf_random_sampling_scheme
    elif option == "dataset1":
        return get_params_generator(load_first_dataset_params)
    elif option == "nonuniform":
        f = lambda x, y=0, z=0: random_sampling_scheme(x, y, z, uniform=False)
        return f
    elif option == "kent":
        return kent_sampling_scheme
    elif isinstance(option, list):

        def kent_with_args(n_images, grid_size, seed=0):
            return kent_sampling_scheme(n_images, grid_size, seed, arguments=option)

        return kent_with_args
    else:
        return get_params_generator(load_second_dataset_params)


def _normalized_vector(vector, *, name):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {vector.shape}")
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError(f"{name} must be nonzero")
    return vector / norm


def _orthogonal_unit_vector(vector):
    vector = _normalized_vector(vector, name="vector")
    ref = np.array([1.0, 0.0, 0.0]) if abs(vector[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    out = ref - vector * float(ref @ vector)
    return out / np.linalg.norm(out)


def _kent_frame(mu, mu0):
    gamma1 = _normalized_vector(mu0, name="mu0")
    mu = _normalized_vector(mu, name="mu")
    gamma2 = mu - gamma1 * float(mu @ gamma1)
    gamma2_norm = np.linalg.norm(gamma2)
    if gamma2_norm == 0:
        gamma2 = _orthogonal_unit_vector(gamma1)
    else:
        gamma2 = gamma2 / gamma2_norm
    gamma3 = np.cross(gamma1, gamma2)
    gamma3 = gamma3 / np.linalg.norm(gamma3)
    return gamma1, gamma2, gamma3


def _sample_kent_points_fallback(n_images, alpha, beta, mu, mu0, rng):
    """Sample Kent-like viewing directions without the optional sphstat package."""
    n_images = int(n_images)
    if n_images < 0:
        raise ValueError("n_images must be nonnegative")
    if n_images == 0:
        return np.empty((0, 3), dtype=float)

    gamma1, gamma2, gamma3 = _kent_frame(mu, mu0)
    envelope_log_density = abs(float(alpha)) + abs(float(beta))
    accepted = []
    accepted_count = 0
    batch_size = max(4096, min(max(4 * n_images, 4096), 262144))
    max_draws = max(100000, 500 * n_images)
    draws = 0

    while accepted_count < n_images and draws < max_draws:
        candidates = rng.normal(size=(batch_size, 3))
        candidates /= np.linalg.norm(candidates, axis=1, keepdims=True)
        coord1 = candidates @ gamma1
        coord2 = candidates @ gamma2
        coord3 = candidates @ gamma3
        log_density = float(alpha) * coord1 + float(beta) * (coord2**2 - coord3**2)
        keep = np.log(rng.random(batch_size)) <= (log_density - envelope_log_density)
        if np.any(keep):
            block = candidates[keep]
            need = n_images - accepted_count
            accepted.append(block[:need])
            accepted_count += min(block.shape[0], need)
        draws += batch_size

    if accepted_count < n_images:
        logger.warning(
            "Kent rejection fallback accepted %d/%d samples after %d draws; filling the tail with tangent-normal samples",
            accepted_count,
            n_images,
            draws,
        )
        need = n_images - accepted_count
        kappa = max(abs(float(alpha)), 1e-6)
        ovalness = min(abs(float(beta)), 0.49 * kappa)
        sigma_major = 1.0 / np.sqrt(max(kappa - 2.0 * ovalness, 1e-3))
        sigma_minor = 1.0 / np.sqrt(max(kappa + 2.0 * ovalness, 1e-3))
        if beta < 0:
            sigma_major, sigma_minor = sigma_minor, sigma_major
        center = gamma1 if alpha >= 0 else -gamma1
        tangent = (
            rng.normal(scale=sigma_major, size=(need, 1)) * gamma2[None, :]
            + rng.normal(scale=sigma_minor, size=(need, 1)) * gamma3[None, :]
        )
        tail = center[None, :] + tangent
        tail /= np.linalg.norm(tail, axis=1, keepdims=True)
        accepted.append(tail)

    return np.concatenate(accepted, axis=0)[:n_images]


def kent_sampling_scheme(n_images, grid_size, seed=0, arguments=None):
    """
    Generate Kent (5-parameter Fisher-Bingham - FB5) distributed data on the unit sphere

    :param numsamp: Number of samples to generate
    :type numsamp: int
    :param kappa: Concentration parameter
    :param beta: Ovalness parameter
    :param mu: Mean vector of Kent distribution
    :type mu: np.array
    :param mu0: Mean vector of the Fisher part
    :type mu0: np.array
    :return: Data dictionary of type 'cart' containing numsamp Kent distributed data
    :rtype: dict
    """

    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    ctf_params, _, _ = generate_simulated_params_from_real(n_images, load_second_dataset_params, grid_size)
    if arguments is not None:
        alpha = float(arguments[0])
        beta = float(arguments[1])
        mu = np.asarray(arguments[2], dtype=float)
        mu0 = np.asarray(arguments[3], dtype=float)
    else:
        alpha = 10
        beta = 5
        mu0 = np.array([0.0, 1.0, 0.0])
        mu = np.array([1.0, 1.0, 0.0])
        mu = mu / np.linalg.norm(mu)

    try:
        import sphstat

        sample = sphstat.distributions.kent(n_images, alpha, beta, mu, mu0)
        unit_vectors = sample["points"]
    except ImportError:
        logger.warning("sphstat is not installed; using internal Kent/Fisher-Bingham fallback sampler")
        unit_vectors = _sample_kent_points_fallback(n_images, alpha, beta, mu, mu0, rng)

    theta = rng.random(n_images) * 2 * np.pi
    rotations = cryo_rotation_batch(unit_vectors, theta)

    translations = np.zeros([n_images, 2])

    return ctf_params, rotations, translations


def cryo_rotation_batch(U, theta):
    """
    Build rotation matrices from viewing directions U and in-plane angles theta.

    Inputs
    ------
    U: array-like, shape (N,3) or (3,)
        Viewing/propagation directions (needn't be unit; will be normalized).
    theta: float or array-like
        In-plane rotation(s) in radians. Can be scalar or shape (N,).

    Returns
    -------
    R: ndarray, shape (N,3,3) or (3,3) if input was a single vector
        Rotation matrices whose columns are [a, b, u], where u is the normalized
        viewing direction and (a,b) is an orthonormal basis of the plane ⟂ u,
        rotated by theta (right-hand rule about +u).
    """
    U = np.asarray(U, dtype=float)
    single = U.ndim == 1
    if single:
        U = U[None, :]
    if U.shape[1] != 3:
        raise ValueError("U must have shape (N,3) or (3,)")

    N = U.shape[0]
    theta = np.asarray(theta, dtype=float)
    if theta.ndim == 0:
        theta = np.full(N, float(theta))
    else:
        theta = np.broadcast_to(theta, (N,))

    # Normalize u
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("All viewing directions must be nonzero.")
    u = U / norms

    # Choose a stable reference per sample: ex unless u ~ collinear with ex, else ey
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    use_ex = np.abs(u[:, 0]) < 0.9  # mask
    ref = np.where(use_ex[:, None], ex, ey)

    # In-plane canonical basis (a0, b0) with right-handed frame (a0, b0, u)
    dot_ru = np.sum(ref * u, axis=1, keepdims=True)
    a0 = ref - dot_ru * u
    a0 /= np.linalg.norm(a0, axis=1, keepdims=True)
    b0 = np.cross(u, a0)

    # Rotate (a0, b0) by theta in the plane orthogonal to u
    c = np.cos(theta)[:, None]
    s = np.sin(theta)[:, None]
    a = c * a0 + s * b0
    b = -s * a0 + c * b0

    R = np.stack([a, b, u], axis=-1)  # columns are a, b, u
    return R[0] if single else R


def generate_contrast_params(n_images, noise_scale_std, contrast_std):
    contrast = 1 + np.random.randn(n_images) * contrast_std
    noise_scale = 1 + np.random.randn(n_images) * noise_scale_std
    return contrast, noise_scale


def generate_volumes_from_mrcs(mrc_names, grid_size_i=None, padding=0):
    # Load multiple MRC volumes and optionally resize them
    Xs_vec = []
    first_vol = True
    idx = 0
    for mrc_name in mrc_names:
        if idx % 100 == 0:
            logger.info("Loading volume %s", idx)
        idx += 1
        data, voxel_size = utils.load_mrc(mrc_name, return_voxel_size=True)
        voxel_size = voxel_size.x
        mrc_grid_size = data.shape[0]

        if grid_size_i is None:
            grid_size = mrc_grid_size
        else:
            grid_size = grid_size_i - padding

        if first_vol:
            first_vol = False
            first_voxel_size = voxel_size
        else:
            assert first_voxel_size == voxel_size

        if mrc_grid_size == grid_size:
            X_padded = fourier_transform_utils.get_dft3(data)
        else:
            # Zero out grid_sizes outside radius
            X = fourier_transform_utils.get_dft3(data)
            # Downsample/Upsample
            if mrc_grid_size > grid_size:
                diff_size = mrc_grid_size - grid_size
                half_diff_size = diff_size // 2
                X = X[half_diff_size:-half_diff_size, half_diff_size:-half_diff_size, half_diff_size:-half_diff_size]
                X = np.array(X)
                X[0, :, :] = 0
                X[:, 0, :] = 0
                X[:, :, 0] = 0
                X = jnp.asarray(X)
            elif mrc_grid_size < grid_size:
                diff_size = grid_size - mrc_grid_size
                half_diff_size = diff_size // 2
                X_new = np.zeros(3 * [grid_size], dtype=X.dtype)
                X_new[
                    half_diff_size:-half_diff_size, half_diff_size:-half_diff_size, half_diff_size:-half_diff_size
                ] = X
                X = jnp.asarray(X_new)

            # Pad in real space.
            X = fourier_transform_utils.get_idft3(X)
            X_padded = np.zeros_like(X, shape=np.array(X.shape) + padding)
            half_pad = padding // 2
            X_padded[
                half_pad : X.shape[0] + half_pad, half_pad : X.shape[1] + half_pad, half_pad : X.shape[2] + half_pad
            ] = X

            # Back to FT space
            X_padded = fourier_transform_utils.get_dft3(X_padded)

        Xs_vec.append(np.array(X_padded.reshape(-1)))
    voxel_size = voxel_size / grid_size * mrc_grid_size
    return np.stack(Xs_vec), voxel_size


def get_noise_model(option, grid_size):
    if option == "white":
        return np.ones(grid_size // 2 - 1)
    elif option == "radial1":
        noise_file = os.path.join(data_path, "noise_10076.pkl")
        if os.path.exists(noise_file):
            return utils.pickle_load(noise_file)
        logger.warning("Noise model file not found (%s); falling back to white noise model.", noise_file)
        return np.ones(grid_size // 2 - 1)


def normalize_particles_relion_style_streaming(
    images, bg_radius_px, chunk_size=1000, dtype_out=np.float32,
):
    """Memory-bounded variant of :func:`normalize_particles_relion_style`.

    Designed to work with mmap'd MRC stacks: processes ``chunk_size``
    particles at a time so the peak memory is

        chunk_size * H * W * 8 bytes (float64 working copy)

    instead of the full ``n_images * H * W * 8`` of the original. The
    normalised pixels are written back into ``images`` in-place, so when
    ``images`` is the ``.data`` attribute of an mmap'd ``mrcfile``, the
    file on disk is updated directly without any auxiliary buffer the
    size of the full stack.

    Parameters mirror :func:`normalize_particles_relion_style`. Returns
    the same ``(images, bg_means, bg_stds)`` triple, except ``images``
    is the in-place mutated input rather than a fresh array.
    """
    images = np.asarray(images)
    if images.ndim != 3:
        raise ValueError(
            f"streaming variant requires (N, H, W) input, got {images.shape}",
        )
    n_images, H, W = images.shape

    if 2 * bg_radius_px > min(H, W):
        raise ValueError(
            f"bg_radius_px={bg_radius_px} is larger than half the image "
            f"dimension ({min(H, W) // 2}); choose a smaller radius.",
        )

    yy, xx = np.indices((H, W))
    cy, cx = H / 2 - 0.5, W / 2 - 0.5
    bg_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) > (bg_radius_px ** 2)
    if bg_mask.sum() == 0:
        raise ValueError(
            f"Background mask is empty (bg_radius_px={bg_radius_px} too large).",
        )

    bg_means = np.empty(n_images, dtype=np.float64)
    bg_stds = np.empty(n_images, dtype=np.float64)

    for start in range(0, n_images, chunk_size):
        end = min(start + chunk_size, n_images)
        # Read chunk into RAM (mmap → ndarray copy via .astype, contiguous).
        chunk = np.asarray(images[start:end]).astype(np.float64, copy=True)
        bg_pixels = chunk[:, bg_mask]
        bg_means_chunk = bg_pixels.mean(axis=1)
        bg_stds_chunk = bg_pixels.std(axis=1)
        bg_means[start:end] = bg_means_chunk
        bg_stds[start:end] = bg_stds_chunk

        bg_stds_safe = np.where(bg_stds_chunk > 1e-10, bg_stds_chunk, 1.0)
        normalized_chunk = (
            (chunk - bg_means_chunk[:, None, None])
            / bg_stds_safe[:, None, None]
        ).astype(dtype_out)
        # Write back to mmap (or in-place into the input array).
        images[start:end] = normalized_chunk

    return images, bg_means, bg_stds


def normalize_particles_relion_style(images, bg_radius_px):
    """Apply RELION's per-particle background normalization to a stack of 2D images.

    Mirrors ``normalise()`` in ``relion/src/image.cpp``: for each particle,
    compute mean and stddev over pixels OUTSIDE the disk of radius ``bg_radius_px``,
    then transform every pixel as ``(pixel - bg_mean) / bg_std``. After
    normalization every particle has background mean ≈ 0 and stddev ≈ 1.

    This is what RELION's ``relion_preprocess --norm`` produces and what
    ``relion_refine`` expects as input. Recovar's simulator does NOT apply this
    by default; pass ``relion_normalize=True`` to ``generate_synthetic_dataset``
    to enable it for RELION-parity benchmarks.

    Parameters
    ----------
    images : ndarray (N, H, W) or (N, H*W) float
        Particle stack in real space.
    bg_radius_px : int
        Radius (in pixels, from image center) of the disk inside which pixels
        are considered "particle"; pixels with ``r > bg_radius_px`` are treated
        as background.

    Returns
    -------
    normalized : same shape as ``images``
        Per-particle-normalized stack.
    bg_means : (N,) ndarray
        Per-particle background means used for the subtraction.
    bg_stds : (N,) ndarray
        Per-particle background standard deviations used for the scaling.
    """
    images = np.asarray(images)
    orig_shape = images.shape
    if images.ndim == 2:  # (N, H*W)
        side = int(round(np.sqrt(images.shape[1])))
        if side * side != images.shape[1]:
            raise ValueError(
                f"Cannot infer square image shape from {images.shape}; "
                f"pass a (N, H, W) array instead."
            )
        H = W = side
        images_2d = images.reshape(-1, H, W)
    elif images.ndim == 3:  # (N, H, W)
        H, W = images.shape[1:]
        images_2d = images
    else:
        raise ValueError(f"Expected 2D or 3D image stack, got shape {orig_shape}")

    if 2 * bg_radius_px > min(H, W):
        raise ValueError(
            f"bg_radius_px={bg_radius_px} is larger than half the image dimension "
            f"({min(H, W) // 2}); choose a smaller radius."
        )

    yy, xx = np.indices((H, W))
    cy, cx = H / 2 - 0.5, W / 2 - 0.5
    bg_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) > (bg_radius_px ** 2)
    if bg_mask.sum() == 0:
        raise ValueError(
            f"Background mask is empty (bg_radius_px={bg_radius_px} too large)."
        )

    images_2d = images_2d.astype(np.float64, copy=False)
    bg_pixels = images_2d[:, bg_mask]  # (N, n_bg)
    bg_means = bg_pixels.mean(axis=1)  # (N,)
    bg_stds = bg_pixels.std(axis=1)    # (N,)

    # Avoid divide-by-zero
    bg_stds_safe = np.where(bg_stds > 1e-10, bg_stds, 1.0)
    normalized = (images_2d - bg_means[:, None, None]) / bg_stds_safe[:, None, None]

    return normalized.reshape(orig_shape).astype(np.float32), bg_means, bg_stds


def _grouped_micrograph_names(n_images, particles_per_micrograph):
    """Micrograph names that ``particles_per_micrograph`` consecutive images share: ``mic000001``, ...

    The zero padding makes the names sort in image order, the order in which RELION draws its random halves.
    """
    return [f"mic{k // particles_per_micrograph + 1:06d}" for k in range(n_images)]


def generate_synthetic_dataset(
    output_folder,
    voxel_size,
    volumes_path_root,
    n_images,
    outlier_file_input=None,
    grid_size=128,
    volume_distribution=None,
    dataset_params_option="dataset1",
    noise_level=1.0,
    noise_model="radial1",
    put_extra_particles=True,
    percent_outliers=0.1,
    volume_radius=0.9,
    trailing_zero_format_in_vol_name=True,
    noise_scale_std=0.3,
    contrast_std=0.3,
    disc_type="linear_interp",
    n_tilts=-1,
    dose_per_tilt=3,
    angle_per_tilt=3,
    image_dtype=np.float16,
    image_offset_n_std=0.0,
    per_particle_contrast=True,
    premultiplied_ctf=False,
    noise_increase_per_tilt=None,
    create_nested_structure=False,
    nested_prefix="Extract/job193",
    percent_tilt_series_outliers=0.0,
    noise_rng_batch_size=None,
    relion_normalize=False,
    relion_bg_radius_px=None,
    streaming_mmap=False,
    streaming_chunk_size=1000,
    atomic_solvent_correction=False,
    solvent_contrast_a=None,
    solvent_contrast_B=None,
    atomic_bfactor=None,
    particles_per_micrograph=None,
):
    """Generate a synthetic cryo-EM particle dataset.

    Parameters
    ----------
    atomic_solvent_correction : bool, default False
        EM-development preset for volumes computed from atomic models without
        solvent or B-factors. Multiplies the clean input volumes' Fourier
        transform by ``(1 - a exp(-B |q|^2 / 4)) exp(-B_atomic |q|^2 / 4)``
        (Henderson-McMullan 2013 solvent contrast, then a B-factor; ``q`` in
        cycles/angstrom at ``voxel_size``) before projection. Never inferred
        from the input files; leave off for experimental or already-corrected
        maps. The filter follows the global ``scale_vol`` normalization, so the
        attenuation is kept at fixed noise. The record stored in
        ``simulation_info["atomic_solvent_correction"]`` makes
        :func:`recovar.simulation.synthetic_dataset.load_ground_truth_volumes`
        apply the same operator. Also applied to the outlier volume.
        ``solvent_contrast.EM_DEVELOPMENT_PRESET`` spells out the keywords. See
        ``docs/math/atomic_solvent_contrast.md``.
    solvent_contrast_a, solvent_contrast_B, atomic_bfactor : float, optional
        Override ``a`` (default 0.8, in [0, 1]), ``B`` (default 2000
        angstrom^2) and ``B_atomic`` (default 100 angstrom^2; 0 disables the
        B-factor term). Only valid with ``atomic_solvent_correction=True``.
    relion_normalize : bool, default False
        If True, apply RELION-style per-particle background normalization
        (mean subtraction + per-particle scale division using pixels outside
        ``relion_bg_radius_px``) to the full image stack AFTER generation,
        and update ``scale_vol`` to track the new global scaling. This makes
        the dataset directly compatible with ``relion_refine_mpi`` without
        needing ``--firstiter_cc``. Off by default; only enable when
        benchmarking against RELION.
    relion_bg_radius_px : int, optional
        Background radius in pixels (used only when ``relion_normalize=True``).
        Defaults to ``round(0.375 * grid_size)`` which matches the RELION GUI
        ``relion_preprocess`` extract job default for a particle that fills
        ~75% of the box.
    streaming_mmap : bool, default False
        If True, pre-allocate the output ``particles.{grid_size}.mrcs`` file
        as an mmap'd MRC stack BEFORE simulation starts. The simulator then
        writes batches directly to disk via the mmap, and the post-processing
        (image offset, RELION normalization) operates on the mmap in chunks.
        Bounds peak memory to ``streaming_chunk_size * H * W * 8`` bytes
        (~2 GB for chunk_size=1000 at box=512) instead of holding the full
        ``n_images * H * W * 4`` stack (~314 GB for 300k @ box 512).

        Required for large datasets (≥100k particles at box ≥256). Forces
        ``image_dtype=float32`` because the on-disk file is the same memory
        as the simulator working buffer (no float16 cast at the end).

        NOTE: incompatible with ``put_extra_particles=True`` and
        ``percent_outliers > 0`` and ``rescale_noise`` (when
        ``relion_normalize=False``) — those code paths build a SECOND
        in-memory stack and add it to the main one, which defeats the
        memory bound. The streaming path raises if these are set.
    streaming_chunk_size : int, default 1000
        Chunk size for the streaming post-processing (RELION normalization
        and image offset). Memory peak per chunk is
        ``chunk_size * H * W * 8 bytes``.
    noise_rng_batch_size : int, optional
        Batch size used only to advance the random-noise stream. When omitted,
        it matches the image processing batch size. Supplying a fixed value
        keeps generated noise independent of GPU-memory-driven processing
        batch changes (issue #148 fix).
    particles_per_micrograph : int, optional
        Number of consecutive particles that share an ``rlnMicrographName`` in
        ``particles.star``; the last micrograph holds the remainder. RELION
        estimates one intensity scale per micrograph and half set. By default
        every particle is its own micrograph, so each scale is fitted to a
        single particle. Only the names change: contrast is still drawn per
        particle. Not available for tilt series, whose scale groups are the
        particles (``rlnGroupName``).
    """
    from recovar.output import output

    if particles_per_micrograph is not None:
        if particles_per_micrograph < 1:
            raise ValueError(f"particles_per_micrograph must be at least 1, got {particles_per_micrograph}")
        if n_tilts > 0:
            raise ValueError("particles_per_micrograph is not available for tilt series (n_tilts > 0)")

    if streaming_mmap:
        if put_extra_particles:
            raise ValueError(
                "streaming_mmap is incompatible with put_extra_particles=True "
                "(extra particles allocate a second full stack).",
            )
        if percent_outliers > 0:
            raise ValueError(
                "streaming_mmap is incompatible with percent_outliers > 0 "
                "(outlier path allocates a second full stack).",
            )
        if not relion_normalize:
            raise ValueError(
                "streaming_mmap currently requires relion_normalize=True "
                "(the rescale_noise probe path with relion_normalize=False "
                "still allocates a full stack and a 10-image probe).",
            )
        if image_offset_n_std != 0.0:
            raise ValueError(
                "streaming_mmap is incompatible with image_offset_n_std != 0 "
                "(the offset step needs the full mean over the stack).",
            )

    solvent_record = solvent_contrast.record_from_options(
        atomic_solvent_correction,
        voxel_size,
        grid_size,
        solvent_contrast_a,
        solvent_contrast_B,
        atomic_bfactor,
        applied_to_outlier_volume=outlier_file_input is not None,
    )

    output.mkdir_safe(output_folder)
    volumes = load_volumes_from_folder(volumes_path_root, grid_size, trailing_zero_format_in_vol_name, normalize=False)
    scale_vol = 1 / np.mean(np.linalg.norm(volumes, axis=(-1)))
    if solvent_record["enabled"]:
        # The loader rebuilds the projector input as T(raw * scale_vol) with the
        # final scale_vol; keep the raw volumes to recompute it the same way.
        raw_volumes = volumes
        volumes = solvent_contrast.apply_record(raw_volumes * scale_vol, solvent_record)
        _warn_on_mrc_voxel_size_mismatch(volumes_path_root, trailing_zero_format_in_vol_name, grid_size, voxel_size)
    else:
        volumes *= scale_vol

    vol_shape = utils.guess_vol_shape_from_vol_size(volumes.shape[-1])
    volume_distribution = (
        np.ones(volumes.shape[0]) / volumes.shape[0] if volume_distribution is None else volume_distribution
    )

    outlier_volume = (
        fourier_transform_utils.get_dft3(utils.load_mrc(outlier_file_input)).reshape(-1)
        if outlier_file_input is not None
        else None
    )
    if outlier_volume is not None and solvent_record["enabled"]:
        outlier_volume = solvent_contrast.apply_record(outlier_volume, solvent_record)

    dataset_param_generator = get_pose_ctf_generator(dataset_params_option)
    noise_variance = get_noise_model(noise_model, grid_size) / 50000 * noise_level

    mrc_file = None
    streaming_particles_path = None
    if streaming_mmap:
        # Pre-allocate the output MRC stack as an mmap'd file. Subsequent
        # calls to ``simulate_data`` will write directly to disk via the
        # mmap and ``normalize_particles_relion_style_streaming`` will read
        # / write back in fixed-size chunks. The on-disk dtype is float32
        # (no float16 cast at the end) so the same memory page acts as
        # both the simulator working buffer and the final output.
        streaming_particles_path = output_folder + f"/particles.{grid_size}.mrcs"
        if image_dtype != np.float32:
            logger.info(
                "streaming_mmap: forcing image_dtype to float32 (was %s); "
                "the on-disk file is the simulator working buffer.",
                image_dtype,
            )
            image_dtype = np.float32
        logger.info(
            "streaming_mmap: pre-allocating %s as %dx%dx%d float32 (~%.1f GB)",
            streaming_particles_path, n_images, grid_size, grid_size,
            n_images * grid_size * grid_size * 4 / 1024**3,
        )
        mrc_file = mrcfile.new_mmap(
            streaming_particles_path,
            shape=(n_images, grid_size, grid_size),
            mrc_mode=2,  # float32
            overwrite=True,
        )
        mrc_file.voxel_size = voxel_size

    # When relion_normalize is on, we skip the probe-based pre-rescale
    # (the scale will come from the per-particle bg statistics of the FULL
    # generated stack instead). When off, behavior is unchanged.
    rescale_noise = not relion_normalize
    if rescale_noise:
        # Dont use premultiplied_ctf for
        main_image_stack, ctf_params, rots, trans, simulation_info, voxel_size, _ = generate_simulated_dataset(
            volumes,
            voxel_size,
            volume_distribution,
            10,
            noise_variance,
            noise_scale_std,
            contrast_std,
            put_extra_particles,
            percent_outliers=percent_outliers,
            dataset_param_generator=dataset_param_generator,
            volume_radius=volume_radius,
            outlier_volume=outlier_volume,
            disc_type=disc_type,
            mrc_file=mrc_file,
            image_offset_n_std=image_offset_n_std,
            per_particle_contrast=per_particle_contrast,
            premultiplied_ctf=False,
            noise_rng_batch_size=noise_rng_batch_size,
        )
        norm_image_square = np.mean(main_image_stack**2)
        norm_image = norm_image_square

        noise_variance = noise_variance / (norm_image)
        scale_vol = scale_vol / np.sqrt(norm_image)
        if solvent_record["enabled"]:
            volumes = solvent_contrast.apply_record(raw_volumes * scale_vol, solvent_record)
        else:
            volumes = volumes / np.sqrt(norm_image)

    main_image_stack, ctf_params, rots, trans, simulation_info, voxel_size, tilt_groups = generate_simulated_dataset(
        volumes,
        voxel_size,
        volume_distribution,
        n_images,
        noise_variance,
        noise_scale_std,
        contrast_std,
        put_extra_particles,
        percent_outliers=percent_outliers,
        dataset_param_generator=dataset_param_generator,
        volume_radius=volume_radius,
        outlier_volume=outlier_volume,
        disc_type=disc_type,
        mrc_file=mrc_file,
        n_tilts=n_tilts,
        dose_per_tilt=dose_per_tilt,
        angle_per_tilt=angle_per_tilt,
        image_offset_n_std=image_offset_n_std,
        per_particle_contrast=per_particle_contrast,
        premultiplied_ctf=premultiplied_ctf,
        noise_increase_per_tilt=noise_increase_per_tilt,
        percent_tilt_series_outliers=percent_tilt_series_outliers,
        noise_rng_batch_size=noise_rng_batch_size,
    )

    if relion_normalize:
        # Apply RELION-style per-particle background normalization to the
        # full stack, then derive a single global vol scale from the
        # per-particle inverse stds (so the GT volume can be loaded at the
        # same scale via load_heterogeneous_reconstruction).
        bg_radius_px = (
            relion_bg_radius_px
            if relion_bg_radius_px is not None
            else int(round(0.375 * grid_size))
        )
        logger.info(
            "RELION-style normalization: per-particle bg subtract+scale "
            "with bg_radius_px=%d (streaming=%s, chunk_size=%d)",
            bg_radius_px, streaming_mmap, streaming_chunk_size,
        )
        if streaming_mmap:
            # Operate on the mmap'd MRC data in fixed-size chunks. Memory
            # peak: ~chunk_size * grid_size² * 8 bytes (float64 working
            # copy). For chunk_size=1000 at box=512 that's ~2 GB.
            main_image_stack, bg_means, bg_stds = normalize_particles_relion_style_streaming(
                main_image_stack, bg_radius_px, chunk_size=streaming_chunk_size,
                dtype_out=np.float32,
            )
        else:
            main_image_stack, bg_means, bg_stds = normalize_particles_relion_style(
                main_image_stack, bg_radius_px,
            )
        mean_inv_std = float(np.mean(1.0 / np.maximum(bg_stds, 1e-10)))
        logger.info(
            "Per-particle bg stats: mean(bg_mean)=%.4e, std(bg_mean)=%.4e, "
            "mean(bg_std)=%.4e, std(bg_std)=%.4e, mean(1/bg_std)=%.4e",
            bg_means.mean(), bg_means.std(), bg_stds.mean(), bg_stds.std(),
            mean_inv_std,
        )
        # Track the cumulative volume scale and rescale noise_variance for
        # downstream consumers (recovar's refine init reads noise_variance
        # from simulation_info and uses it as the iter-0 sigma2_noise).
        scale_vol = scale_vol * mean_inv_std
        noise_variance = noise_variance * (mean_inv_std ** 2)
        # Record the per-particle stats so we can audit / re-derive later.
        simulation_info["relion_normalize"] = True
        simulation_info["relion_bg_radius_px"] = bg_radius_px
        simulation_info["relion_bg_mean_mean"] = float(bg_means.mean())
        simulation_info["relion_bg_mean_std"] = float(bg_means.std())
        simulation_info["relion_bg_std_mean"] = float(bg_stds.mean())
        simulation_info["relion_bg_std_std"] = float(bg_stds.std())
        simulation_info["relion_mean_inv_bg_std"] = mean_inv_std

    # Add additional simulation parameters that weren't set in generate_simulated_dataset
    additional_params = {
        # Volume parameters
        "volumes_path_root": volumes_path_root,
        "trailing_zero_format_in_vol_name": trailing_zero_format_in_vol_name,
        "scale_vol": scale_vol,
        # Dataset parameters
        "grid_size": grid_size,
        "dataset_params_option": dataset_params_option,
        "outlier_file_input": outlier_file_input,
        "particles_per_micrograph": particles_per_micrograph,
        # Noise parameters
        "noise_model": noise_model,
        "noise_level": noise_level,
        solvent_contrast.METADATA_KEY: solvent_record,
    }
    simulation_info.update(additional_params)

    # Save outputs
    particles_file = output_folder + f"/particles.{grid_size}.mrcs"

    if streaming_mmap:
        if mrc_file is not None:
            if hasattr(mrc_file, "flush"):
                mrc_file.flush()
        if hasattr(main_image_stack, "flush"):
            main_image_stack.flush()
    else:
        utils.write_mrc_stack(particles_file, main_image_stack, voxel_size=voxel_size, dtype=image_dtype)
    poses = (rots.astype(np.float32), trans.astype(np.float32))
    utils.pickle_dump(poses, output_folder + "/poses.pkl")
    save_ctf_params(output_folder, grid_size, ctf_params, voxel_size)
    utils.pickle_dump(simulation_info, output_folder + "/simulation_info.pkl")

    # Create nested structure if requested
    if create_nested_structure:
        # Create nested directories
        nested_dir = os.path.join(output_folder, nested_prefix)
        output.mkdir_safe(nested_dir)

        # Move files to nested directory
        nested_particles_file = os.path.join(nested_dir, f"particles.{grid_size}.mrcs")
        os.rename(particles_file, nested_particles_file)

        # For star file, use relative path from star file location to mrcs file
        # The star file will be in output_folder, and the mrcs file will be in nested_dir
        star_particles_file = f"{nested_prefix}/particles.{grid_size}.mrcs"
    else:
        # For non-nested structure, use just the filename since star file and mrcs are in same directory
        star_particles_file = f"particles.{grid_size}.mrcs"

    utils.write_starfile(
        ctf_params,
        rots.astype(np.float32),
        trans.astype(np.float32),
        voxel_size,
        grid_size,
        star_particles_file,
        output_folder + "/particles.star",
        halfset_indices=None,
        tilt_groups=tilt_groups,
        micrograph_names=(
            None if particles_per_micrograph is None else _grouped_micrograph_names(n_images, particles_per_micrograph)
        ),
    )

    return main_image_stack, simulation_info


def _volume_files_in_folder(volumes_path_root, trailing_zero_format_in_vol_name):
    if trailing_zero_format_in_vol_name:

        def make_file(k):
            return volumes_path_root + format(k, "04d") + ".mrc"
    else:

        def make_file(k):
            return volumes_path_root + f"{k}.mrc"

    idx = 0
    files = []
    while os.path.isfile(make_file(idx)):
        files.append(make_file(idx))
        idx += 1
    if len(files) == 0:
        raise ValueError(
            f"No volume files found in {volumes_path_root}. Volumes should be in the format {volumes_path_root}0000.mrc, {volumes_path_root}0001.mrc, etc."
        )
    return files


def _warn_on_mrc_voxel_size_mismatch(volumes_path_root, trailing_zero_format_in_vol_name, grid_size, voxel_size):
    # The solvent filter is evaluated at the simulation voxel size; flag input
    # headers that imply a different physical scale after resampling.
    first_file = _volume_files_in_folder(volumes_path_root, trailing_zero_format_in_vol_name)[0]
    with mrcfile.open(first_file, header_only=True, permissive=True) as mrc:
        header_voxel_size = float(mrc.voxel_size.x)
        mrc_grid_size = int(mrc.header.nx)
    if header_voxel_size <= 0:
        return
    implied_voxel_size = header_voxel_size * mrc_grid_size / grid_size
    if abs(implied_voxel_size - voxel_size) > 0.01 * voxel_size:
        logger.warning(
            "Atomic volume transform uses voxel_size=%.4g A, but %s implies %.4g A at grid_size %d.",
            voxel_size,
            first_file,
            implied_voxel_size,
            grid_size,
        )


def load_volumes_from_folder(volumes_path_root, grid_size, trailing_zero_format_in_vol_name=False, normalize=True):
    files = _volume_files_in_folder(volumes_path_root, trailing_zero_format_in_vol_name)
    volumes, voxel_size = generate_volumes_from_mrcs(files, grid_size, padding=0)
    if normalize:
        volumes /= np.mean(np.linalg.norm(volumes, axis=(-1)))
    return volumes


def generate_simulated_dataset(
    volumes,
    voxel_size,
    volume_distribution,
    n_images,
    noise_variance,
    noise_scale_std,
    contrast_std,
    put_extra_particles,
    percent_outliers=0.0,
    dataset_param_generator=None,
    volume_radius=0.95,
    outlier_volume=None,
    disc_type="linear_interp",
    mrc_file=None,
    n_tilts=-1,
    dose_per_tilt=None,
    angle_per_tilt=None,
    voltage=100,
    image_offset_n_std=0.0,
    per_particle_contrast=True,
    premultiplied_ctf=False,
    noise_increase_per_tilt=None,
    percent_tilt_series_outliers=0.0,
    noise_rng_batch_size=None,
):

    volume_shape = utils.guess_vol_shape_from_vol_size(volumes[0].size)
    grid_size = volume_shape[0]

    ctf_params, rots, trans = dataset_param_generator(n_images, grid_size)

    if "ewald" in disc_type:
        phase_shift = np.arcsin(ctf_params[:, core.CTFParamIndex.W]) / np.pi * 180
        ctf_params[:, core.CTFParamIndex.W] = 0
        ctf_params[:, core.CTFParamIndex.PHASE_SHIFT] = phase_shift
        ctf_params[:, core.volt_ind] = 100

    trans *= 0
    per_image_contrast, per_image_noise_scale = generate_contrast_params(n_images, noise_scale_std, contrast_std)

    image_assignments = np.random.choice(np.arange(volumes.shape[0]), size=n_images, p=volume_distribution)

    if n_tilts > 0:
        # Define tilt groups
        tilt_groups = np.arange(n_images) // n_tilts

        n_tilt_groups = np.max(tilt_groups) + 1

        # Assign each tilt group to a particle
        tilt_series_assignment = np.random.choice(
            np.arange(volumes.shape[0]), size=n_tilt_groups, p=volume_distribution
        )

        # Assign each image a tilt number
        tilt_numbers = np.arange(n_images) % n_tilts
        # Make a tilt series with symmetric angles
        x_angles_half = np.arange(n_tilts // 2 + 1) * angle_per_tilt
        x_angles = np.zeros(n_tilts)
        x_angles[::2] = -x_angles_half[:-1] if n_tilts % 2 == 0 else -x_angles_half
        x_angles[1::2] = x_angles_half[1:]

        x_angles_zz = np.concatenate([x_angles[:, None], np.zeros([n_tilts, 2])], axis=-1)
        from scipy.spatial.transform import Rotation

        x_rotations = Rotation.from_euler("xyz", x_angles_zz, degrees=True).as_matrix()
        B_facs = -4 * (tilt_numbers + 0.5) * dose_per_tilt

        for i in range(n_tilt_groups):
            image_assignments[tilt_groups == i] = tilt_series_assignment[i]
            ctf_params[tilt_groups == i, core.CTFParamIndex.CONTRAST] = np.cos(
                x_angles[tilt_numbers[tilt_groups == i]] / 180 * np.pi
            )

            ind = np.where(tilt_groups == i)[0]
            zero_tilt_rot = rots[ind[0]]
            these_rot = zero_tilt_rot @ x_rotations[tilt_numbers[tilt_groups == i]]
            rots[ind] = these_rot

        # Tag it to the end
        if per_particle_contrast:
            per_tilt_contrast, _ = generate_contrast_params(n_tilt_groups, noise_scale_std, contrast_std)
            per_image_contrast = per_tilt_contrast[tilt_groups]
        else:
            per_tilt_contrast = None
            per_image_contrast, _ = generate_contrast_params(n_images, noise_scale_std, contrast_std)

        ## Set the ctf_scale_params to angle correction (this is how it is saved from WARP supposedly)
        angle_scale_correction = jnp.cos(x_angles * np.pi / 180)
        ctf_params[:, core.CTFParamIndex.CONTRAST] = angle_scale_correction[tilt_numbers]

        # Angle ind is just set to 0 in this version
        dose = (tilt_numbers + 0.5) * dose_per_tilt

        # Generators return either 9 columns or already the 11 of CTFParamIndex.
        n_ctf_cols = int(core.CTFParamIndex.TILT_ANGLE) + 1
        ctf_params = np.pad(ctf_params, ((0, 0), (0, max(0, n_ctf_cols - ctf_params.shape[1]))))
        ctf_params[:, core.CTFParamIndex.DOSE] = dose
        ctf_params[:, core.CTFParamIndex.TILT_ANGLE] = 0

        ##
        if noise_increase_per_tilt is not None:
            per_image_noise_scale *= 1 + noise_increase_per_tilt * tilt_numbers
    else:
        per_tilt_contrast = None
        tilt_groups = None
        tilt_series_assignment = None

    if n_tilts > 0:
        ctf_evaluator = core.CTFEvaluator(mode=core.CTFMode.CRYO_ET)
    else:
        ctf_evaluator = core.CTFEvaluator()

    main_dataset = cryoem_dataset.CryoEMDataset(
        None,
        voxel_size,
        cryoem_dataset.ImageMetadata(rots, trans, ctf_params),
        ctf_evaluator=ctf_evaluator,
        grid_size=grid_size,
    )

    # cubic interpolation uses ~4x more GPU memory per image than linear
    mult = 0.5 if "cubic" in disc_type else 5
    batch_size = int(mult * utils.get_image_batch_size(grid_size, utils.get_gpu_memory_total()))
    use_fixed_noise_rng_stream = noise_rng_batch_size is not None
    if noise_rng_batch_size is None:
        noise_rng_batch_size = batch_size
    noise_rng_batch_size = utils.safe_batch_size(noise_rng_batch_size)
    noise_transform_batch_size = (
        min(noise_rng_batch_size, FIXED_NOISE_TRANSFORM_BATCH_SIZE) if use_fixed_noise_rng_stream else None
    )
    logger.info(
        "Simulation batch sizes: processing=%d, noise_rng=%d, noise_transform=%s",
        batch_size,
        noise_rng_batch_size,
        noise_transform_batch_size,
    )

    main_image_stack = simulate_data(
        main_dataset,
        volumes,
        noise_variance,
        batch_size,
        image_assignments,
        per_image_contrast,
        per_image_noise_scale,
        seed=0,
        disc_type=disc_type,
        mrc_file=mrc_file,
        premultiplied_ctf=premultiplied_ctf,
        noise_rng_batch_size=noise_rng_batch_size,
        noise_transform_batch_size=noise_transform_batch_size,
    )

    image_means = np.mean(main_image_stack, axis=(-1, -2))
    image_mean_std = np.std(image_means)
    logger.info("Image mean mean %s, image mean std: %s", np.mean(image_means), image_mean_std)
    per_image_offset = np.random.randn(n_images) * image_mean_std * image_offset_n_std
    main_image_stack += per_image_offset[:, None, None]

    if put_extra_particles:
        # Make other particles with same ctf but different rots
        _, rots_2, trans_2 = dataset_param_generator(n_images, grid_size)
        _, per_image_noise_scale_2 = generate_contrast_params(n_images, noise_scale_std, contrast_std)

        # To first approximation, maybe it is good enough to move them radially
        # random number on the circle
        trans_2 = np.random.randn(n_images, 2)
        trans_2 /= np.linalg.norm(trans_2, axis=-1, keepdims=True)
        # Move the center by around twice the radius
        trans_2 *= 2 * volume_radius * volume_shape[0] / 2
        other_particles_dataset = cryoem_dataset.CryoEMDataset(
            None,
            voxel_size,
            cryoem_dataset.ImageMetadata(rots_2, trans_2, ctf_params),
            ctf_evaluator=ctf_evaluator,
            grid_size=grid_size,
        )
        # No noise in this stack.
        extra_particles_image_stack = simulate_data(
            other_particles_dataset,
            volumes,
            noise_variance * 0,
            batch_size,
            image_assignments,
            per_image_noise_scale_2,
            per_image_noise_scale,
            seed=0,
            disc_type=disc_type,
            mrc_file=None,
            pad_before_translate=True,
            premultiplied_ctf=premultiplied_ctf,
            noise_rng_batch_size=noise_rng_batch_size,
            noise_transform_batch_size=noise_transform_batch_size,
        )

        main_image_stack += extra_particles_image_stack

    if percent_outliers > 0:
        # Perhaps a reasonable way to throw in outliers is to put a different structure entirely with wrong angles

        if outlier_volume is None:
            raise ValueError("if you want outliers, need to provide a structure")
        # Make sure they are on the same scale

        outlier_volume = outlier_volume / np.linalg.norm(outlier_volume) * np.mean(np.linalg.norm(volumes, axis=(-1)))
        n_outlier_images = np.round(percent_outliers * n_images).astype(int)
        ctf_params_3, rots_3, trans_3 = dataset_param_generator(n_outlier_images, grid_size)
        outlier_contrast, outlier_noise_scale = generate_contrast_params(
            n_outlier_images, noise_scale_std, contrast_std
        )

        outlier_particle_dataset = cryoem_dataset.CryoEMDataset(
            None,
            voxel_size,
            cryoem_dataset.ImageMetadata(rots_3, trans_3, ctf_params_3),
            ctf_evaluator=ctf_evaluator,
            grid_size=grid_size,
        )

        outlier_particle_image_stack = simulate_data(
            outlier_particle_dataset,
            outlier_volume[None],
            noise_variance,
            batch_size,
            np.zeros(n_outlier_images, dtype=int),
            outlier_noise_scale,
            outlier_contrast,
            seed=1,
            disc_type=disc_type,
            mrc_file=None,
            premultiplied_ctf=premultiplied_ctf,
            noise_rng_batch_size=noise_rng_batch_size,
            noise_transform_batch_size=noise_transform_batch_size,
        )

        ind_outliers = np.random.choice(n_images, n_outlier_images, replace=False)
        main_image_stack[ind_outliers] = outlier_particle_image_stack
        image_assignments[ind_outliers] = -1

    # Handle tilt outliers for tilt series (individual tilts within normal particles)
    if n_tilts > 0 and percent_tilt_series_outliers > 0:
        if outlier_volume is None:
            raise ValueError("if you want tilt outliers, need to provide a structure")

        # Calculate number of tilt outliers
        n_tilt_series_outliers = np.round(percent_tilt_series_outliers * n_tilt_groups).astype(int)
        ind_tilt_series_outliers = np.random.choice(np.arange(n_tilt_groups), n_tilt_series_outliers, replace=False)
        image_indices_tilt_series_outliers = []
        for ind_tilt_series_outlier in ind_tilt_series_outliers:
            ind_tilt_outliers = np.where(tilt_groups == ind_tilt_series_outlier)[0]
            image_assignments[ind_tilt_outliers] = -2
            tilt_series_assignment[ind_tilt_series_outlier] = -1
            image_indices_tilt_series_outliers.extend(ind_tilt_outliers)
        image_indices_tilt_series_outliers = np.array(image_indices_tilt_series_outliers)
        n_images_outliers = image_indices_tilt_series_outliers.size
        # Generate parameters for tilt outliers
        ctf_params_tilt_outliers, rots_tilt_outliers, trans_tilt_outliers = dataset_param_generator(
            n_images_outliers, grid_size
        )
        tilt_outlier_contrast, tilt_outlier_noise_scale = generate_contrast_params(
            n_images_outliers, noise_scale_std, contrast_std
        )

        # Create dataset for tilt outliers
        tilt_outlier_dataset = cryoem_dataset.CryoEMDataset(
            None,
            voxel_size,
            cryoem_dataset.ImageMetadata(rots_tilt_outliers, trans_tilt_outliers, ctf_params_tilt_outliers),
            ctf_evaluator=ctf_evaluator,
            grid_size=grid_size,
        )

        # Generate tilt outlier images
        tilt_outlier_image_stack = simulate_data(
            tilt_outlier_dataset,
            outlier_volume[None],
            noise_variance,
            batch_size,
            np.zeros(n_images_outliers, dtype=int),
            tilt_outlier_noise_scale,
            tilt_outlier_contrast,
            seed=2,
            disc_type=disc_type,
            mrc_file=None,
            premultiplied_ctf=premultiplied_ctf,
            noise_rng_batch_size=noise_rng_batch_size,
            noise_transform_batch_size=noise_transform_batch_size,
        )
        main_image_stack[image_indices_tilt_series_outliers] = tilt_outlier_image_stack

    if n_tilts > 0:
        # Note that b_facs are stored here just so that the get saved in the starfile in WARP style...
        ctf_params[:, core.CTFParamIndex.BFACTOR] = B_facs

    simulation_info = {
        "ctf_params": ctf_params,
        "rots": rots,
        "trans": trans,
        "per_image_contrast": per_image_contrast,
        "per_image_noise_scale": per_image_noise_scale,
        "per_image_offset": per_image_offset,
        "image_assignment": image_assignments,
        "noise_variance": noise_variance.astype(np.float32),
        "voxel_size": voxel_size,
        "tilt_series_assignment": tilt_series_assignment,
        "tilt_groups": tilt_groups,
        "per_tilt_contrast": per_tilt_contrast,
        # Add noise-related parameters
        "noise_increase_per_tilt": noise_increase_per_tilt,
        "dose_indices": tilt_numbers if n_tilts > 0 else None,
        "dose_per_tilt": dose_per_tilt if n_tilts > 0 else None,
        "angle_per_tilt": angle_per_tilt if n_tilts > 0 else None,
        "n_tilts": n_tilts if n_tilts > 0 else None,
        "simulation_batch_size": batch_size,
        "simulation_noise_rng_batch_size": noise_rng_batch_size,
        "simulation_noise_transform_batch_size": noise_transform_batch_size,
    }

    return main_image_stack, ctf_params, rots, trans, simulation_info, voxel_size, tilt_groups


def save_ctf_params(outdir, D: int, ctf_params, voxel_size):

    if D % 2 != 0:
        raise ValueError(f"D must be even, got {D}")
    ctf_params_all = np.zeros([ctf_params.shape[0], ctf_params.shape[1] + 2])
    ctf_params_all[:, 2:] = ctf_params
    ctf_params_all[:, 0] = D
    ctf_params_all[:, 1] = voxel_size
    utils.pickle_dump(ctf_params_all[:, :9].astype(np.float32), outdir + "/ctf.pkl")


roll_batch = jax.vmap(lambda x, y, z: jax.numpy.roll(x, y, axis=z), in_axes=(0, 0, None))
FIXED_NOISE_TRANSFORM_BATCH_SIZE = 256


def simulate_data(
    experiment_dataset,
    volumes,
    noise_variance,
    batch_size,
    image_assignments,
    per_image_contrast,
    per_image_noise_scale,
    seed=0,
    disc_type="linear_interp",
    mrc_file=None,
    pad_before_translate=False,
    Bfactor=100,
    premultiplied_ctf=False,
    noise_rng_batch_size=None,
    noise_transform_batch_size=None,
):
    """Simulate a batch-streamed particle stack from ``volumes``.

    ``Bfactor`` (A^2, default 100) applies only on the ``disc_type="pdb"`` path, where ``volumes`` are
    atom groups turned into maps here; it stacks with the EM-development preset's ``atomic_bfactor``
    (``solvent_contrast``, default 100) when that preset is also on, so the effective total is the sum.
    Other ``disc_type`` values take the volumes as given.
    """

    if disc_type == "pdb":
        from recovar.simulation import simulate_scattering_potential as gsm

        gt_vols = [
            gsm.generate_volume_from_atoms(
                vol,
                voxel_size=experiment_dataset.voxel_size,
                grid_size=experiment_dataset.grid_size,
                freq_coords=None,
                jax_backend=False,
            ).reshape(-1)
            for vol in volumes
        ]
        B_fac_vols = [
            Bfactorize_vol(volume, experiment_dataset.voxel_size, Bfactor, experiment_dataset.volume_shape)
            for volume in gt_vols
        ]
        gt_vols_norm = np.mean(np.linalg.norm(B_fac_vols, axis=(-1)))
        logger.debug("gt_vols_norm: %s", gt_vols_norm)

    key = jax.random.PRNGKey(seed)
    if noise_rng_batch_size is None:
        noise_rng_batch_size = batch_size
    noise_rng_batch_size = utils.safe_batch_size(noise_rng_batch_size)
    # A little bit of a hack to account for the fact that noise is complex but goes to real
    noise_variance_mod = noise_variance.copy()
    noise_image = noise.make_radial_noise(noise_variance_mod, experiment_dataset.image_shape).reshape(
        experiment_dataset.image_shape
    )

    if mrc_file is None:
        output_array = np.empty(
            [experiment_dataset.n_images, *experiment_dataset.image_shape], dtype=experiment_dataset.dtype_real
        )
    else:
        output_array = mrc_file.data

    n_images_done = 0
    for vol_idx, vol in enumerate(volumes):
        img_indices = np.nonzero(image_assignments == vol_idx)[0]
        n_images = img_indices.size
        noise_subkeys = []
        for _ in range(0, int(np.ceil(n_images / noise_rng_batch_size))):
            key, subkey = jax.random.split(key)
            noise_subkeys.append(subkey)

        if disc_type == "nufft":
            vol_real = fourier_transform_utils.get_idft3(vol.reshape(experiment_dataset.volume_shape))
        elif "cubic" in disc_type:
            from recovar.core import cubic_interpolation

            volume = cubic_interpolation.calculate_spline_coefficients(vol.reshape(experiment_dataset.volume_shape))
        else:
            volume = vol

        pad_before_ctf = True

        for k in range(0, int(np.ceil(n_images / batch_size))):
            batch_st = int(k * batch_size)
            batch_end = int(np.min([(k + 1) * batch_size, n_images]))
            indices = img_indices[batch_st:batch_end]

            rotation_matrices, translations, ctf_params = experiment_dataset.metadata.get_batch(indices)
            translations = np.zeros_like(translations) if pad_before_translate else translations

            if disc_type == "nufft":
                images_batch = simulate_nufft_data_batch(
                    vol_real,
                    rotation_matrices,
                    translations,
                    ctf_params,
                    experiment_dataset.voxel_size,
                    experiment_dataset.volume_shape,
                    experiment_dataset.image_shape,
                    experiment_dataset.grid_size,
                    disc_type,
                    experiment_dataset.ctf_evaluator,
                    skip_ctf=pad_before_ctf,
                )
            elif disc_type == "pdb":
                images_batch = (
                    simulate_nufft_data_batch_from_pdb(
                        volumes[vol_idx],
                        rotation_matrices,
                        translations,
                        ctf_params,
                        experiment_dataset.voxel_size,
                        experiment_dataset.volume_shape,
                        experiment_dataset.image_shape,
                        experiment_dataset.grid_size,
                        disc_type,
                        experiment_dataset.ctf_evaluator,
                        skip_ctf=pad_before_ctf,
                    )
                    / gt_vols_norm
                )

            elif "ewald" in disc_type:
                disc_type_e = disc_type[6:]

                from recovar.reconstruction import ewald

                images_batch_real, images_batch_real_imag = ewald.ewald_sphere_forward_model(
                    volume.real,
                    volume.imag,
                    rotation_matrices,
                    ctf_params,
                    experiment_dataset.image_shape,
                    experiment_dataset.volume_shape,
                    experiment_dataset.voxel_size,
                    disc_type_e,
                    skip_ctf=pad_before_ctf,
                )
                images_batch = images_batch_real + 1j * images_batch_real_imag

                images_batch = core.translate_images(images_batch, -translations, experiment_dataset.image_shape)

                if premultiplied_ctf:
                    raise NotImplementedError("Premultiplied CTF not implemented for Ewald")

            elif disc_type == "linear_interp" or disc_type == "nearest" or disc_type == "cubic":
                _sim_config = ForwardModelConfig.from_dataset(experiment_dataset, disc_type=disc_type)
                images_batch = simulate_batch(
                    _sim_config,
                    volume,
                    rotation_matrices,
                    translations,
                    ctf_params,
                    skip_ctf=pad_before_ctf,
                )

            else:
                raise ValueError("Invalid disc_type")

            if pad_before_ctf:
                from recovar.core import padding

                # IF this is on, we did not apply CTF above.
                upsample_factor = 2
                upsampled_shape = tuple(np.array(experiment_dataset.image_shape) * upsample_factor)
                upsampled_CTF = experiment_dataset.ctf_evaluator(
                    ctf_params, upsampled_shape, experiment_dataset.voxel_size
                )

                images_batch = padding.pad_images_fourier_domain(
                    images_batch, experiment_dataset.image_shape, experiment_dataset.grid_size * (upsample_factor - 1)
                )
                images_batch = images_batch * upsampled_CTF
                images_batch = fourier_transform_utils.get_idft2(images_batch.reshape([-1, *upsampled_shape]))

                ## adjust the radial noise to handle the upsampling
                # Interpolate noise_variance onto a grid that is twice as fine
                if len(noise_variance) <= 1:
                    # Single radial bin: constant noise, just tile to upsampled size
                    noise_variance_mod = np.repeat(noise_variance, upsample_factor)
                else:
                    from scipy.interpolate import interp1d

                    original_grid = np.linspace(0, 1, len(noise_variance))
                    fine_grid = np.linspace(0, 1, len(noise_variance) * upsample_factor)
                    interpolator = interp1d(original_grid, noise_variance, kind="linear", fill_value="extrapolate")
                    noise_variance_mod = interpolator(fine_grid)
                noise_image = noise.make_radial_noise(noise_variance_mod, upsampled_shape).reshape(upsampled_shape)

                ## AND THE MAGIC NUMBER IS... (to make things consistent with the non-premultiplied CTF case)
                noise_image = noise_image * upsample_factor**2

                # Make big noise from a fixed-chunk RNG stream so that
                # processing-batch changes (GPU memory) don't perturb noise.
                noise_batch = make_noise_batch_from_rng_stream(
                    noise_subkeys,
                    noise_rng_batch_size,
                    batch_st,
                    batch_end,
                    n_images,
                    noise_image,
                    images_batch.shape,
                    noise_transform_batch_size=noise_transform_batch_size,
                )
                noise_batch *= per_image_noise_scale[indices][..., None, None]
                images_batch *= per_image_contrast[indices][..., None, None]

                # Now apply CTF AGAIN after noise is added, and unpad
                images_batch = (images_batch + noise_batch).real

                if premultiplied_ctf:
                    images_batch = fourier_transform_utils.get_dft2(images_batch)
                    images_batch = images_batch * upsampled_CTF.reshape(-1, *upsampled_shape)
                    images_batch = fourier_transform_utils.get_idft2(images_batch)

                if pad_before_translate:
                    batch_translations = np.asarray(translations)
                    images_batch = roll_batch(images_batch, -np.round(batch_translations).astype(int)[:, 0], -1)
                    images_batch = roll_batch(images_batch, -np.round(batch_translations).astype(int)[:, 1], -2)

                images_batch = padding.unpad_images_spatial_domain(
                    images_batch, experiment_dataset.grid_size * (upsample_factor - 1)
                ).real
                output_array[indices] = np.array(images_batch)

            else:
                if pad_before_translate:
                    from recovar.core import padding

                    batch_translations = np.asarray(translations)
                    padded_images = padding.pad_images_spatial_domain(images_batch, experiment_dataset.grid_size)
                    padded_images = roll_batch(padded_images, -np.round(batch_translations).astype(int)[:, 0], -1)
                    padded_images = roll_batch(padded_images, -np.round(batch_translations).astype(int)[:, 1], -2)
                    images_batch = padding.unpad_images_spatial_domain(padded_images, experiment_dataset.grid_size)

                images_batch = fourier_transform_utils.get_idft2(
                    images_batch.reshape([-1, *experiment_dataset.image_shape])
                )
                images_batch = images_batch.real
                noise_batch = make_noise_batch_from_rng_stream(
                    noise_subkeys,
                    noise_rng_batch_size,
                    batch_st,
                    batch_end,
                    n_images,
                    noise_image,
                    images_batch.shape,
                    noise_transform_batch_size=noise_transform_batch_size,
                )
                noise_batch *= per_image_noise_scale[indices][..., None, None]
                images_batch *= per_image_contrast[indices][..., None, None]

                output_array[indices] = np.array(images_batch + noise_batch)

            n_images_done += indices.size
            logger.info("Batch %s: Generated %s images so far", k, n_images_done)

    logger.info("Discretizing with: %s", disc_type)
    logger.info("Done generating data")

    # Always return the underlying ndarray (not the mrcfile object) so that
    # downstream callers can do np.mean / slicing without special-casing.
    # When mrc_file is provided, output_array is mrc_file.data which is
    # already an mmap'd ndarray view; the file stays open via mrc_file.
    return output_array


def _normal_from_random_bits(bits, dtype):
    """Reproduce JAX's real normal transform from pre-generated RNG bits."""
    np_dtype = np.dtype(dtype)
    uint_dtype = jnp.uint64 if np_dtype.itemsize == 8 else jnp.uint32
    nbits = np_dtype.itemsize * 8
    nmant = np.finfo(np_dtype).nmant
    float_bits = jax.lax.shift_right_logical(bits, jnp.array(nbits - nmant, uint_dtype))
    one_bits = np.array(1.0, dtype=np_dtype).view(np.uint64 if nbits == 64 else np.uint32)
    float_bits = jax.lax.bitwise_or(float_bits, jnp.asarray(one_bits, dtype=uint_dtype))
    floats = jax.lax.bitcast_convert_type(float_bits, dtype) - jnp.array(1.0, dtype)
    lo = np.nextafter(np.array(-1.0, dtype=np_dtype), np.array(0.0, dtype=np_dtype), dtype=np_dtype)
    hi = np.array(1.0, dtype=np_dtype)
    minval = jnp.asarray(lo, dtype=dtype)
    maxval = jnp.asarray(hi, dtype=dtype)
    uniform = jax.lax.max(minval, floats * (maxval - minval) + minval)
    return jnp.array(np.sqrt(2.0), dtype) * jax.lax.erf_inv(uniform)


def _make_host_random_bits(subkey, shape, dtype):
    """Generate shape-dependent JAX RNG bits on CPU without GPU intermediates."""
    uint_dtype = jnp.uint64 if np.dtype(dtype).itemsize == 8 else jnp.uint32
    cpu_device = jax.devices("cpu")[0]
    with jax.default_device(cpu_device):
        bits = jax.random.bits(subkey, shape=shape, dtype=uint_dtype)
    return np.asarray(bits)


def _color_white_noise_batch(noise_batch, noise_image):
    images_batch_shape = noise_batch.shape
    image_size = images_batch_shape[-1] * images_batch_shape[-2]
    noise_batch = noise_batch / jnp.sqrt(image_size)

    noise_batch_ft = fourier_transform_utils.get_dft2(noise_batch.reshape(images_batch_shape))
    noise_batch_ft *= jnp.sqrt(noise_image)
    noise_batch = fourier_transform_utils.get_idft2(noise_batch_ft.reshape(images_batch_shape)).real
    return noise_batch


def make_noise_batch(subkey, noise_image, images_batch_shape):
    noise_batch = jax.random.normal(subkey, images_batch_shape)
    return _color_white_noise_batch(noise_batch, noise_image)
def make_noise_batch_from_rng_stream(
    noise_subkeys,
    noise_rng_batch_size,
    batch_st,
    batch_end,
    n_images,
    noise_image,
    images_batch_shape,
    noise_transform_batch_size=None,
):
    """Return noise for a processing batch from a fixed reference RNG stream.

    The RNG stream is chunked by ``noise_rng_batch_size`` (independent
    of the processing ``batch_size``). For a processing batch spanning
    [batch_st, batch_end), pulls the corresponding pieces from one or
    more RNG chunks and concatenates them. This decouples generated
    noise from GPU-memory-driven processing-batch shape changes
    (issue #148 fix).
    """
    if batch_end <= batch_st:
        raise ValueError("batch_end must be greater than batch_st")

    first_rng_batch = batch_st // noise_rng_batch_size
    last_rng_batch = (batch_end - 1) // noise_rng_batch_size
    image_shape = tuple(images_batch_shape[-2:])
    normal_dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    target_device = jax.devices()[0]
    if noise_transform_batch_size is not None:
        noise_transform_batch_size = utils.safe_batch_size(noise_transform_batch_size)
    pieces = []

    for rng_batch_idx in range(first_rng_batch, last_rng_batch + 1):
        rng_st = rng_batch_idx * noise_rng_batch_size
        rng_end = min((rng_batch_idx + 1) * noise_rng_batch_size, n_images)
        rng_shape = (rng_end - rng_st, *image_shape)
        slice_st = max(batch_st, rng_st) - rng_st
        slice_end = min(batch_end, rng_end) - rng_st
        if noise_transform_batch_size is not None:
            # Preserve the full reference RNG shape on CPU, then transform and
            # filter fixed, reference-anchored chunks on the accelerator. Both
            # RNG and FFT shapes are therefore independent of the processing
            # batch while GPU intermediates remain bounded.
            host_bits = _make_host_random_bits(noise_subkeys[rng_batch_idx], rng_shape, normal_dtype)
            first_transform_batch = slice_st // noise_transform_batch_size
            last_transform_batch = (slice_end - 1) // noise_transform_batch_size
            for transform_batch_idx in range(first_transform_batch, last_transform_batch + 1):
                transform_st = transform_batch_idx * noise_transform_batch_size
                transform_end = min(transform_st + noise_transform_batch_size, rng_shape[0])
                transform_bits = jax.device_put(host_bits[transform_st:transform_end], target_device)
                white_noise = _normal_from_random_bits(transform_bits, normal_dtype)
                transformed_noise = _color_white_noise_batch(white_noise, noise_image)
                overlap_st = max(slice_st, transform_st) - transform_st
                overlap_end = min(slice_end, transform_end) - transform_st
                pieces.append(transformed_noise[overlap_st:overlap_end])
        else:
            rng_noise = make_noise_batch(noise_subkeys[rng_batch_idx], noise_image, rng_shape)
            pieces.append(rng_noise[slice_st:slice_end])

    if len(pieces) == 1:
        return pieces[0]
    return jnp.concatenate(pieces, axis=0)


# ============================================================================
# Equinox-based simulation API
# ============================================================================


@eqx.filter_jit
def simulate_batch(
    config: ForwardModelConfig,
    volume: jax.Array,
    rotation_matrices: jax.Array,
    translations: jax.Array,
    ctf_params: jax.Array,
    skip_ctf: bool = False,
) -> jax.Array:
    """Simulate a batch of images from a volume — Equinox API.

    Simulate a batch of cryo-EM images from a volume using the Equinox API.
    """
    CTF = config.compute_ctf(ctf_params)
    slices = core.slice_volume(volume, rotation_matrices, config.image_shape, config.volume_shape, config.disc_type)
    if not skip_ctf:
        slices = slices * CTF
    return core.translate_images(slices, -translations, config.image_shape)


def simulate_nufft_data_batch(
    volume,
    rotation_matrices,
    translations,
    CTF_params,
    voxel_size,
    volume_shape,
    image_shape,
    grid_size,
    disc_type,
    ctf,
    skip_ctf=False,
):

    CTF = ctf(CTF_params, image_shape, voxel_size)
    corrected_images = get_nufft_slices(volume, rotation_matrices, image_shape, volume_shape, grid_size, voxel_size)

    if not skip_ctf:
        # Apply CTF
        corrected_images = corrected_images * CTF

    # Translate back.
    translated_images = core.translate_images(corrected_images, -translations, image_shape)
    return translated_images


@functools.partial(jax.jit, static_argnums=[1, 2, 3])
def get_rotated_plane_coords(rotation_matrix, image_shape, voxel_size, scaled=True):
    unrotated_plane_indices = core.get_unrotated_plane_coords(image_shape, voxel_size, scaled=scaled)
    rotated_plane = unrotated_plane_indices @ rotation_matrix
    return rotated_plane


batch_get_rotated_plane_coords = jax.vmap(get_rotated_plane_coords, in_axes=(0, None, None, None))


def simulate_nufft_data_batch_from_pdb(
    atom_group,
    rotation_matrices,
    translations,
    CTF_params,
    voxel_size,
    volume_shape,
    image_shape,
    grid_size,
    disc_type,
    ctf,
    Bfactor=0,
    skip_ctf=False,
):

    CTF = ctf(CTF_params, image_shape, voxel_size)
    plane_coords_mol = batch_get_rotated_plane_coords(rotation_matrices, image_shape, voxel_size, True)
    slices = compute_projections_with_nufft(atom_group, plane_coords_mol, voxel_size)

    if not skip_ctf:
        # Apply CTF
        corrected_images = slices * CTF

    # Translate back.
    translated_images = core.translate_images(corrected_images, -translations, image_shape)
    translated_images = Bfactorize_images(translated_images, Bfactor, plane_coords_mol)
    return translated_images


def compute_projections_with_nufft(atom_group, plane_coords, voxel_size):
    from recovar.simulation import simulate_scattering_potential as gsm

    plane_coords_vec = np.array(plane_coords.reshape(-1, 3)).astype(np.float64)
    X_ims = np.array(
        gsm.generate_potential_at_freqs_from_atoms(atom_group, voxel_size, plane_coords_vec).astype(np.complex64)
    )
    if np.isnan(np.sum(X_ims)):
        raise ValueError("NaN in generated scattering potential slices")
    X_ims = X_ims.reshape(plane_coords.shape[:-1])
    return X_ims


# This can only run on CPU.
def get_nufft_slices(volume, rotation_matrices, image_shape, volume_shape, grid_size, voxel_size):
    plane_coords_mol = batch_get_rotated_plane_coords(rotation_matrices, image_shape, voxel_size, True)
    clean_image_mol = compute_volume_projections_with_nufft(volume, plane_coords_mol, voxel_size)
    return clean_image_mol


def compute_volume_projections_with_nufft(volume, plane_coords, voxel_size):
    from recovar.simulation import simulate_scattering_potential as gsm

    plane_coords_vec = np.array(plane_coords.reshape(-1, 3)).astype(np.float64)
    X_ims = gsm.get_fourier_transform_of_volume_at_freq_coords(
        np.array(volume).astype(np.complex128), plane_coords_vec, voxel_size
    )
    X_ims = X_ims.reshape(plane_coords.shape[:-1])

    return X_ims


def get_B_factor_scaling(volume_shape, voxel_size, B_factor):
    vol_idx = np.arange(np.prod(volume_shape))
    freqs = core.vec_indices_to_frequencies(vol_idx, volume_shape) / (volume_shape[0] * voxel_size)
    freq_norms = np.linalg.norm(freqs, axis=-1) ** 2
    B_fac_scaling = np.exp(-B_factor * freq_norms / 4)
    return B_fac_scaling


def Bfactorize_vol(volume, voxel_size, Bfactor, volume_shape):
    B_fac_scaling = get_B_factor_scaling(volume_shape, voxel_size, Bfactor)
    return volume * B_fac_scaling


def Bfactorize_images(images, Bfactor, plane_coords_mol):
    freq_norms = jnp.linalg.norm(plane_coords_mol, axis=-1) ** 2
    B_fac_scaling = jnp.exp(-Bfactor * freq_norms / 4)
    return images * B_fac_scaling
