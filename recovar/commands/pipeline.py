"""Main recovar pipeline command: mean reconstruction, covariance, PCA, embedding."""

import argparse
import logging
import os
import sys
import tempfile
import time
from contextlib import ExitStack

import numpy as np

import recovar.core.fourier_transform_utils as fourier_transform_utils
from recovar import utils
from recovar.core import mask
from recovar.data_io import halfsets
from recovar.heterogeneity import covariance_estimation, embedding, principal_components
from recovar.output import output
from recovar.output.output_paths import ResultPaths
from recovar.ppca import downsample as ppca_downsample
from recovar.ppca import ppca as ppca_module
from recovar.ppca import prior_estimation as ppca_prior_estimation
from recovar.reconstruction import homogeneous, noise
from recovar.utils.helpers import RobustFileHandler as _RobustFileHandler
from recovar.utils.helpers import RobustStreamHandler as _RobustStreamHandler

logger = logging.getLogger(__name__)

_NOISE_UB_GB_PER_IMAGE_AT_GRID_256 = 0.117
_NOISE_UB_WORKING_FRACTION = 0.15
_NOISE_UB_MIN_WORKING_GB = 1.0
_NOISE_UB_MAX_WORKING_GB = 12.0
_RADIAL_PER_TILT_NOISE_MODELS = ("radial_per_tilt", "radial-per-tilt")


def _parse_ppca_downsample_resolution(value):
    if value in ("auto", "off"):
        return value
    try:
        resolution = float(value)
    except ValueError:
        resolution = 0
    if not np.isfinite(resolution) or resolution <= 0:
        raise argparse.ArgumentTypeError("expected a positive resolution in Å, 'auto', or 'off'")
    return resolution


def add_args(parser: argparse.ArgumentParser):

    def list_of_ints(arg):
        return list(map(int, arg.split(",")))

    # ── Required / positional ──────────────────────────────────────────────
    parser.add_argument(
        "particles",
        type=os.path.abspath,
        help="Input particles (.mrcs, .star, .cs, or .txt)",
    )
    parser.add_argument(
        "-o",
        "--outdir",
        type=os.path.abspath,
        help="Output directory to save model. Required unless --project is used.",
    )
    from recovar.utils.parser_args import add_output_name_arg, add_project_arg

    add_project_arg(parser)
    add_output_name_arg(parser)
    parser.add_argument(
        "--mask",
        metavar="mrc",
        required=True,
        help="Solvent mask (.mrc). Special values: from_halfmaps, sphere, none",
    )

    # ── Dataset loading ────────────────────────────────────────────────────
    data = parser.add_argument_group("Dataset loading")
    data.add_argument(
        "--poses",
        type=os.path.abspath,
        default=None,
        help="Image poses (.pkl). Auto-extracted from .star/.cs if omitted",
    )
    data.add_argument(
        "--ctf",
        metavar="pkl",
        type=os.path.abspath,
        default=None,
        help="CTF parameters (.pkl). Auto-extracted from .star/.cs if omitted",
    )
    data.add_argument(
        "--ind",
        type=os.path.abspath,
        metavar="PKL",
        help="Filter images by these indices",
    )
    data.add_argument(
        "--particle-ind",
        dest="tilt_ind",
        type=os.path.abspath,
        metavar="PKL",
        help="Filter particles by these indices (tilt-series only)",
    )
    data.add_argument(
        "--halfsets",
        default=None,
        type=os.path.abspath,
        help="Halfset indices (.pkl). If omitted, reads _rlnRandomSubset from star file, or splits randomly",
    )
    data.add_argument(
        "--datadir",
        type=os.path.abspath,
        help="Path prefix to particle stack for relative paths in .star/.cs files",
    )
    data.add_argument(
        "--strip-prefix",
        help="Path prefix to strip from filenames in star file. "
        "E.g. --strip-prefix Extract/job193 --datadir /your/path/to/",
    )
    data.add_argument(
        "--n-images",
        default=-1,
        dest="n_images",
        type=int,
        help="Number of images to use (for quick runs)",
    )
    data.add_argument(
        "--lazy",
        action="store_true",
        help="Lazy loading if full dataset is too large to fit in memory",
    )
    data.add_argument(
        "--uninvert-data",
        dest="uninvert_data",
        default="automatic",
        help="Invert data sign: true, false, automatic (default)",
    )
    # ── Downsampling ───────────────────────────────────────────────────────
    ds = parser.add_argument_group("Downsampling")
    ds.add_argument(
        "--downsample",
        type=int,
        default=256,
        help="Downsample images to this box size (default 256). Skipped if images are already near this size. Use --no-downsample to disable",
    )
    ds.add_argument(
        "--no-downsample",
        action="store_true",
        dest="no_downsample",
        default=False,
        help="Disable automatic downsampling (process at original resolution)",
    )

    # ── Masking ────────────────────────────────────────────────────────────
    mk = parser.add_argument_group("Masking")
    mk.add_argument(
        "--focus-mask",
        metavar="mrc",
        dest="focus_mask",
        default=None,
        type=os.path.abspath,
        help="Focus mask (.mrc)",
    )
    mk.add_argument(
        "--dont-resmooth-mask",
        "--keep-input-mask",
        action="store_true",
        dest="dont_resmooth_mask",
        help="Use the input mask verbatim, skipping recovar's threshold-at-0.5 and "
        "cosine soft-edge. Only use this if your mask already has a soft edge; "
        "otherwise recovar softens it for you. (--keep-input-mask is a deprecated alias.)",
    )
    mk.add_argument(
        "--use-complement-mask",
        action="store_true",
        dest="use_complement_mask",
        help="Use complement of focus mask",
    )
    mk.add_argument(
        "--mask-dilate-iter",
        type=int,
        default=0,
        dest="mask_dilate_iter",
        help="Iterations to dilate solvent and focus mask",
    )
    mk.add_argument(
        "--dilated-mask-dilation-iters",
        type=int,
        default=None,
        help="How many times to dilate the mask. Default = 6 * volume_shape / 128",
    )
    mk.add_argument(
        "--dont-use-image-mask",
        dest="dont_use_image_mask",
        action="store_true",
    )

    # ── Algorithm options ──────────────────────────────────────────────────
    algo = parser.add_argument_group("Algorithm")
    algo.add_argument(
        "--zdim",
        type=list_of_ints,
        default=[1, 2, 4, 10, 20],
        help="Dimensions of latent variable (comma-separated). Default=1,2,4,10,20",
    )
    algo.add_argument(
        "--correct-contrast",
        dest="correct_contrast",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Estimate and correct for amplitude scaling variation across images",
    )
    algo.add_argument(
        "--only-mean",
        action="store_true",
        dest="only_mean",
        help="Only compute mean (skip covariance/PCA/embedding)",
    )

    # ── Tilt series (cryo-ET) ──────────────────────────────────────────────
    tilt = parser.add_argument_group("Tilt series (cryo-ET)")
    tilt.add_argument(
        "--tomograms",
        type=os.path.abspath,
        default=None,
        help="RELION5 tomograms.star file. When provided, automatically converts "
        "RELION5 tomo data to 2D tilt format (via parse_relion5_tomo) before "
        "running the pipeline. Implies --tilt-series.",
    )
    tilt.add_argument(
        "--tilt-series",
        action="store_true",
        dest="tilt_series",
        help="Enable tilt-series mode",
    )
    tilt.add_argument(
        "--tilt-series-ctf",
        default=None,
        dest="tilt_series_ctf",
        help="CTF model for tilt series: cryoem, relion5, warp. Default = cryoem (SPA) or relion5 (tilt series)",
    )
    tilt.add_argument(
        "--dose-per-tilt",
        default=None,
        type=float,
        dest="dose_per_tilt",
        help="Dose per tilt (default: read from starfile)",
    )
    tilt.add_argument(
        "--angle-per-tilt",
        default=None,
        type=float,
        dest="angle_per_tilt",
        help="Angle per tilt (default: estimated from starfile)",
    )
    tilt.add_argument(
        "--ntilts",
        default=None,
        type=int,
        help=(
            "Use only acquisition ranks 0 through N-1. For RELION 5 these are global pre-exposure ranks, "
            "so particles missing an early tilt contribute fewer than N images. Default = all"
        ),
    )
    tilt.add_argument(
        "--shared_contrast_across_tilts",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Cryo-ET: one contrast per particle, shared by its tilt images (the default with --tilt-series). "
            "--no-shared_contrast_across_tilts estimates one contrast per tilt image."
        ),
    )
    tilt.add_argument(
        "--premultiplied-ctf",
        dest="premultiplied_ctf",
        action="store_true",
        help="Use premultiplied CTF (images already multiplied by CTF)",
    )
    tilt.add_argument(
        "--tilt-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reconstruct one unit-contrast, no-dose-weight mean per pre-exposure group and save compact tilt summaries",
    )

    # ── Performance / GPU ──────────────────────────────────────────────────
    perf = parser.add_argument_group("Performance")
    perf.add_argument(
        "--multi-gpu",
        action="store_true",
        dest="multi_gpu",
        help="Enable multi-GPU parallelization for covariance computation",
    )
    perf.add_argument(
        "--n-gpus",
        type=int,
        default=None,
        dest="n_gpus",
        help="Number of GPUs to use (default: all available)",
    )
    perf.add_argument(
        "--accept-cpu",
        dest="accept_cpu",
        action="store_true",
        help="Accept running on CPU if no GPU is found",
    )
    # Memory planning flags: --gpu-budget-gb, --low-memory-option,
    # --very-low-memory-option, --adaptive-n-pcs,
    # --memory-profile, --fail-on-memory-exceed, --memory-safety-fraction.
    # memory_plan.json is always written under <outdir>/_diagnostics/;
    # memory_trace.jsonl, args.json, and allocator_env.json are produced
    # only when --memory-profile is set.
    from recovar.utils.parser_args import add_memory_planning_args as _add_mem_args

    _add_mem_args(parser)

    # ── Advanced / debugging ─────────────────────────────────────────────
    adv = parser.add_argument_group("Advanced")
    adv.add_argument(
        "--noise-model",
        dest="noise_model",
        default=None,
        help=(
            "Noise model: radial or radial_per_tilt. Default: radial_per_tilt for tilt series "
            "(--tilt-series or --tomograms), radial otherwise. radial_per_tilt automatically uses "
            "new noise estimation."
        ),
    )
    adv.add_argument(
        "--mean-fn",
        dest="mean_fn",
        default="triangular",
        help="Mean function: triangular (default) or triangular_reg",
    )
    adv.add_argument(
        "--do-over-with-contrast",
        dest="do_over_with_contrast",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Re-run once contrast is estimated. Default = same as --correct-contrast",
    )
    adv.add_argument(
        "--ignore-zero-frequency",
        dest="ignore_zero_frequency",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Ignore the zero frequency of the images (their mean, often normalized away): inflates its "
        "noise by 1e16. Default: on with PPCA, off with the covariance estimator (--no-use-ppca).",
    )
    adv.add_argument(
        "--padding",
        type=int,
        default=0,
        help="Real-space padding",
    )
    adv.add_argument(
        "--new-noise-est",
        dest="new_noise_est",
        action="store_true",
        help="Use new noise estimation (automatic for premultiplied CTF and radial_per_tilt)",
    )
    adv.add_argument(
        "--use_reg_mean_in_contrast",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    adv.add_argument(
        "--keep-intermediate",
        dest="keep_intermediate",
        action="store_true",
        help="Save intermediate results (for debugging)",
    )
    adv.add_argument(
        "--use-ppca",
        dest="use_ppca",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Estimate the principal components with probabilistic PCA fitted by EM (default; needs a CUDA "
        "GPU). Its defaults: --ppca-loading-uncertainty, --ppca-crossfit with --ppca-crossfit-noise-scale, "
        "--ppca-pc-prior ml, --ignore-zero-frequency, --ppca-em-iters 40, one latent dimension "
        "(--ppca-zdim). --no-use-ppca uses the covariance estimator, which stores the embeddings of every "
        "--zdim and runs on the CPU too.",
    )
    adv.add_argument(
        "--ppca-em-iters",
        dest="ppca_em_iters",
        type=int,
        default=40,
        help="Number of PPCA EM iterations (default 40).",
    )
    adv.add_argument(
        "--ppca-zdim",
        dest="ppca_zdim",
        type=int,
        default=10,
        help="Single latent dimension to use when --use-ppca is enabled.",
    )
    adv.add_argument(
        "--ppca-downsample-resolution",
        type=_parse_ppca_downsample_resolution,
        default="auto",
        metavar="ANGSTROMS|auto|off",
        help="Resolution for the PPCA fitting grid. 'auto' (default) uses the solvent-masked mean half-map "
        "FSC at 0.143. Use 'off' to fit at the pipeline box size.",
    )
    adv.add_argument(
        "--ppca-use-gridding-correction",
        dest="ppca_use_gridding_correction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply gridding correction inside the PPCA refinement path.",
    )
    adv.add_argument(
        "--ppca-contrast-mode",
        dest="ppca_contrast_mode",
        choices=["auto", "none", "profile", "marginalize"],
        default="auto",
        help="PPCA contrast handling. 'auto' maps to marginalize when --correct-contrast is on, else none.",
    )
    adv.add_argument(
        "--ppca-projected-covariance",
        dest="ppca_projected_covariance",
        action="store_true",
        help=(
            "Single-shot projected-covariance refinement at the last EM iter. "
            "Equivalent to --ppca-projcov-every=EM_iter --ppca-projcov-start=EM_iter-1."
        ),
    )
    adv.add_argument(
        "--ppca-projcov-every",
        dest="ppca_projcov_every",
        type=int,
        default=0,
        help=(
            "Run projected-covariance refinement every Nth EM iter (0 = never). "
            "If both this and --ppca-projected-covariance are set, this wins."
        ),
    )
    adv.add_argument(
        "--ppca-projcov-start",
        dest="ppca_projcov_start",
        type=int,
        default=0,
        help="First EM iter (0-indexed) at which projcov is allowed.",
    )
    adv.add_argument(
        "--ppca-refitb-every",
        dest="ppca_refitb_every",
        type=int,
        default=0,
        help="Run RefitB (latent covariance refit by EM) every Nth EM iter (0 = never).",
    )
    adv.add_argument(
        "--ppca-refitb-start",
        dest="ppca_refitb_start",
        type=int,
        default=0,
        help="First EM iter (0-indexed) at which RefitB is allowed.",
    )
    adv.add_argument(
        "--ppca-refitb-inner-iters",
        dest="ppca_refitb_inner_iters",
        type=int,
        default=3,
        help="Number of B-only EM steps inside each RefitB pass.",
    )
    adv.add_argument(
        "--ppca-refitb-kappa",
        dest="ppca_refitb_kappa",
        type=float,
        default=0.0,
        help="Inverse-Wishart-style ridge strength on B in RefitB (0 = unregularised).",
    )
    adv.add_argument(
        "--ppca-effective-zdim",
        dest="ppca_effective_zdim",
        type=int,
        default=0,
        help=(
            "Use only the top K PCs at embedding time (trailing eigenvalues are "
            "floored to ~0, so the per-image MAP gives z≈0 for those dims). "
            "PPCA still fits the full --ppca-zdim basis; this only changes how "
            "the embedding solver weights the components. 0 = use all (default)."
        ),
    )
    adv.add_argument(
        "--ppca-embed-use-em-contrasts",
        dest="ppca_embed_use_em_contrasts",
        action="store_true",
        help=(
            "Use EM's marginalized posterior contrasts at embedding time instead "
            "of re-profiling. Only effective when --ppca-contrast-mode=marginalize. "
            "Avoids the profile-MAP bias that over-estimates contrast."
        ),
    )
    adv.add_argument(
        "--ppca-crossfit",
        dest="ppca_crossfit",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Cross-fit the PPCA latent model (default on with PPCA). The components are fitted on every image as usual; "
            "they are then re-estimated without each half-set, and the eigenvalues, the contrast "
            "prior and the embedding of an image all use the components that did not see it. This "
            "removes the shrinkage of the eigenvalues by the prior on the components and the "
            "overfit of the embedding to the images that selected them. Tilt series: eigenvalues "
            "only."
        ),
    )
    adv.add_argument(
        "--ppca-crossfit-covariance-images",
        dest="ppca_crossfit_covariance_images",
        type=int,
        default=0,
        help=(
            "With --ppca-crossfit: number of images (particles for tilt series), drawn at random "
            "and evenly from the two half-sets, whose statistics fit the eigenvalues and the "
            "contrast prior. 0 = all images (default)."
        ),
    )
    adv.add_argument(
        "--ppca-crossfit-folds",
        dest="ppca_crossfit_folds",
        type=int,
        default=2,
        help=(
            "With --ppca-crossfit: number of folds. 2 (default) uses the two half-sets, so an image "
            "is scored with components fitted on the other half of the data. K > 2 splits the "
            "particles into K folds and scores each with components fitted on the other K - 1: "
            "closer to the components of the full data, for K extra EM runs."
        ),
    )
    adv.add_argument(
        "--ppca-crossfit-noise-scale",
        dest="ppca_crossfit_noise_scale",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "With --ppca-crossfit (default on with it): also estimate one noise scale for the latent variables. Variance "
            "that the components leave out (heterogeneity beyond them, interpolation error) acts "
            "as extra noise on each image's latent coordinates; without this option it is "
            "attributed to the eigenvalues, which come out too large, and the embedding is "
            "regularised too little."
        ),
    )
    adv.add_argument(
        "--ppca-pc-prior",
        dest="ppca_pc_prior",
        choices=("shared", "ml"),
        default=None,
        help=(
            "Prior variance of the PPCA loadings. 'shared': one variance per Fourier shell for all "
            "components, from the data variance. 'ml' (default with --ppca-loading-uncertainty): one "
            "variance per component and shell, re-estimated by type-II maximum likelihood during the EM "
            "(Bayesian PCA with relevance determination per shell), which shrinks the noise of weak "
            "components and switches off components the data do not support. Needs "
            "--ppca-loading-uncertainty."
        ),
    )
    adv.add_argument(
        "--ppca-pc-prior-start",
        dest="ppca_pc_prior_start",
        type=int,
        default=4,
        help=(
            "First EM iteration (0-based) whose M-step updates the per-component prior of --ppca-pc-prior ml; "
            "the iterations before it use the shared prior. Default 4."
        ),
    )
    adv.add_argument(
        "--ppca-fit-contrast",
        dest="ppca_fit_contrast",
        choices=("particle", "mean"),
        default=None,
        help=(
            "PPCA fit of the components with contrast correction: 'particle' scales the whole particle by its "
            "contrast, y = c A (mu + W z); 'mean' scales the mean only, y = c A mu + A W z, and lets the latent "
            "carry the amplitude of the deviation. The embedding uses y = c A (mu + W z) in both cases. "
            "Default mean with --ppca-loading-uncertainty, whose E-step pulls the contrast of 'particle' "
            "below one while components are undetermined (many components, noisy images); particle otherwise."
        ),
    )
    adv.add_argument(
        "--ppca-fit-mean",
        dest="ppca_fit_mean",
        choices=("halfsets", "otherhalf"),
        default=None,
        help=(
            "Mean the E-step of the PPCA fit compares the images with. halfsets: the average of the two "
            "unregularized half-set reconstructions, which holds the noise of every image. otherhalf: the images of "
            "each half-set are compared with the regularized mean of the other half-set, which holds none of their "
            "noise. The M-step subtracts the half-set average in both cases. Default: otherhalf with "
            "--ppca-tilt-latent particle, halfsets otherwise."
        ),
    )
    adv.add_argument(
        "--ppca-prior-mean",
        dest="ppca_prior_mean",
        choices=("fit", "spectrum"),
        default=None,
        help=(
            "Where the initial prior of the PPCA components takes its variance in shells with no reliable direct "
            "estimate: a multiple of the shell power of the mean. fit: the power of the mean of the fit, "
            "which there is its reconstruction noise. spectrum: the signal spectrum estimated for the regularization "
            "of the mean (from the half-set FSC), with the direct estimate taken around the regularized mean. "
            "Default: spectrum with --ppca-tilt-latent particle, fit otherwise."
        ),
    )
    adv.add_argument(
        "--ppca-tilt-latent",
        dest="ppca_tilt_latent",
        choices=("image", "particle"),
        default=None,
        help=(
            "Tilt series, PPCA fit of the components: 'image' treats every tilt image as an independent sample; "
            "'particle' gives the tilt images of a particle one latent variable and one contrast. The embedding "
            "is per particle in both cases. Default: particle for tilt series fitted with "
            "--ppca-loading-uncertainty (the PPCA default), image otherwise."
        ),
    )
    adv.add_argument(
        "--ppca-pc-prior-update",
        dest="ppca_pc_prior_update",
        choices=("em", "mackay"),
        default=None,
        help=(
            "Update of the per-component prior of --ppca-pc-prior ml after each M-step. 'em': "
            "the posterior second moment of the loadings. 'mackay': MacKay's update, with the same fixed "
            "points, which converges in far fewer iterations in shells and components with little signal. "
            "Default: mackay with --ppca-tilt-latent particle, em otherwise."
        ),
    )
    adv.add_argument(
        "--ppca-loading-uncertainty",
        dest="ppca_loading_uncertainty",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Variational E-step for the PPCA fit (default on with PPCA): average the latent precision over the "
            "posterior of the loadings, and learn the std of the contrast prior N(1, s2) "
            "instead of rescaling the loadings by the mean contrast. Keeps the latent scale "
            "consistent with its prior, which removes most of the upward bias of the "
            "estimated contrast. Best combined with --ppca-embed-use-em-contrasts."
        ),
    )
    adv.add_argument(
        "--ppca-update-noise",
        dest="ppca_update_noise",
        action="store_true",
        help=(
            "Update the radial noise model during PPCA EM iterations using "
            "whitened residual power. Inspired by RELION's per-iteration "
            "sigma2_noise update. Uses EMA smoothing (alpha=0.5)."
        ),
    )
    adv.add_argument(
        "--ppca-pcs-per-mask",
        dest="ppca_pcs_per_mask",
        type=str,
        default=None,
        help=(
            "With --use-complement-mask: components fitted per mask, complement first, focus last. "
            "The last entry must equal --ppca-zdim (the size of the written embedding); the first is "
            "the number of extra components confined to the complement, which are dropped from the "
            "outputs after embedding. E.g. '20,10' with --ppca-zdim 10. Default: 20 for the complement."
        ),
    )
    adv.add_argument(
        "--test-covar-options",
        dest="test_covar_options",
        action="store_true",
        help="Test different covariance estimation options (development only)",
    )
    return parser


# ---------------------------------------------------------------------------
# Helper functions — extracted from standard_recovar_pipeline for clarity
# ---------------------------------------------------------------------------
# NOTE(refactor): _peek_image_size and _resolve_downsample could live in
# data_io, but they depend on argparse args and are only used here, so
# moving them would require an intermediate data class.  Low priority.


def _peek_image_size(particles_file: str, datadir: str = "", strip_prefix=None) -> int:
    """Get the image box size D without constructing a full ImageLoader.

    For RELION 3.1 .star files ``_rlnImageSize`` lives in the optics block at
    the very top of the file (typically fewer than 50 lines).  We read only
    until that value is found and return immediately, skipping the potentially
    huge particle data table and avoiding the MRC-header opens that
    ``StarLoader`` performs for every unique stack file.

    For .mrc/.mrcs files we open with ``header_only=True`` (~1 kB read).
    For .cs files we load just the numpy structured array header.
    Falls back to a full ``load_images()`` call for anything not handled above.
    """
    ext = particles_file.rsplit(".", 1)[-1].lower()

    if ext == "star":
        # Fast path: scan only the optics block for _rlnImageSize.
        in_optics = False
        cols: list[str] = []
        with open(particles_file) as fh:
            for line in fh:
                s = line.strip()
                if s == "data_optics":
                    in_optics = True
                    continue
                if not in_optics:
                    continue
                if s.startswith("data_") and s != "data_optics":
                    break  # left optics block without finding _rlnImageSize
                if s.startswith("_"):
                    cols.append(s.split()[0])
                elif s and not s.startswith(("#", "loop_")) and cols:
                    vals = s.split()
                    if "_rlnImageSize" in cols and len(vals) >= len(cols):
                        return int(float(vals[cols.index("_rlnImageSize")]))
        # RELION 3.0 / fallback: open the first MRC file referenced
        # (just one header open instead of all unique stacks)
        with open(particles_file) as fh:
            for line in fh:
                if "@" in line:
                    parts = line.strip().split("@")
                    if len(parts) == 2:
                        mrcs_path = parts[1].split()[0]
                        if strip_prefix and mrcs_path.startswith(strip_prefix):
                            mrcs_path = mrcs_path[len(strip_prefix) :].lstrip("/")
                        full = os.path.join(datadir or os.path.dirname(particles_file), mrcs_path)
                        if os.path.exists(full):
                            import mrcfile

                            # permissive: Warp/cryoDRGN-written stacks can lack the "MAP " id and
                            # machine stamp, and RECOVAR's own loader reads them.
                            with mrcfile.open(full, mode="r", header_only=True, permissive=True) as mrc:
                                return int(mrc.header.ny)
                        break

    elif ext in ("mrc", "mrcs"):
        import mrcfile

        with mrcfile.open(particles_file, mode="r", header_only=True) as mrc:
            return int(mrc.header.ny)

    elif ext == "cs":
        cs_data = np.load(particles_file)
        if "blob/shape" in cs_data.dtype.names:
            return int(cs_data["blob/shape"][0][1])

    elif ext == "txt":
        with open(particles_file) as fh:
            first = fh.readline().strip()
        if first:
            import mrcfile

            # A relative entry is relative to the list, as in MultiMRCLoader.from_txt.
            if not os.path.isabs(first):
                first = os.path.join(os.path.dirname(particles_file), first)
            with mrcfile.open(first, mode="r", header_only=True, permissive=True) as mrc:
                return int(mrc.header.ny)

    # Generic fallback — expensive for .star (opens all MRC headers)
    from recovar.data_io.image_loader import load_images

    loader = load_images(particles_file, lazy=True, datadir=datadir or "", strip_prefix=strip_prefix)
    return loader.image_size


def _resolve_downsample(args):
    """Decide whether downsampling is actually needed.

    Skips downsampling if --no-downsample was passed, if the original image
    size is already <= the target, or if it is within 12.5% of the target
    (not worth the overhead).  Sets ``args.downsample`` to ``None`` when
    skipping.
    """
    if getattr(args, "no_downsample", False):
        logger.info("Downsampling disabled by --no-downsample")
        args.downsample = None
        return

    if args.downsample is None:
        return

    orig_D = _peek_image_size(
        args.particles,
        datadir=getattr(args, "datadir", None) or "",
        strip_prefix=getattr(args, "strip_prefix", None),
    )
    target_D = args.downsample

    if orig_D <= target_D:
        logger.info(
            "Image size %d <= downsample target %d, skipping downsampling",
            orig_D,
            target_D,
        )
        args.downsample = None
        return

    logger.info("Will downsample images from %d to %d", orig_D, target_D)


def _check_uninvert_data(means, dataset, args):
    """Check if data needs sign inversion based on the mean estimate.

    In cryo-EM, the convention is that protein density is positive in real
    space. If the estimated mean has negative density in the protein region,
    the sign of the data (and means) is flipped.
    """
    mean_real = fourier_transform_utils.get_idft3(means.combined.reshape(dataset.volume_shape))
    radial_mask = dataset.get_volume_radial_mask(dataset.grid_size // 3).reshape(dataset.volume_shape)
    uninvert_check = np.sum(mean_real.real**3 * radial_mask) < 0

    if args.uninvert_data == "automatic":
        if uninvert_check:
            means.negate()
            dataset.data_multiplier = -1 * dataset.data_multiplier
            args.uninvert_data = "true"
            logger.warning(
                "sum(mean) < 0! Swapping sign of data (uninvert-data = true). If this is not what you want, explicitely set uninvert-data=False "
            )
        else:
            logger.info("setting (uninvert-data = false)")
            args.uninvert_data = "false"
    elif uninvert_check:
        logger.warning("sum(mean) < 0! Data probably needs to be inverted! set --uninvert-data=true (or automatic)")


## TODO I'd like to simplify the logic here in this function, seems confusing
def _noise_upper_bound_batch_size(grid_size: int, batch_size: int, gpu_budget_gb: float | None) -> int:
    """Cap the upper-bound-noise batch by a simple per-image memory model."""
    batch_size = utils.safe_batch_size(batch_size)
    if gpu_budget_gb is None:
        return batch_size

    per_image_gb = _NOISE_UB_GB_PER_IMAGE_AT_GRID_256 * (float(grid_size) / 256.0) ** 3
    if per_image_gb <= 0:
        return batch_size

    working_gb = min(
        _NOISE_UB_MAX_WORKING_GB,
        max(_NOISE_UB_MIN_WORKING_GB, float(gpu_budget_gb) * _NOISE_UB_WORKING_FRACTION),
    )
    return utils.safe_batch_size(min(batch_size, int(working_gb / per_image_gb)))


def _resolve_noise_model(args):
    """Fill in the ``--noise-model`` default once tilt-series mode is known.

    Tilt series get one radial noise spectrum per tilt: noise power changes
    with tilt angle and accumulated dose, and a single spectrum for all tilts
    has produced NaN embeddings on in-situ data. Other data keep ``radial``.
    """
    if args.noise_model is None:
        args.noise_model = "radial_per_tilt" if args.tilt_series else "radial"
        logger.info("Setting noise_model to %s", args.noise_model)
    return args.noise_model


def _use_new_noise_estimator(args, noise_model):
    """The per-tilt model, premultiplied CTF and ``--new-noise-est`` use the new estimator."""
    return bool(args.new_noise_est or args.premultiplied_ctf or noise_model in _RADIAL_PER_TILT_NOISE_MODELS)


def _estimate_noise(dataset, means, dilated_volume_mask, batch_size, args, noise_model, gpu_budget_gb=None):
    """Estimate radial noise variance from outside-mask and upper-bound methods.

    Returns a dict with all noise-related quantities needed by the pipeline.
    """
    radial_per_tilt = noise_model in _RADIAL_PER_TILT_NOISE_MODELS
    use_new_noise_fn = _use_new_noise_estimator(args, noise_model)
    if radial_per_tilt and not (args.new_noise_est or args.premultiplied_ctf):
        logger.info("Enabling new noise estimation automatically for radial_per_tilt")
    logger.info("Using new noise estimation function?: %s", use_new_noise_fn)

    noise_time = time.time()
    grouped_masked_image_PS = None
    grouped_image_PS = None
    if use_new_noise_fn:
        masked_image_PS, image_PS = noise.fit_noise_model_to_images(
            dataset,
            dilated_volume_mask,
            means.combined,
            None,
            batch_size=batch_size,
            invert_mask=True,
            disc_type="linear_interp",
        )
        grouped_masked_image_PS = np.atleast_2d(np.asarray(masked_image_PS))
        grouped_image_PS = np.atleast_2d(np.asarray(image_PS))
        logger.info("Using new noise estimation with linear_interp discretization")
    elif args.mask.endswith(".mrc"):
        masked_image_PS, _, _ = noise.estimate_noise_variance_from_outside_mask_v2(
            dataset, dilated_volume_mask, batch_size
        )
        white_noise_var_outside_mask = noise.estimate_white_noise_variance_from_mask(
            dataset, dilated_volume_mask, batch_size
        )
        (
            _,
            _,
            image_PS,
            _,
            grouped_masked_image_PS,
            grouped_image_PS,
        ) = noise.estimate_radial_noise_statistic_from_outside_mask(
            dataset, dilated_volume_mask, batch_size, return_grouped=True
        )
    else:
        (
            masked_image_PS,
            _,
            image_PS,
            _,
            grouped_masked_image_PS,
            grouped_image_PS,
        ) = noise.estimate_radial_noise_statistic_from_outside_mask(
            dataset, dilated_volume_mask, batch_size, return_grouped=True
        )

    radial_noise_var_outside_mask = masked_image_PS
    white_noise_var_outside_mask_val = np.median(masked_image_PS)

    if use_new_noise_fn and noise_model != "radial" and not radial_per_tilt:
        raise ValueError(f"new noise fn only works with radial noise model, got {noise_model}")

    logger.info("time to estimate noise is %s", time.time() - noise_time)
    utils.report_memory_device(logger=logger)

    noise_time = time.time()
    if use_new_noise_fn:
        radial_ub_noise_var, _ = noise.fit_noise_model_to_images(
            dataset,
            dilated_volume_mask,
            means.combined,
            None,
            batch_size=batch_size,
            invert_mask=False,
            disc_type="linear_interp",
        )
    else:
        noise_batch = _noise_upper_bound_batch_size(dataset.grid_size, batch_size, gpu_budget_gb)
        if noise_batch < batch_size:
            logger.info(
                "Capping upper-bound noise batch size from %d to %d for grid=%d and budget=%.2f GB",
                batch_size,
                noise_batch,
                dataset.grid_size,
                gpu_budget_gb,
            )
        radial_ub_noise_var, _, _ = noise.estimate_radial_noise_upper_bound_from_inside_mask_v2(
            dataset, means.combined, dilated_volume_mask, noise_batch
        )
    logger.info("time to upper bound noise is %s", time.time() - noise_time)

    utils.report_memory_device(logger=logger)
    radial_noise_var_ubed = np.where(
        radial_noise_var_outside_mask > radial_ub_noise_var, radial_ub_noise_var, radial_noise_var_outside_mask
    )

    if noise_model == "white":
        noise_var_used = np.ones_like(radial_noise_var_ubed) * white_noise_var_outside_mask_val
    else:
        noise_var_used = radial_noise_var_ubed

    if (noise_var_used < 0).any():
        logger.info("Negative noise variance detected. Setting to image power spectrum / 10")
    noise_var_used = np.where(noise_var_used < 0, image_PS / 10, noise_var_used)

    utils.report_memory_device(logger=logger)
    return {
        "noise_var_used": noise_var_used,
        "radial_noise_var_outside_mask": radial_noise_var_outside_mask,
        "radial_ub_noise_var": radial_ub_noise_var,
        "white_noise_var_outside_mask": white_noise_var_outside_mask_val,
        "image_PS": image_PS,
        "masked_image_PS": masked_image_PS,
        "noise_group_image_PS": grouped_image_PS,
        "noise_group_masked_image_PS": grouped_masked_image_PS,
    }


def _noise_group_metadata(dataset):
    """Describe the rows used by radial-per-tilt noise diagnostics."""

    from recovar.core import CTFParamIndex
    from recovar.reconstruction.noise import VariableRadialNoiseModel

    ctf_params = np.asarray(dataset.CTF_params)
    if isinstance(dataset.noise, VariableRadialNoiseModel):
        group_indices = np.asarray(dataset.noise.dose_indices, dtype=np.int32)
        n_groups = int(np.max(group_indices)) + 1
    else:
        group_indices = np.zeros(dataset.n_images, dtype=np.int32)
        n_groups = 1

    records = []
    for group_idx in range(n_groups):
        selected = group_indices == group_idx
        dose = (
            float(np.median(ctf_params[selected, CTFParamIndex.DOSE]))
            if ctf_params.shape[1] > CTFParamIndex.DOSE
            else None
        )
        scale = float(np.median(ctf_params[selected, CTFParamIndex.CONTRAST]))
        angle = (
            float(np.median(ctf_params[selected, CTFParamIndex.TILT_ANGLE]))
            if ctf_params.shape[1] > CTFParamIndex.TILT_ANGLE
            else None
        )
        angle_source = "ctf_tilt_angle"
        if dataset.tilt_series_flag and (angle is None or np.isclose(angle, 0.0)) and 0 < abs(scale) <= 1:
            angle = float(np.degrees(np.arccos(np.clip(abs(scale), 0.0, 1.0))))
            angle_source = "inferred_abs_from_ctf_scale"
        if not dataset.tilt_series_flag:
            angle = None
            angle_source = None
        records.append(
            {
                "group_index": group_idx,
                "n_images": int(np.count_nonzero(selected)),
                "pre_exposure": dose,
                "median_tilt_angle_deg": angle,
                "tilt_angle_source": angle_source,
                "median_input_ctf_scale": scale,
            }
        )
    return records


## TODO perhaps should move, and complement mask should be better documented in the parse args/documentation
## The principal goes is to have "two embeddings", to "factor" out the heterogeneity in a part of molecule we don't care about
## Rather than ignoring it which may cause interference with the one we care about
def _build_focus_masks(args, means, volume_mask, volume_shape, dataset):
    """Build focus masks and optional complement mask."""
    if args.focus_mask is not None:
        focus_mask, _ = mask.masking_options(
            args.focus_mask, means, volume_shape, dataset.dtype_real, args.mask_dilate_iter, args.dont_resmooth_mask
        )
    else:
        focus_mask = volume_mask

    if args.use_complement_mask:
        complement_mask = (volume_mask > 0.90) * 1.0 - (focus_mask > 0.9) * 1.0
        complement_mask = complement_mask > 0
        from recovar.core import mask as mask_fn

        complement_mask = np.array(mask_fn.soften_volume_mask(complement_mask, 3).astype(np.float32))
        return [complement_mask, focus_mask]
    else:
        return [focus_mask]


def _compute_embeddings(means, u, s, dataset, volume_mask, options, gpu_memory, focus_masks, zdim_for_rest, args):
    """Compute per-image embeddings for all requested zdim values.

    Runs regularized and unregularized embedding for each zdim independently.

    Returns six dicts, all keyed by zdim (int):
        (latent_coords, latent_coords_noreg,
         latent_precision, latent_precision_noreg,
         contrasts, contrasts_noreg)
    """
    num_foc_masks = len(focus_masks)
    n_pcs_list = [(num_foc_masks - 1) * zdim_for_rest + zdim for zdim in options.zs_dim_to_test]

    emb_time = time.time()

    latent_coords = {}
    latent_coords_noreg = {}
    latent_precision = {}
    latent_precision_noreg = {}
    contrasts = {}
    contrasts_noreg = {}
    for zdim, n_pcs_to_use in zip(options.zs_dim_to_test, n_pcs_list):
        z_time = time.time()
        latent_coords[zdim], latent_precision[zdim], contrasts[zdim], _ = embedding.get_per_image_embedding(
            means.combined,
            u["rescaled"],
            s["rescaled"],
            n_pcs_to_use,
            dataset,
            volume_mask,
            gpu_memory,
            "linear_interp",
            contrast_grid=None,
            contrast_option=options.contrast,
            ignore_zero_frequency=options.ignore_zero_frequency,
        )
        logger.info("embedding time for zdim=%s: %s", zdim, time.time() - z_time)
        z_time = time.time()
        latent_coords_noreg[zdim], latent_precision_noreg[zdim], contrasts_noreg[zdim], _ = (
            embedding.get_per_image_embedding(
                means.combined,
                u["rescaled"],
                s["rescaled"] * 0 + np.inf,
                n_pcs_to_use,
                dataset,
                volume_mask,
                gpu_memory,
                "linear_interp",
                contrast_grid=None,
                contrast_option=options.contrast,
                ignore_zero_frequency=options.ignore_zero_frequency,
            )
        )
        logger.info("embedding time for zdim=%s_noreg: %s", zdim, time.time() - z_time)

    logger.info("total embedding time (all zdims): %s", time.time() - emb_time)
    return (latent_coords, latent_coords_noreg, latent_precision, latent_precision_noreg, contrasts, contrasts_noreg)


def _resolve_shared_tilt_contrast(args):
    """Whether the contrast of a tilt-series particle is one value shared by its tilt images.

    ``--shared_contrast_across_tilts`` unset means yes for tilt series (the contrast belongs to the
    particle, like its latent coordinates) and no otherwise.
    """
    shared = getattr(args, "shared_contrast_across_tilts", None)
    if shared is None:
        return bool(getattr(args, "tilt_series", False))
    return bool(shared)


def _ppca_fit_shares_the_contrast_of_tilt_images(args):
    """Whether the PPCA fit has one contrast per particle while one per tilt image is asked for.

    The fit of tilt series with one latent per particle also has one contrast per particle. With
    ``--no-shared_contrast_across_tilts`` the contrast of each tilt image is estimated only in the
    embedding, against a mean that every tilt image of a particle entered with the same weight: a
    tilt image without the particle in it still adds to that mean, and its contrast against the mean
    it helped to build is too high. With ``--do-over-with-contrast`` the pipeline then takes one more
    step of the alternation between the contrasts and the mean of the model with one contrast per
    tilt image: the mean is estimated again with the contrasts found, and the contrasts and the
    coordinates are estimated again against it (:func:`_embed_again_with_ppca_components`). The
    components are those of the fit (docs/math/contrast_in_ppca_em.md, "Tilt series").
    """
    tilt_series = bool(getattr(args, "tilt_series", False))
    if not tilt_series or _resolve_shared_tilt_contrast(args):
        return False
    if bool(getattr(args, "ppca_embed_use_em_contrasts", False)):
        return False
    return _resolve_ppca_fit_options(args, tilt_series).ppca_tilt_latent == "particle"


def _embed_again_with_ppca_components(
    ppca_result, means, dataset, options, gpu_memory, focus_masks, zdim_for_rest, args
):
    """Coordinates and contrasts against a new mean, with the components of ``ppca_result``.

    ``dataset`` carries the contrasts of the first embedding in its CTF and ``means`` is the mean
    estimated with them. Returns a copy of ``ppca_result`` with the six embedding outputs replaced;
    the contrasts are relative to those in the CTF, as in the second pass of the covariance path.
    """
    embedding_inputs = ppca_result.get("embedding_inputs")
    if embedding_inputs is None:
        raise RuntimeError(
            f"the PPCA embedding came from {ppca_result['embedding_source']}, which keeps no components "
            "to embed against a new mean"
        )
    u, s, mask = embedding_inputs
    names = (
        "latent_coords",
        "latent_coords_noreg",
        "latent_precision",
        "latent_precision_noreg",
        "contrasts",
        "contrasts_noreg",
    )
    outputs = _compute_embeddings(means, u, s, dataset, mask, options, gpu_memory, focus_masks, zdim_for_rest, args)
    return {**ppca_result, **dict(zip(names, outputs, strict=True))}


def _resolve_ppca_contrast_mode(args):
    """Resolve the PPCA contrast mode from CLI args."""
    if getattr(args, "ppca_contrast_mode", "auto") != "auto":
        return args.ppca_contrast_mode
    return "marginalize" if getattr(args, "correct_contrast", False) else "none"


def _resolve_ppca_contrast_grid(contrast_mode):
    """Return PPCA contrast quadrature nodes and weights.

    Uses Gauss-Legendre quadrature on [0, 2] (matching the covariance path's
    default contrast interval) with 32 nodes.

    Returns
    -------
    (nodes, weights) : tuple of np.ndarray or (None, None)
    """
    if contrast_mode == "none":
        return None, None
    from recovar.ppca.contrast_posterior import make_contrast_quadrature

    nodes, weights = make_contrast_quadrature(
        rule="gauss_legendre",
        interval=(0.0, 2.0),
    )
    return np.asarray(nodes, dtype=np.float32), np.asarray(weights, dtype=np.float32)


def _resolve_ppca_fit_options(args, tilt_series):
    """Set the options of the PPCA fit that were left unset, from the kind of data.

    Tilt series fitted with the variational E-step: one latent and one contrast per particle in
    the fit (``--ppca-tilt-latent particle``), the model of the data. That fit needs the other
    half-set's mean in the E-step, the initial prior from the signal spectrum of the mean and
    MacKay's update of the per-component prior (docs/math/contrast_in_ppca_em.md, "Tilt series"),
    which are then the defaults. Single particles, and tilt series without the variational E-step,
    keep one latent per image, the half-set average, the prior around the mean of the fit and the
    EM update. Returns ``args``.
    """
    if getattr(args, "ppca_tilt_latent", None) is None:
        per_particle = tilt_series and bool(getattr(args, "ppca_loading_uncertainty", False))
        args.ppca_tilt_latent = "particle" if per_particle else "image"
    per_particle = args.ppca_tilt_latent == "particle"
    if getattr(args, "ppca_fit_mean", None) is None:
        args.ppca_fit_mean = "otherhalf" if per_particle else "halfsets"
    if getattr(args, "ppca_prior_mean", None) is None:
        args.ppca_prior_mean = "spectrum" if per_particle else "fit"
    if getattr(args, "ppca_pc_prior_update", None) is None:
        # MacKay's update is one of the per-component prior.
        learned_prior = str(getattr(args, "ppca_pc_prior", "shared")) == "ml"
        args.ppca_pc_prior_update = "mackay" if per_particle and learned_prior else "em"
    return args


def _resolve_ppca_zdim(args):
    """Return the single latent dimension used by the direct PPCA pipeline path."""
    basis_size = int(getattr(args, "ppca_zdim", 10))
    if basis_size <= 0:
        raise ValueError(f"--ppca-zdim must be positive, got {basis_size}")
    return basis_size


def _split_shell_prior_within_masks(W_prior, pcs_per_mask):
    """Starting prior variance of the loadings when the components are confined to several masks.

    The shell prior divides the shell variance evenly over all fitted components. Masks are disjoint
    regions, so the components of one mask share that variance among themselves only: a focus component
    starts with the prior of a fit of the focus mask alone, however many complement components are
    fitted beside it. ``W_prior``: (volume, sum(pcs_per_mask)), components grouped by mask.
    """
    if len(pcs_per_mask) == 1:
        return W_prior
    components_in_own_mask = np.repeat(pcs_per_mask, pcs_per_mask)
    return W_prior * (W_prior.shape[1] / components_in_own_mask)[None, :].astype(W_prior.dtype)


def _resolve_ppca_pcs_per_mask(args, n_masks, latent_size, default_rest):
    """Return the number of PPCA components confined to each mask, complement first.

    ``--ppca-zdim`` is the dimension of the embedding the pipeline writes, i.e. the number of
    components in the last (focus) mask. With ``--use-complement-mask`` the fit carries extra
    components confined to the complement, which are dropped from the outputs after embedding,
    exactly as the covariance path does with its ``zdim_for_rest`` components.
    """
    if n_masks == 1:
        return [latent_size]
    text = getattr(args, "ppca_pcs_per_mask", None)
    if text is None:
        return [default_rest] * (n_masks - 1) + [latent_size]
    counts = [int(x) for x in text.split(",")]
    if len(counts) != n_masks:
        raise ValueError(f"--ppca-pcs-per-mask has {len(counts)} entries but there are {n_masks} masks")
    if min(counts) <= 0:
        raise ValueError(f"--ppca-pcs-per-mask entries must be positive, got {text}")
    if counts[-1] != latent_size:
        raise ValueError(
            f"--ppca-pcs-per-mask must end with the focus latent size --ppca-zdim ({latent_size}), got {text}; "
            "the earlier entries are the extra components fitted in the complement mask"
        )
    if len(set(counts[:-1])) != 1:
        raise ValueError(f"--ppca-pcs-per-mask must give every complement mask the same count, got {text}")
    return counts


def _configure_ppca_single_zdim(args, options):
    """Set the latent dimensions of a PPCA run: one fit of ``--ppca-zdim`` components.

    PPCA fits ``--ppca-zdim`` components once (``options.zs_dim_to_test``); the embeddings of the
    smaller ``--zdim`` values are the leading marginals of that fit (:func:`_leading_marginal_embeddings`)
    and are stored too, so ``args.zdim`` keeps them. Larger ones need a larger ``--ppca-zdim``.
    """
    basis_size = _resolve_ppca_zdim(args)
    requested = [int(z) for z in np.atleast_1d(getattr(args, "zdim", []))]
    larger = sorted(z for z in requested if z > basis_size)
    if larger:
        logger.info(
            "PPCA fits %d components: no embedding of zdim %s (pass --ppca-zdim to fit more)", basis_size, larger
        )
    args.zdim = sorted({z for z in requested if 0 < z < basis_size} | {basis_size})
    options.zs_dim_to_test = [basis_size]
    return basis_size


def _leading_marginal_embeddings(embeddings, eigenvalues, zdims):
    """Embeddings of the first ``k`` components, for each ``k`` in ``zdims``, from a PPCA embedding of ``q``.

    ``embeddings``: the six embedding dictionaries (coordinates, coordinates without the prior,
    their precisions, contrasts, contrasts without the prior) holding one key ``q``;
    ``eigenvalues``: the ``q`` prior variances of the coordinates. Returns them with a key for every
    ``k < q`` of ``zdims`` added.

    The coordinates are Gaussian posteriors, so the embedding of the first ``k`` is their marginal:
    the first ``k`` entries of the posterior mean, and the inverse of the leading block of the
    posterior covariance (the Schur complement of the precision). The estimate without the prior
    keeps no prior on the first ``k`` coordinates and integrates the other ``q - k`` out under their
    prior ``N(0, eigenvalues)``: with ``A = H + diag(0, 1/eigenvalues_rest)`` and ``b = H m`` the
    likelihood precision and linear term, the marginal has precision
    ``A_kk - A_kr A_rr^-1 A_rk`` and linear term ``b_k - A_kr A_rr^-1 b_r``. The covariance
    estimator instead embeds each ``k`` with ``k`` components alone.
    """
    coords, coords_noreg, precision, precision_noreg, contrasts, contrasts_noreg = (dict(d) for d in embeddings)
    (q,) = coords.keys()
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)[:q]
    P = np.asarray(precision[q], dtype=np.float64)
    H = np.asarray(precision_noreg[q], dtype=np.float64)
    m = np.asarray(coords_noreg[q], dtype=np.float64)
    b = np.einsum("nij,nj->ni", H, m)
    for k in sorted({int(z) for z in zdims if 0 < int(z) < q}):
        cov = np.linalg.inv(P)[:, :k, :k]
        prec_k = np.linalg.inv(cov)
        coords[k] = np.ascontiguousarray(coords[q][:, :k])
        precision[k] = (0.5 * (prec_k + np.swapaxes(prec_k, -1, -2))).astype(np.float32)
        A = H.copy()
        A[:, k:, k:] += np.diag(1.0 / np.maximum(eigenvalues[k:], 1e-30 * max(eigenvalues.max(), 1e-30)))
        gain = np.linalg.solve(A[:, k:, k:], np.swapaxes(A[:, :k, k:], -1, -2))  # A_rr^-1 A_rk
        marginal = A[:, :k, :k] - np.einsum("nir,nrj->nij", A[:, :k, k:], gain)
        linear = b[:, :k] - np.einsum("nri,nr->ni", gain, b[:, k:])
        marginal = 0.5 * (marginal + np.swapaxes(marginal, -1, -2))
        # The same relative ridge as the likelihood solve of the EM (_latent_posteriors).
        ridge = 1e-8 * np.trace(marginal, axis1=1, axis2=2)[:, None, None] / k * np.eye(k)
        coords_noreg[k] = np.linalg.solve(marginal + ridge, linear[..., None])[..., 0].astype(np.float32)
        precision_noreg[k] = marginal.astype(np.float32)
        contrasts[k] = contrasts[q]
        contrasts_noreg[k] = contrasts_noreg[q]
    return coords, coords_noreg, precision, precision_noreg, contrasts, contrasts_noreg


def _make_ppca_initial_loading(volume_size, basis_size, seed=0, init_scale=0.01, volume_shape=None):
    """Build a deterministic random PPCA loading initialization in half-Fourier space.

    ``ppca.EM`` consumes ``W_initial`` as a half-Fourier (Hermitian-packed) array of
    shape ``(half_vol_size, basis_size)``. Historically this helper returned a real
    matrix of shape ``(volume_size, basis_size)``, which ``EM_step_half`` then
    *index-sliced* via ``full_volume_to_half_volume`` — that helper is a Hermitian
    pack on a centered Fourier array, so feeding it a real matrix produces structurally
    garbage "Fourier" coefficients (no Hermitian symmetry, no spectral structure).
    PPCA from that init reliably collapses every PC past ~3.

    The fix: draw a random real volume per column, DFT it to centered Fourier, then
    Hermitian-pack to half-volume. ``volume_shape`` must be supplied so we know how
    to reshape; for backwards compatibility we infer a cubic shape from
    ``volume_size`` if it's omitted.
    """
    rng = np.random.default_rng(seed)
    if volume_shape is None:
        side = int(round(volume_size ** (1.0 / 3.0)))
        if side**3 != int(volume_size):
            raise ValueError(f"volume_size={volume_size} is not a perfect cube; pass volume_shape explicitly")
        volume_shape = (side, side, side)
    volume_shape = tuple(int(s) for s in volume_shape)
    from recovar.core import fourier_transform_utils as _ftu

    half_vol_size = int(np.prod(_ftu.volume_shape_to_half_volume_shape(volume_shape)))
    W_half = np.empty((half_vol_size, int(basis_size)), dtype=np.complex64)
    for j in range(int(basis_size)):
        real_vol = rng.standard_normal(volume_shape).astype(np.float32) * float(init_scale)
        ft_full = _ftu.get_dft3(real_vol)
        W_half[:, j] = _ftu.full_volume_to_half_volume(ft_full, volume_shape).reshape(-1)
    return W_half


# A fit whose largest eigenvalue is below this fraction of the power of the mean found no heterogeneity.
_PPCA_NO_SIGNAL_FRACTION = 1e-12
# Eigenvalues below this are treated as this value when coordinates are rescaled by sqrt(eigenvalue).
_PPCA_EIGENVALUE_FLOOR = 1e-30


def _rescale_ppca_posteriors(expected_zs, second_moment_zs, eigenvalues):
    """Map PPCA latents into the covariance-PCA coordinate convention.

    Covariance-PCA stores scale on the latent coordinates. PPCA stores the
    same scale on ``W = U diag(sqrt(lambda))``. To make downstream consumers
    interchangeable, convert ``z`` to ``x = diag(sqrt(lambda)) z`` and return
    the corresponding posterior covariance in that same space.
    """
    expected_zs = np.asarray(expected_zs)
    second_moment_zs = np.asarray(second_moment_zs)
    eigvals = np.maximum(np.asarray(eigenvalues, dtype=np.float32), 0.0)
    scale = np.sqrt(eigvals).astype(np.float32)

    mean_x = expected_zs * scale[None, :]
    cov_z = second_moment_zs - np.einsum("ni,nj->nij", expected_zs, np.conj(expected_zs))
    cov_x = cov_z * scale[None, :, None] * scale[None, None, :]
    cov_x = 0.5 * (cov_x + np.swapaxes(np.conj(cov_x), -1, -2))
    return np.asarray(mean_x.real, dtype=np.float32), np.asarray(cov_x.real, dtype=np.float32)


def _build_ppca_embedding_outputs(
    expected_zs, second_moment_zs, mean_c, basis_size, latent_size=None, *, eigenvalues, likelihood=None
):
    """Build PipelineOutput-compatible embedding dictionaries from PPCA posteriors.

    ``basis_size`` is the number of fitted components; the dictionaries are keyed by ``latent_size``
    (default ``basis_size``), the dimension left once complement-mask components are dropped.

    The third and fourth dictionaries hold the per-image posterior *precision* (inverse covariance)
    of the coordinates, the quantity :func:`recovar.heterogeneity.embedding.get_per_image_embedding`
    returns and that ``compute_state``, ``analyze`` and the density estimators read from
    ``latent_precision``.
    """
    latent_size = basis_size if latent_size is None else latent_size
    expected_zs = np.asarray(expected_zs)[:, :basis_size]
    second_moment_zs = np.asarray(second_moment_zs)[:, :basis_size, :basis_size]
    coords, _ = _rescale_ppca_posteriors(expected_zs, second_moment_zs, np.asarray(eigenvalues)[:basis_size])
    # Precision of x = sqrt(lambda) z from the covariance of z, in float64: the covariance of x of a
    # component the fit switched off (eigenvalue near zero) underflows in float32 and cannot be inverted.
    scale = np.sqrt(np.maximum(np.asarray(eigenvalues, dtype=np.float64)[:basis_size], _PPCA_EIGENVALUE_FLOOR))
    mean_z = np.asarray(expected_zs, dtype=np.complex128)
    covariance_z = (
        np.asarray(second_moment_zs, dtype=np.complex128) - np.einsum("ni,nj->nij", mean_z, np.conj(mean_z))
    ).real
    precisions = np.linalg.inv(0.5 * (covariance_z + np.swapaxes(covariance_z, -1, -2)))
    precisions = precisions / (scale[None, :, None] * scale[None, None, :])
    precisions = (0.5 * (precisions + np.swapaxes(precisions, -1, -2))).astype(np.float32)
    if not np.all(np.isfinite(precisions)):
        raise ValueError("non-finite posterior precision of the PPCA latents")
    contrasts = np.asarray(mean_c, dtype=np.float32)
    latent_coords = {latent_size: coords}
    latent_precision = {latent_size: precisions}
    contrast_dict = {latent_size: contrasts}
    coords_noreg, precision_noreg = dict(latent_coords), dict(latent_precision)
    if likelihood is not None:
        # Estimate and precision with no latent prior, in the same coordinates x = sqrt(lambda) z.
        mean_z, precision_z = (np.asarray(a, dtype=np.float64) for a in likelihood)
        coords_noreg = {latent_size: (mean_z[:, :basis_size] * scale[None, :]).astype(np.float32)}
        precision_noreg = {
            latent_size: (
                precision_z[:, :basis_size, :basis_size] / (scale[None, :, None] * scale[None, None, :])
            ).astype(np.float32)
        }
    return (
        latent_coords,
        coords_noreg,
        latent_precision,
        precision_noreg,
        contrast_dict,
        dict(contrast_dict),
    )


def _em_posteriors_in_dataset_order(dataset, *arrays):
    """Reorder per-image EM posteriors from EM order to dataset image order.

    ``ppca.EM`` processes one half-set after the other, so row ``j`` of its per-image outputs
    belongs to image ``concatenate(dataset.halfset_indices)[j]``.
    """
    order = np.concatenate([np.asarray(indices) for indices in dataset.halfset_indices])
    if not np.array_equal(np.sort(order), np.arange(order.size)):
        raise ValueError("half-set indices must cover every image of the dataset exactly once")
    out = []
    for array in arrays:
        array = np.asarray(array)
        if array.shape[0] != order.size:
            raise ValueError(f"expected {order.size} per-image rows, got {array.shape[0]}")
        reordered = np.empty_like(array)
        reordered[order] = array
        out.append(reordered)
    return out


def _means_without_each_fold(dataset, means, n_folds, batch_size, noise_variance):
    """Regularized mean reconstructed without each cross-fit fold, in fold order (Fourier).

    What the images of a fold are compared with in the cross-fit (``crossfit_means`` of
    :func:`recovar.ppca.ppca.EM`): the posterior mean of the density given the other images. Two
    folds are the half-sets, whose regularized reconstructions the mean estimation already made;
    with more folds one reconstruction per fold, under the same spectral prior.
    """
    if n_folds == 2:
        # Fold k is half-set k (ppca._crossfit_folds): without it, the other half-set.
        return [means.corrected1reg, means.corrected0reg]
    if noise_variance is None:
        raise ValueError("the means without each cross-fit fold need the noise variance of the mean estimation")
    folds = [np.concatenate(fold) for fold in ppca_module._crossfit_folds(dataset, n_folds)]
    all_images = np.sort(np.concatenate(folds))
    return [
        homogeneous.get_regularized_mean_of_images(
            ppca_module._dataset_of_images(dataset, np.setdiff1d(all_images, fold)),
            batch_size,
            noise_variance,
            means.prior,
        )
        for fold in folds
    ]


def _select_ppca_crossfit_images(dataset, n_images=0, seed=0):
    """Images whose statistics fit the cross-fitted latent covariance (``ppca.EM``, ``crossfit_images``).

    ``n_images`` are drawn at random, split evenly over the half-sets (a half-set with fewer images
    gives all of them); 0 selects every image. For tilt series ``n_images`` counts particles, and
    all the tilt images of a drawn particle are returned.
    """
    if n_images < 0:
        raise ValueError(f"--ppca-crossfit-covariance-images must not be negative, got {n_images}")
    if n_images == 0:
        return np.arange(dataset.n_images)
    rng = np.random.default_rng(seed)
    tilt_series = bool(getattr(dataset, "tilt_series_flag", False))
    if tilt_series:
        halves = [np.asarray(dataset.halfset_local_group_indices(k)) for k in range(2)]
    else:
        halves = [np.asarray(indices) for indices in dataset.halfset_indices]
    counts = [n_images // 2, n_images - n_images // 2]
    chosen = np.concatenate(
        [rng.choice(half, size=min(count, half.size), replace=False) for count, half in zip(counts, halves)]
    )
    if tilt_series:
        particles = dataset.tilt_particles
        chosen = np.concatenate([np.asarray(particles[int(particle)]) for particle in chosen])
    return np.sort(chosen)


def _as_pipeline_basis_dtype(arr):
    """Downcast PPCA basis outputs to the dtypes expected by pipeline output code."""
    arr = np.asarray(arr)
    return arr.astype(np.complex64 if np.iscomplexobj(arr) else np.float32)


def _inflate_zero_frequency_noise(dataset, factor=1e16):
    """Multiply the zero-frequency noise variance of ``dataset`` by ``factor``."""
    model = dataset.noise
    if isinstance(model, noise.VariableRadialNoiseModel):
        radials = np.array(model.noise_variance_radials)
        radials[:, 0] *= factor
        dataset.set_noise(radials)
    else:
        radial = np.array(model.noise_variance_radial)
        radial[0] *= factor
        dataset.set_noise(radial)


def _run_ppca_refinement(
    dataset,
    means,
    dilated_volume_mask,
    options,
    args,
    batch_size,
    gpu_memory,
    covariance_options,
    focus_masks,
    zdim_for_rest,
    *,
    solvent_mask,
    mean_noise_variance=None,
):
    """Run PPCA EM and return pipeline-compatible arrays.

    ``mean_noise_variance`` is the noise variance the mean was reconstructed with; a cross-fit on
    more than two folds needs it to reconstruct the mean without each fold.

    With ``--ppca-projected-covariance`` (i.e. ``args.ppca_projected_covariance``)
    a single projected-covariance refinement is folded into the *last* EM
    iteration via :func:`recovar.ppca.ppca.EM`'s ``projcov_every`` parameter.
    Without that flag, this is plain PPCA EM. Both modes share the same code
    path; the only differences are:

    * how embeddings are derived (the projcov rotation invalidates the EM
      posteriors, so embeddings are recomputed via ``_compute_embeddings``);
    * the ``"postprocess"`` / ``"embedding_source"`` info tags written into
      ``ppca_info`` for downstream provenance.
    """
    latent_size = int(np.max(options.zs_dim_to_test))
    if latent_size <= 0:
        raise ValueError(f"PPCA basis size must be positive, got {latent_size}")
    # Components fitted: the focus latent size plus zdim_for_rest per complement mask.
    pcs_per_mask = [zdim_for_rest] * (len(focus_masks) - 1) + [latent_size]
    basis_size = int(sum(pcs_per_mask))

    # Tilt series: the EM gives the tilts of a particle one shared latent variable (and one
    # contrast); see recovar.ppca.ppca._e_step_half_inner. Refinements that rebuild the latent
    # spectrum image by image have no such grouping.
    tilt_series = bool(getattr(dataset, "tilt_series_flag", False) or getattr(args, "tilt_series", False))
    _resolve_ppca_fit_options(args, tilt_series)
    if tilt_series and (
        int(getattr(args, "ppca_refitb_every", 0)) > 0
        or int(getattr(args, "ppca_projcov_every", 0)) > 0
        or bool(getattr(args, "ppca_projected_covariance", False))
    ):
        raise ValueError("PPCA projected-covariance and RefitB refinements do not support --tilt-series")
    crossfit = bool(getattr(args, "ppca_crossfit", False))
    n_crossfit_covariance_images = int(getattr(args, "ppca_crossfit_covariance_images", 0))
    if n_crossfit_covariance_images != 0 and not crossfit:
        raise ValueError("--ppca-crossfit-covariance-images needs --ppca-crossfit")
    n_crossfit_folds = int(getattr(args, "ppca_crossfit_folds", 2))
    if n_crossfit_folds < 2:
        raise ValueError(f"--ppca-crossfit-folds must be at least 2, got {n_crossfit_folds}")
    if n_crossfit_folds != 2 and not crossfit:
        raise ValueError("--ppca-crossfit-folds needs --ppca-crossfit")
    crossfit_noise_scale = bool(getattr(args, "ppca_crossfit_noise_scale", False))
    if crossfit_noise_scale and not crossfit:
        raise ValueError("--ppca-crossfit-noise-scale needs --ppca-crossfit")
    if tilt_series and bool(getattr(args, "ppca_embed_use_em_contrasts", False)):
        # The EM posteriors are stored per image; the pipeline embedding is per particle.
        raise ValueError("--ppca-embed-use-em-contrasts does not support --tilt-series")

    # Multi-mask support: components are grouped by mask, complement first, so that the
    # pipeline can drop the leading zdim_for_rest complement components after embedding.
    ppca_pc_mask_assignment = None
    if len(focus_masks) > 1:
        ppca_pc_mask_assignment = np.repeat(np.arange(len(focus_masks)), pcs_per_mask).astype(np.int32)
        logger.info("PPCA multi-mask fit: components per mask (complement first) = %s", pcs_per_mask)

    logger.warning("PPCA pipeline mode currently uses the provisional hybrid-shell prior. This should be tightened up.")

    contrast_mode = _resolve_ppca_contrast_mode(args)
    contrast_grid, contrast_weights = _resolve_ppca_contrast_grid(contrast_mode)

    resolution_option = getattr(args, "ppca_downsample_resolution", "auto")
    target_resolution = None
    if resolution_option == "auto":
        if getattr(args, "mask", None) != "none":
            target_resolution = ppca_downsample.masked_mean_resolution(
                means.corrected0, means.corrected1, solvent_mask, dataset.volume_shape, dataset.voxel_size
            )
            if target_resolution is None:
                logger.info("PPCA: solvent-masked mean FSC has no measurable 0.143 crossing. Keeping the pipeline box.")
        else:
            logger.info("PPCA: --mask none supplies no solvent mask. Keeping the pipeline box.")
    elif resolution_option != "off":
        target_resolution = resolution_option
    source_size = dataset.grid_size
    if tilt_series and target_resolution is not None:
        # The reduced-box fitting stack is written as independent images, which would lose the
        # particle grouping of the tilts.
        if resolution_option != "auto":
            raise ValueError("--ppca-downsample-resolution with an explicit resolution does not support --tilt-series")
        logger.info(
            "PPCA: tilt series are fitted at the pipeline box; the automatic fitting resolution is not applied."
        )
        target_resolution = None
    target_size = ppca_downsample.fitting_box_size(source_size, dataset.voxel_size, target_resolution)
    fitting_voxel_size = float(dataset.voxel_size) * source_size / target_size
    if target_resolution is not None:
        logger.info(
            "PPCA: requested fitting resolution %.3f Å (%s), box %d → %d, voxel size %.3f Å",
            target_resolution,
            "solvent-masked mean FSC" if resolution_option == "auto" else "explicit target",
            source_size,
            target_size,
            fitting_voxel_size,
        )

    em_iter = int(getattr(args, "ppca_em_iters", 20))

    # ── Resolve projcov flags ────────────────────────────────────────────
    # --ppca-projcov-every wins if set; otherwise --ppca-projected-covariance
    # is the legacy "single-shot at the last iter" shorthand.
    projcov_every_arg = int(getattr(args, "ppca_projcov_every", 0))
    projcov_start_arg = int(getattr(args, "ppca_projcov_start", 0))
    legacy_oneshot = bool(getattr(args, "ppca_projected_covariance", False))
    if projcov_every_arg > 0:
        projcov_every = projcov_every_arg
        projcov_start = projcov_start_arg
    elif legacy_oneshot:
        projcov_every = em_iter
        projcov_start = em_iter - 1
    else:
        projcov_every = 0
        projcov_start = 0

    # ── Resolve refitb flags ─────────────────────────────────────────────
    refitb_every = int(getattr(args, "ppca_refitb_every", 0))
    refitb_start = int(getattr(args, "ppca_refitb_start", 0))
    refitb_inner_iters = int(getattr(args, "ppca_refitb_inner_iters", 3))
    refitb_kappa = float(getattr(args, "ppca_refitb_kappa", 0.0))

    ppca_update_noise = bool(getattr(args, "ppca_update_noise", False))

    with ExitStack() as temporary_files:
        fit_dataset = dataset
        fit_mean = means.combined
        fit_masks = focus_masks
        fit_dilated_mask = dilated_volume_mask
        # Cross-fit: the images of a fold are compared with the regularized mean reconstructed
        # without them (docs/math/ppca_crossfit.md, "The mean a fold is compared with").
        crossfit_means = (
            _means_without_each_fold(dataset, means, n_crossfit_folds, batch_size, mean_noise_variance)
            if crossfit
            else None
        )
        # E-step of the fit: the images of half-set k compared with the regularized mean of the other half-set.
        other_half_means = [means.corrected1reg, means.corrected0reg] if args.ppca_fit_mean == "otherhalf" else None
        # Initial prior of the components from the signal spectrum of the mean: the direct estimate
        # around the regularized mean, the other shells from the signal power per Fourier voxel.
        prior_mean, prior_mean_power = None, None
        if args.ppca_prior_mean == "spectrum":
            prior_mean = ((np.asarray(means.corrected0reg) + np.asarray(means.corrected1reg)) / 2).astype(
                np.asarray(means.combined).dtype
            )
            prior_mean_power = np.asarray(means.prior, dtype=np.float64).real.reshape(dataset.volume_shape)
        if target_size < source_size:
            directory = temporary_files.enter_context(tempfile.TemporaryDirectory(prefix="ppca-", dir=args.outdir))
            fit_dataset = ppca_downsample.make_fitting_dataset(dataset, target_size, directory, batch_size, gpu_memory)
            fit_mean, (*fit_masks, fit_dilated_mask) = ppca_downsample.crop_mean_and_masks(
                fit_mean, [*focus_masks, dilated_volume_mask], dataset.volume_shape, target_size
            )
            if crossfit_means is not None:
                crossfit_means = [
                    ppca_downsample.crop_mean_and_masks(fold_mean, [], dataset.volume_shape, target_size)[0]
                    for fold_mean in crossfit_means
                ]
            if other_half_means is not None:
                other_half_means = [
                    ppca_downsample.crop_mean_and_masks(half_mean, [], dataset.volume_shape, target_size)[0]
                    for half_mean in other_half_means
                ]
            if prior_mean is not None:
                prior_mean = ppca_downsample.crop_mean_and_masks(prior_mean, [], dataset.volume_shape, target_size)[0]
                # A power on the fitting grid: the square of the amplitude factor of crop_mean_and_masks.
                start = (source_size - target_size) // 2
                window = (slice(start, start + target_size),) * 3
                prior_mean_power = prior_mean_power[window] * (target_size / source_size) ** 4

        W_init = _make_ppca_initial_loading(fit_dataset.volume_size, basis_size, volume_shape=fit_dataset.volume_shape)
        prior_info = ppca_prior_estimation.estimate_hybrid_shell_prior_from_data(
            fit_dataset,
            fit_mean if prior_mean is None else prior_mean,
            basis_size,
            fit_dataset.volume_shape,
            batch_size,
            **({} if prior_mean_power is None else {"mean_power": prior_mean_power.reshape(-1)}),
        )
        if "hybrid_prior_shells" in prior_info:
            prior_shells = np.asarray(prior_info["hybrid_prior_shells"])
            logger.info(
                "PPCA initial prior of the components (%s): variance at shell 10 / last shell %.3g / %.3g, "
                "last reliable shell %s",
                args.ppca_prior_mean,
                float(prior_shells[min(10, len(prior_shells) - 1)]),
                float(prior_shells[-1]),
                prior_info.get("last_reliable_shell"),
            )
        if getattr(options, "ignore_zero_frequency", False):
            # The prior describes the volume and is estimated with the measured noise; only the fit
            # ignores the zero frequency, as the embedding does.
            logger.warning("ignore_zero_frequency is ON: inflating DC noise by 1e16 for the PPCA fit.")
            _inflate_zero_frequency_noise(fit_dataset)
        U_ppca, S_ppca, W_ppca, expected_zs, second_moment_zs, iteration_data, posterior_info = ppca_module.EM(
            fit_dataset,
            fit_mean,
            W_init,
            _split_shell_prior_within_masks(prior_info["W_prior"], pcs_per_mask),
            EM_iter=em_iter,
            disc_type_mean="cubic",
            disc_type="linear_interp",
            disc_type_u=covariance_options["disc_type_u"],
            return_iteration_data=True,
            return_posterior_info=True,
            volume_mask=np.asarray(fit_masks[-1], dtype=np.float32),
            dilated_volume_mask=fit_dilated_mask,
            contrast_mode=contrast_mode,
            contrast_grid=contrast_grid,
            contrast_weights=contrast_weights,
            projcov_every=projcov_every,
            projcov_start=projcov_start,
            refitb_every=refitb_every,
            refitb_start=refitb_start,
            refitb_inner_iters=refitb_inner_iters,
            refitb_kappa=refitb_kappa,
            gpu_memory_to_use=gpu_memory,
            masks=np.asarray(fit_masks, dtype=np.float32) if len(fit_masks) > 1 else None,
            pc_mask_assignment=ppca_pc_mask_assignment,
            update_noise=ppca_update_noise,
            loading_uncertainty=bool(getattr(args, "ppca_loading_uncertainty", False)),
            pc_prior=str(getattr(args, "ppca_pc_prior", "shared")),
            pc_prior_start=int(getattr(args, "ppca_pc_prior_start", 4)),
            tilt_latent=args.ppca_tilt_latent,
            contrast_scales=str(getattr(args, "ppca_fit_contrast", None) or "particle"),
            pc_prior_update=args.ppca_pc_prior_update,
            crossfit_images=(
                _select_ppca_crossfit_images(fit_dataset, n_crossfit_covariance_images) if crossfit else None
            ),
            crossfit_folds=n_crossfit_folds,
            crossfit_noise_scale=crossfit_noise_scale,
            crossfit_means=crossfit_means,
            statistics_means=other_half_means,
        )

    mean_power = float(np.sum(np.abs(np.asarray(fit_mean)) ** 2))
    if not np.any(np.asarray(S_ppca, dtype=np.float64) > _PPCA_NO_SIGNAL_FRACTION * mean_power):
        logger.warning(
            "PPCA: every component was switched off (largest eigenvalue %.3g, power of the mean %.3g): no "
            "heterogeneity was found above the noise. The embedding is zero for every image.",
            float(np.max(np.asarray(S_ppca))),
            mean_power,
        )

    if target_size < source_size:
        coefficient_scale = (source_size / target_size) ** 2
        U_ppca = ppca_downsample.pad_half_spectra(U_ppca, target_size, source_size)
        W_ppca = ppca_downsample.pad_half_spectra(W_ppca, target_size, source_size)
        W_ppca *= coefficient_scale
        S_ppca = S_ppca * coefficient_scale**2

    half_vol_size = int(np.prod(fourier_transform_utils.volume_shape_to_half_volume_shape(dataset.volume_shape)))
    U_full = U_ppca
    if U_full.shape[0] == half_vol_size:
        U_full = fourier_transform_utils.half_volume_to_full_volume(np.asarray(U_full).T, dataset.volume_shape).T
    U_full = _as_pipeline_basis_dtype(U_full)
    u_rescaled = U_full

    # The embedding is the EM's own posteriors when they are cross-fitted (each image under the
    # components that did not see it) or when asked for with a marginalised contrast. The EM keeps
    # one latent per tilt image, so tilt series always take the per-particle embedding below.
    has_em_posteriors = posterior_info is not None and posterior_info.get("mean_c") is not None
    crossfitted = has_em_posteriors and posterior_info.get("crossfit") is not None
    use_em_posteriors = has_em_posteriors and (
        (crossfitted and not tilt_series)
        or (bool(getattr(args, "ppca_embed_use_em_contrasts", False)) and contrast_mode == "marginalize")
    )
    # Tilt series: the cross-fit's per-particle posteriors (one latent and one contrast per
    # particle). They need the contrast shared by the tilts of a particle, the pipeline default.
    use_particle_posteriors = (
        tilt_series
        and crossfitted
        and posterior_info.get("particles") is not None
        and bool(getattr(args, "shared_contrast_across_tilts", False))
    )
    if crossfitted and tilt_series and not use_particle_posteriors:
        logger.info(
            "PPCA: tilt series with one contrast per tilt image take the cross-fitted eigenvalues; "
            "the embedding uses the joint components"
        )

    embedding_inputs = None
    if use_particle_posteriors:
        logger.info("PPCA: embedding from the cross-fitted posteriors of the particles")
        particles = posterior_info["particles"]
        (
            latent_coords,
            latent_coords_noreg,
            latent_precision,
            latent_precision_noreg,
            contrasts,
            contrasts_noreg,
        ) = _build_ppca_embedding_outputs(
            particles["mean"],
            particles["second_moment"],
            particles["mean_c"],
            basis_size,
            latent_size,
            eigenvalues=S_ppca,
            likelihood=(particles["likelihood_mean"], particles["likelihood_precision"]),
        )
        embedding_source = "em_particle_posteriors"
    elif use_em_posteriors:
        # The EM posteriors (z, c) are consistent with each other; re-profiling the contrast would
        # discard the logdet correction and over-estimate it.
        logger.info("PPCA: embedding from the EM posteriors%s", " (cross-fitted)" if crossfitted else "")
        (
            latent_coords,
            latent_coords_noreg,
            latent_precision,
            latent_precision_noreg,
            contrasts,
            contrasts_noreg,
        ) = _build_ppca_embedding_outputs(
            *_em_posteriors_in_dataset_order(
                dataset,
                expected_zs,
                second_moment_zs,
                posterior_info["mean_c"],
            ),
            basis_size,
            latent_size,
            eigenvalues=S_ppca,
            likelihood=(
                None
                if posterior_info.get("likelihood_mean") is None
                else _em_posteriors_in_dataset_order(
                    dataset,
                    posterior_info["likelihood_mean"],
                    posterior_info["likelihood_precision"],
                )
            ),
        )
        embedding_source = "em_posteriors"
    else:
        # Default: re-profile contrasts via the embedding grid search.
        # This is the same path the covariance pipeline uses, guaranteeing
        # ``latent_coords`` is in the covariance-PCA "true alpha" convention.
        u = {"rescaled": U_full, "real": None}

        # ── Optional: truncate trailing PCs at embed time (off by default) ──
        s_for_embed = np.asarray(S_ppca, dtype=np.float32).copy()
        eff_zdim = int(getattr(args, "ppca_effective_zdim", 0))
        if eff_zdim > 0 and eff_zdim < latent_size:
            # Complement-mask components come first; truncate within the focus block only.
            s_for_embed[basis_size - latent_size + eff_zdim :] = 1e-12
            logger.info(
                "PPCA: --ppca-effective-zdim=%d; floored trailing %d eigenvalues for embedding",
                eff_zdim,
                latent_size - eff_zdim,
            )

        s = {"rescaled": s_for_embed, "real": None}
        embedding_mask = np.asarray(solvent_mask if len(focus_masks) > 1 else focus_masks[-1], dtype=np.float32)
        embedding_inputs = (u, s, embedding_mask)
        (
            latent_coords,
            latent_coords_noreg,
            latent_precision,
            latent_precision_noreg,
            contrasts,
            contrasts_noreg,
        ) = _compute_embeddings(
            means,
            u,
            s,
            dataset,
            embedding_mask,
            options,
            gpu_memory,
            focus_masks,
            zdim_for_rest,
            args,
        )

        if projcov_every > 0 and refitb_every > 0:
            embedding_source = "projcov+refitb"
        elif projcov_every > 0:
            embedding_source = "projected_covariance"
        elif refitb_every > 0:
            embedding_source = "refitb"
        else:
            embedding_source = "compute_embeddings"

    logger.info(
        "PPCA solve complete: q=%d iters=%d projcov_every=%d refitb_every=%d contrast_mode=%s",
        basis_size,
        em_iter,
        projcov_every,
        refitb_every,
        contrast_mode,
    )
    return {
        "u_rescaled": u_rescaled,
        "s_rescaled": np.asarray(S_ppca, dtype=np.float32),
        "W": _as_pipeline_basis_dtype(W_ppca),
        "iteration_data": iteration_data,
        "prior_info": prior_info,
        "basis_size": basis_size,
        "latent_size": latent_size,
        "pcs_per_mask": pcs_per_mask,
        "contrast_mode": contrast_mode,
        "prior_mode": "hybrid_shell",
        "downsample": {
            "requested": resolution_option,
            "target_resolution_angstrom": target_resolution,
            "pipeline_box_size": source_size,
            "fitting_box_size": target_size,
            "fitting_voxel_size_angstrom": fitting_voxel_size,
        },
        "embedding_source": embedding_source,
        "embedding_inputs": embedding_inputs,
        "crossfit": None if posterior_info is None else posterior_info.get("crossfit"),
        "latent_coords": latent_coords,
        "latent_coords_noreg": latent_coords_noreg,
        "latent_precision": latent_precision,
        "latent_precision_noreg": latent_precision_noreg,
        "contrasts": contrasts,
        "contrasts_noreg": contrasts_noreg,
        "em_mean_c": posterior_info.get("mean_c") if posterior_info else None,
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def resolve_estimator_defaults(args):
    """Fill in the options whose default depends on the estimator; an option given explicitly is kept.

    PPCA (``--use-ppca``, the default) runs with the variational E-step, the cross-fitted latent
    model with its noise scale, one prior variance per component and shell, the contrast on the
    mean only in the fit of the components, and the zero frequency ignored: the configuration validated against the covariance estimator on synthetic and real data
    (docs/guide/pipeline.md). The covariance estimator (``--no-use-ppca``) keeps the zero frequency and
    has no PPCA options. Both estimators take premultiplied images (``--premultiplied-ctf``). Called at
    the start of :func:`standard_recovar_pipeline`; idempotent.
    """
    if getattr(args, "use_ppca", None) is None:
        args.use_ppca = True
    ppca = bool(args.use_ppca)
    defaults = (
        ("ignore_zero_frequency", lambda: ppca),
        ("ppca_loading_uncertainty", lambda: ppca),
        ("ppca_crossfit", lambda: ppca),
        ("ppca_crossfit_noise_scale", lambda: bool(args.ppca_crossfit)),
        ("ppca_pc_prior", lambda: "ml" if args.ppca_loading_uncertainty else "shared"),
        ("ppca_fit_contrast", lambda: "mean" if args.ppca_loading_uncertainty else "particle"),
    )
    for name, default in defaults:
        if getattr(args, name, None) is None:
            setattr(args, name, default())
    if not ppca:
        given = [
            name
            for name in ("ppca_loading_uncertainty", "ppca_crossfit", "ppca_crossfit_noise_scale")
            if getattr(args, name)
        ]
        if given or args.ppca_pc_prior != "shared":
            raise ValueError(
                "PPCA options given with --no-use-ppca: "
                + ", ".join(
                    f"--{name.replace('_', '-')}"
                    for name in given + (["ppca_pc_prior"] if args.ppca_pc_prior != "shared" else [])
                )
            )
    return args


def standard_recovar_pipeline(args):
    st_time = time.time()
    resolve_estimator_defaults(args)

    # --- Auto-convert RELION5 tomo data if --tomograms is provided ---
    if getattr(args, "tomograms", None) is not None:
        from recovar.commands import parse_relion5_tomo

        args.tilt_series = True
        converted_star = os.path.join(args.outdir, "particles_2d.star")
        os.makedirs(args.outdir, exist_ok=True)
        logger.info("Converting RELION5 tomo data: %s + %s -> %s", args.tomograms, args.particles, converted_star)
        parse_relion5_tomo.convert(
            args.tomograms,
            args.particles,
            converted_star,
        )
        args.particles = converted_star
        logger.info("Conversion complete. Proceeding with pipeline.")

    # --- Validate poses/ctf availability ---
    if args.poses is None or args.ctf is None:
        ext = args.particles.rsplit(".", 1)[-1].lower()
        if ext not in ("star", "cs"):
            raise ValueError(
                "--poses and --ctf are required when particles file is not .star or .cs. "
                "Provide --poses and --ctf, or use a .star/.cs particles file."
            )
        if args.poses is None:
            logger.info("No --poses provided; will auto-extract from %s", args.particles)
        if args.ctf is None:
            logger.info("No --ctf provided; will auto-extract from %s", args.particles)

    # --- Setup ---
    if args.mask.endswith(".mrc"):
        args.mask = os.path.abspath(args.mask)

    has_gpu = utils.jax_has_gpu()
    if getattr(args, "use_ppca", False) and (not has_gpu):
        raise ValueError(
            "PPCA (--use-ppca, the default estimator) requires a CUDA GPU: its E/M steps use the CUDA FFI "
            "backprojection kernels. Pass --no-use-ppca to run the covariance estimator on the CPU."
        )

    if (not args.accept_cpu) and (not has_gpu):
        raise ValueError(
            "No GPU found. Set --accept-cpu if you really want to run on CPU (probably not). More likely, you want to check that JAX has been properly installed with GPU support."
        )

    paths = ResultPaths(args.outdir)
    paths.ensure_dirs()
    with open(paths.command_txt, "w") as text_file:
        text_file.write("python " + " ".join(sys.argv))

    _resolve_noise_model(args)

    # CTF defaults
    if args.tilt_series_ctf is None:
        args.tilt_series_ctf = "relion5" if args.tilt_series else "cryoem"
        logger.info("Setting tilt_series_ctf to %s", args.tilt_series_ctf)

    if args.tilt_series and args.dose_per_tilt is not None:
        logger.warning(
            "dose_per_tilt is provided, but tilt_series_ctf is set to using starfile = -B_fac/4 (by default). Thus, dose_per_tilt will not be used."
        )

    if (args.tilt_series_ctf == "v2_scale_from_star") and (args.angle_per_tilt is not None):
        logger.warning(
            "angle_per_tilt is provided, but tilt_series_ctf is set to using scale from inputfile (by default). Thus, angle_per_tilt will not be used."
        )

    if args.do_over_with_contrast is None:
        args.do_over_with_contrast = args.correct_contrast

    # Use RobustFileHandler to tolerate stale NFS/GPFS file handles
    # (common on HPC clusters where SLURM output files go stale).
    log_fmt = "%(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s"
    logging.basicConfig(
        format=log_fmt,
        level=logging.INFO,
        force=True,
        handlers=[
            _RobustFileHandler(paths.run_log),
            _RobustStreamHandler(),
        ],
    )

    logger.info(args)

    # Push the soft budget into ``set_gpu_memory_limit`` early so any code
    # that runs before the dataset is loaded (notably ``downsample_to_disk``)
    # uses the user's --gpu-budget-gb. Once the dataset is loaded, the
    # MemoryPlanner returns the effective budget used by the main pipeline
    # and only mutates the global legacy limit for backend-specific deflation.
    if args.gpu_memory is not None:
        utils.set_gpu_memory_limit(args.gpu_memory)
        logger.info(
            "GPU memory budget requested: %.1f GB (--gpu-budget-gb). The planner will refine this once the dataset is loaded.",
            args.gpu_memory,
        )

    # --- Resolve downsample target ---
    _resolve_downsample(args)

    # --- Auto pre-downsample to disk if requested ---
    if getattr(args, "downsample", None) is not None:
        from recovar.commands.downsample import (
            build_project_downsample_cache_dir,
            downsample_cache_lock,
            downsample_to_disk,
            write_downsample_cache_metadata,
        )

        # Save original values for metadata before swapping
        args._original_particles = args.particles
        args._downsample_applied = args.downsample

        project_root = getattr(args, "_project_root", None)
        if project_root:
            ds_dir = build_project_downsample_cache_dir(
                project_root=project_root,
                particles_file=args.particles,
                target_D=args.downsample,
                datadir=getattr(args, "datadir", None) or "",
                strip_prefix=getattr(args, "strip_prefix", None),
            )
            logger.info("Using project downsample cache directory: %s", ds_dir)
        else:
            ds_dir = os.path.join(args.outdir, "downsampled")

        ds_mrcs = os.path.join(ds_dir, f"particles.{args.downsample}.mrcs")
        ds_star = os.path.join(ds_dir, f"particles.{args.downsample}.star")

        with downsample_cache_lock(ds_dir):
            if os.path.exists(ds_mrcs) and os.path.exists(ds_star):
                logger.info("Using cached downsampled images: %s", ds_mrcs)
            else:
                logger.info("Pre-downsampling images to D=%d ...", args.downsample)
                downsample_to_disk(
                    particles_file=args.particles,
                    target_D=args.downsample,
                    outdir=ds_dir,
                    datadir=getattr(args, "datadir", None) or "",
                    strip_prefix=getattr(args, "strip_prefix", None),
                    gpu_memory_gb=args.gpu_memory,
                )
                if project_root:
                    write_downsample_cache_metadata(
                        ds_dir=ds_dir,
                        particles_file=args._original_particles,
                        target_D=args._downsample_applied,
                        datadir=getattr(args, "datadir", None) or "",
                        strip_prefix=getattr(args, "strip_prefix", None),
                    )

        # Swap to downsampled data (STAR has full metadata for both CS and STAR input)
        args.particles = ds_star
        args.downsample = None
        args.datadir = None
        if hasattr(args, "strip_prefix"):
            args.strip_prefix = None

    # --- Load dataset ---
    ind_split = halfsets.resolve_halfset_indices(args)
    dataset_spec = halfsets.HalfsetDatasetSpec.from_args(args)
    logger.info("Data loading configuration:")
    logger.info("  Particles file: %s", dataset_spec.particles_file)
    logger.info("  Poses file: %s", dataset_spec.poses_file or "(auto-extract from particles)")
    logger.info("  CTF file: %s", dataset_spec.ctf_file or "(auto-extract from particles)")
    if dataset_spec.downsample_D:
        logger.info("  Downsample to: %s", dataset_spec.downsample_D)
    if dataset_spec.datadir:
        logger.info("  Datadir: %s", dataset_spec.datadir)

    options = utils.make_algorithm_options(args)
    if getattr(args, "use_ppca", False):
        ppca_zdim = _configure_ppca_single_zdim(args, options)
        logger.info("PPCA mode enabled: overriding latent dimensions to single zdim=%d", ppca_zdim)

    ## TODO this is a big one, so do with care. I wonder if there is a better way to handle this logic.
    ## Could we instead store 'one' dataset and the indices instead of two different objects, then do a clevery use of iterators
    ## The current way to just have two of these objects around which is not great.
    ds = halfsets.load_halfset_dataset(dataset_spec, ind_split=ind_split, lazy=args.lazy)
    source_ctf_params_for_tilt_diagnostics = None
    source_ctf_evaluator_for_tilt_diagnostics = None
    if getattr(args, "tilt_diagnostics", False):
        if not ds.tilt_series_flag:
            raise ValueError("--tilt-diagnostics requires --tilt-series")
        source_ctf_params_for_tilt_diagnostics = ds.get_ctf_params_copy()
        source_ctf_evaluator_for_tilt_diagnostics = ds.ctf_evaluator

    # --- Build the centralized memory plan ---
    from recovar.utils.cuda_env import log_backend
    from recovar.utils.parser_args import apply_memory_planning_args

    log_backend(logger)
    plan, mem_trace = apply_memory_planning_args(
        args,
        command="pipeline",
        grid_size=ds.grid_size,
        n_images=ds.n_images,
        outdir=args.outdir,
        logger=logger,
        desired_n_pcs=200,
    )
    gpu_memory = plan.budget.effective_budget_gb
    volume_shape = ds.volume_shape
    batch_size = plan.image_batch_size
    logger.info(
        "image batch size: %s, volume batch size: %s, column batch size: %s",
        plan.image_batch_size,
        plan.volume_batch_size,
        plan.column_batch_size,
    )
    logger.info("number of images: %s", ds.n_images)
    logger.info("image size: %sx%s", ds.grid_size, ds.grid_size)
    utils.report_memory_device(logger=logger)

    # --- Initial noise estimate from half-map 0 ---
    # Preserve main-branch behavior exactly: the initial scalar noise estimate
    # comes from the first halfset dataset, not from the unified full cryoem_dataset.
    noise_estimate_dataset = ds.get_halfset_dataset(
        0,
        independent=bool(ds.tilt_series_flag),
        lazy=args.lazy,
    )
    noise_var_from_hf, _ = noise.estimate_noise_variance(noise_estimate_dataset, batch_size)
    valid_idx = ds.get_valid_frequency_indices()
    noise_model = args.noise_model

    # --- Contrast correction repeat logic ---
    n_repeats = 2 if args.do_over_with_contrast else 1
    if getattr(args, "use_ppca", False):
        if _ppca_fit_shares_the_contrast_of_tilt_images(args):
            if args.do_over_with_contrast:
                logger.info(
                    "PPCA fit with one contrast per particle and one contrast per tilt image asked for: "
                    "the mean, the contrasts and the coordinates are estimated a second time, with the "
                    "contrasts of the tilt images in the mean and the components of the fit."
                )
        else:
            if args.do_over_with_contrast:
                logger.info("PPCA refinement handles contrast inside EM; disabling pipeline do-over loop.")
            n_repeats = 1
    if args.do_over_with_contrast and not args.correct_contrast:
        logger.warning("Do over with contrast, but contrast correction is off. Setting contrast correction to on")
        args.correct_contrast = True
        # "_qr" = covariance columns orthogonalized against mean when
        # contrast correction is on (paper S3.2).
        options.contrast = "contrast_qr"

    # Per-image amplitude scaling correction (called "contrast" internally,
    # "per_image_scale" in cryoSPARC). For tilt series the contrast is a property of the particle
    # by default: one value shared by its tilt images, like its latent coordinates.
    args.shared_contrast_across_tilts = _resolve_shared_tilt_contrast(args)
    if args.shared_contrast_across_tilts:
        options.contrast += "_shared"
        logger.info("Setting contrast to shared")

    # Initialize noise model on the single dataset
    if noise_model == "radial":
        ds.set_radial_noise_model(None)
        logger.info("Setting noise model to radial")
    elif noise_model in _RADIAL_PER_TILT_NOISE_MODELS:
        ds.set_variable_radial_noise_model(None)
        logger.info("Setting noise model to radial_per_tilt")
    else:
        raise ValueError(f"noise model {noise_model} not recognized")
    noise_group_records = _noise_group_metadata(ds)

    contrasts_for_second = None
    est_contrasts = None
    ppca_loadings = None
    ppca_iteration_data = None
    ppca_info = None
    ppca_result = None
    for repeat in range(n_repeats):
        if repeat == 1:
            ndim = 10 if 10 in options.zs_dim_to_test else int(np.median(options.zs_dim_to_test))
            logger.warning("repeating with contrast of zdim=%s", ndim)
            if est_contrasts is None or ndim not in est_contrasts:
                raise RuntimeError(f"missing contrast estimate for zdim={ndim} before repeat")
            contrasts_for_second = est_contrasts[ndim]
            contrasts_for_second /= np.mean(contrasts_for_second)
            # Embedding returns contrasts in original dataset order (no halfset reordering needed).
            ds.set_contrasts(contrasts_for_second)
            # The repeat estimates the contrast left after the first pass, per particle as before.
            options.contrast = "contrast_shared" if args.shared_contrast_across_tilts else "contrast"

        ##TODO: mean functions return a dict with volume sized arrays.
        ## I think none of them are on gpu which is good (nothing should be on gpu that absolutely has to be)
        ## But still can build on cpu memory. I would like any ararys which is not used downstream to be
        ## deallocated right away, or after they're saved to disk.
        ## Also I don't like the use of dicts, to return arguments, this should probably be removed

        # --- Compute mean ---
        if args.mean_fn == "triangular":
            means, mean_prior, _ = homogeneous.get_mean_conformation_relion(
                ds, 2 * batch_size, noise_variance=noise_var_from_hf, use_regularization=False
            )
        elif args.mean_fn == "triangular_reg":
            means, mean_prior, _ = homogeneous.get_mean_conformation_relion(
                ds, 5 * batch_size, noise_variance=noise_var_from_hf, use_regularization=True
            )
        else:
            raise ValueError(f"mean function {args.mean_fn} not recognized")
        utils.report_memory_device(logger=logger)
        if mem_trace is not None:
            mem_trace.record("after_mean")

        # --- Check sign and uninvert if needed ---
        _check_uninvert_data(means, ds, args)

        if means.combined.dtype != ds.dtype:
            logger.warning("mean estimate is in type: %s", means.combined.dtype)
            means.combined = means.combined.astype(ds.dtype)

        logger.info("mean computed in %s", time.time() - st_time)
        utils.report_memory_device(logger=logger)

        # --- Compute mask ---
        volume_mask, dilated_volume_mask = mask.masking_options(
            args.mask,
            means,
            volume_shape,
            ds.dtype_real,
            args.mask_dilate_iter,
            args.dont_resmooth_mask,
            args.dilated_mask_dilation_iters,
        )

        # --- Save mean and mask volumes ---
        paths.ensure_volumes_dir()
        # save_volume appends .mrc, so strip the extension from the path
        output.save_volume(
            means.combined, os.path.splitext(paths.mean_volume)[0], volume_shape, from_ft=True, voxel_size=ds.voxel_size
        )
        output.save_volume(
            means.corrected0,
            os.path.splitext(paths.mean_half1_unfil)[0],
            volume_shape,
            from_ft=True,
            voxel_size=ds.voxel_size,
        )
        output.save_volume(
            means.corrected1,
            os.path.splitext(paths.mean_half2_unfil)[0],
            volume_shape,
            from_ft=True,
            voxel_size=ds.voxel_size,
        )
        output.save_volume(
            volume_mask, os.path.splitext(paths.mask_volume)[0], volume_shape, from_ft=False, voxel_size=ds.voxel_size
        )

        # Filter and save mean via local resolution
        from recovar.heterogeneity import locres

        half1 = fourier_transform_utils.get_idft3(means.corrected0.reshape(volume_shape))
        half2 = fourier_transform_utils.get_idft3(means.corrected1.reshape(volume_shape))
        best_filtered_nob, _, _, _, _ = locres.local_resolution(
            half1, half2, 0, ds.voxel_size, use_filter=True, fsc_threshold=1 / 7, use_v2=True
        )
        output.save_volume(
            best_filtered_nob,
            os.path.splitext(paths.mean_filtered)[0],
            volume_shape,
            from_ft=False,
            voxel_size=ds.voxel_size,
        )

        if args.only_mean:
            return

        # --- Build focus masks ---
        focus_masks = _build_focus_masks(args, means, volume_mask, volume_shape, ds)

        # --- Estimate noise ---
        noise_result = _estimate_noise(ds, means, dilated_volume_mask, batch_size, args, noise_model, gpu_memory)
        noise_var_used = noise_result["noise_var_used"]
        noise.update_noise_variance(noise_var_used, ds)
        if isinstance(ds.noise, noise.VariableRadialNoiseModel):
            # Work on independent rows during the per-group upper-bound pass.
            # Passing the pre-broadcast 1-D array would let one group's
            # in-place refinement leak into the next group.
            noise_var_used = np.asarray(ds.noise.noise_variance_radials).copy()

        # Upper bound noise using variance estimate
        variance_est, ub_noise_var_by_var_est = noise.upper_bound_noise_by_signal_p_noise_dispatched(
            noise_var_used, ds, means, batch_size, dilated_volume_mask
        )
        if isinstance(ds.noise, noise.VariableRadialNoiseModel):
            # The per-group upper-bound pass updates the dataset noise model
            # row by row. Persist and plot that final model, not the initial
            # one-dimensional profile that was broadcast before refinement.
            noise_var_used = np.asarray(ds.noise.noise_variance_radials).copy()
        noise_result["noise_group_metadata"] = noise_group_records

        # Compute variance with regularization
        # //2: variance computation with cubic disc_type needs ~2x memory per image (spline coefficients)
        variance_est, _, variance_fsc, _, noise_p_variance_est = covariance_estimation.compute_variance(
            ds,
            means.combined,
            utils.safe_batch_size(batch_size // 2),
            dilated_volume_mask,
            use_regularization=True,
            disc_type="cubic",
        )

        utils.report_memory_device(logger=logger)

        # --- Covariance options ---
        adaptive = args.low_memory_option or getattr(args, "adaptive_memory", False)
        covariance_options = covariance_estimation.get_default_covariance_computation_options(
            ds.grid_size,
            adaptive_n_pcs=adaptive,
        )

        # Override with the centralized memory plan's n_pcs choice. When
        # adaptive-n-pcs is set the planner already consulted the
        # calibration table; otherwise this is a no-op (200).
        if plan.n_pcs_to_compute != covariance_options.get("n_pcs_to_compute"):
            logger.info(
                "Memory plan overriding covariance n_pcs: %s -> %s (calibration_status=%s)",
                covariance_options.get("n_pcs_to_compute"),
                plan.n_pcs_to_compute,
                plan.calibration_status,
            )
            covariance_options["n_pcs_to_compute"] = plan.n_pcs_to_compute
        covariance_options["column_batch_size"] = plan.column_batch_size

        # Debug-only override: external sweep harnesses can set this env
        # var to force a specific n_pcs per cell. Not user-facing.
        _force_n_pcs = os.environ.get("RECOVAR_DEBUG_FORCE_N_PCS")
        if _force_n_pcs:
            try:
                _force_val = int(_force_n_pcs)
                logger.info(
                    "RECOVAR_DEBUG_FORCE_N_PCS overriding covariance n_pcs: %s -> %s",
                    covariance_options.get("n_pcs_to_compute"),
                    _force_val,
                )
                covariance_options["n_pcs_to_compute"] = _force_val
            except ValueError:
                logger.warning("RECOVAR_DEBUG_FORCE_N_PCS=%r is not an int — ignoring", _force_n_pcs)

        if args.low_memory_option:
            logger.info("Using low-memory covariance options (reduced sampling, adaptive n_pcs)")
            covariance_options["sampling_n_cols"] = 50
            covariance_options["randomized_sketch_size"] = 100
            covariance_options["sampling_avoid_in_radius"] = 3

        if args.very_low_memory_option:
            logger.warning(
                "Using very-low-memory covariance options — results will be "
                "degraded (fewer columns, smaller sketch).  Use only for "
                "quick tests or CPU runs."
            )
            covariance_options["sampling_n_cols"] = 25
            covariance_options["randomized_sketch_size"] = 35
            covariance_options["n_pcs_to_compute"] = 30
            covariance_options["sampling_avoid_in_radius"] = 3

        if args.dont_use_image_mask:
            covariance_options["mask_images_in_proj"] = False
            covariance_options["mask_images_in_H_B"] = False

        # --- Compute principal components ---
        num_foc_masks = len(focus_masks)
        u = []
        s = []
        zdim_for_rest = 20
        n_pcs_to_keep = np.max(np.append(options.zs_dim_to_test, 50))

        if getattr(args, "use_ppca", False):
            zdim_for_rest = _resolve_ppca_pcs_per_mask(
                args, num_foc_masks, int(np.max(options.zs_dim_to_test)), zdim_for_rest
            )[0]
            if repeat == 1:
                ppca_result = _embed_again_with_ppca_components(
                    ppca_result, means, ds, options, gpu_memory, focus_masks, zdim_for_rest, args
                )
            else:
                ppca_result = _run_ppca_refinement(
                    ds,
                    means,
                    dilated_volume_mask,
                    options,
                    args,
                    batch_size,
                    gpu_memory,
                    covariance_options,
                    focus_masks,
                    zdim_for_rest,
                    solvent_mask=volume_mask,
                    mean_noise_variance=noise_var_from_hf,
                )
            u = {"rescaled": ppca_result["u_rescaled"], "real": None}
            s = {"rescaled": ppca_result["s_rescaled"], "real": None}
            covariance_cols = None
            picked_frequencies = None
            column_fscs = None
            ppca_loadings = ppca_result["W"]
            ppca_iteration_data = ppca_result["iteration_data"]
            latent_coords = ppca_result["latent_coords"]
            latent_coords_noreg = ppca_result["latent_coords_noreg"]
            latent_precision = ppca_result["latent_precision"]
            latent_precision_noreg = ppca_result["latent_precision_noreg"]
            est_contrasts = ppca_result["contrasts"]
            est_contrasts_noreg = ppca_result["contrasts_noreg"]
            ppca_info = {
                "basis_size": int(ppca_result["basis_size"]),
                "latent_size": int(ppca_result["latent_size"]),
                "pcs_per_mask": [int(x) for x in ppca_result["pcs_per_mask"]],
                "contrast_mode": ppca_result["contrast_mode"],
                "prior_mode": ppca_result["prior_mode"],
                "downsample": ppca_result["downsample"],
                "em_iters": int(args.ppca_em_iters),
                "ppca_projcov_every": int(getattr(args, "ppca_projcov_every", 0)),
                "ppca_projcov_start": int(getattr(args, "ppca_projcov_start", 0)),
                "ppca_refitb_every": int(getattr(args, "ppca_refitb_every", 0)),
                "ppca_refitb_start": int(getattr(args, "ppca_refitb_start", 0)),
                "ppca_refitb_inner_iters": int(getattr(args, "ppca_refitb_inner_iters", 3)),
                "ppca_refitb_kappa": float(getattr(args, "ppca_refitb_kappa", 0.0)),
                "ppca_effective_zdim": int(getattr(args, "ppca_effective_zdim", 0)),
                "ppca_crossfit": ppca_result["crossfit"],
                "ppca_pc_prior": str(getattr(args, "ppca_pc_prior", "shared")),
                "ppca_pc_prior_start": int(getattr(args, "ppca_pc_prior_start", 4)),
                "ppca_tilt_latent": str(getattr(args, "ppca_tilt_latent", None)),
                "ppca_fit_contrast": str(getattr(args, "ppca_fit_contrast", None) or "particle"),
                "ppca_pc_prior_update": str(getattr(args, "ppca_pc_prior_update", None)),
                "ppca_fit_mean": str(getattr(args, "ppca_fit_mean", None)),
                "ppca_prior_mean": str(getattr(args, "ppca_prior_mean", None)),
                "embedding_source": ppca_result["embedding_source"],
            }
        else:
            ignore_zero_frequency = options.ignore_zero_frequency
            for idx, focus_mask in enumerate(focus_masks):
                u_this, s_this, covariance_cols, picked_frequencies, column_fscs = (
                    principal_components.estimate_principal_components(
                        ds,
                        options,
                        means,
                        mean_prior,
                        focus_mask,
                        dilated_volume_mask,
                        valid_idx,
                        batch_size,
                        gpu_memory_to_use=gpu_memory,
                        covariance_options=covariance_options,
                        variance_estimate=variance_est["combined"],
                        use_reg_mean_in_contrast=args.use_reg_mean_in_contrast,
                        use_multi_gpu=args.multi_gpu,
                        n_gpus=args.n_gpus,
                        vol_batch_size=plan.volume_batch_size,
                    )
                )
                if idx == num_foc_masks - 1:
                    s.append(s_this["rescaled"][:n_pcs_to_keep].copy())
                    u.append(u_this["rescaled"][:, :n_pcs_to_keep].copy())
                else:
                    s.append(s_this["rescaled"][:zdim_for_rest].copy())
                    u.append(u_this["rescaled"][:, :zdim_for_rest].copy())
                del u_this, s_this

            u = {"rescaled": np.concatenate(u, axis=1), "real": None}
            s = {"rescaled": np.concatenate(s, axis=0), "real": None}
            options.ignore_zero_frequency = ignore_zero_frequency

        if mem_trace is not None:
            mem_trace.record("after_covariance")

        # Validate PCA results
        if not np.all(np.isfinite(u["rescaled"])):
            raise ValueError("u contains non-finite values")
        if not np.all(np.isfinite(s["rescaled"])):
            raise ValueError("s contains non-finite values")
        if not np.all(s["rescaled"] > 0):
            raise ValueError("s contains non-positive values")
        if u["rescaled"].dtype not in [np.float32, np.complex64]:
            raise TypeError(f"u is not of dtype float32 or complex64, but {u['rescaled'].dtype}")
        if s["rescaled"].dtype not in [np.float32, np.complex64]:
            raise TypeError(f"s is not of dtype float32 or complex64, but {s['rescaled'].dtype}")
        if volume_mask.dtype != np.float32:
            raise TypeError(f"volume_mask is not of dtype float32, but {volume_mask.dtype}")

        if options.ignore_zero_frequency:
            logger.warning(
                "ignore_zero_frequency is ON — inflating DC noise by 1e16. "
                "This is experimental and may degrade mean/variance estimates."
            )
            noise_var_used[..., 0] *= 1e16
            noise.update_noise_variance(noise_var_used, ds)

        if not args.keep_intermediate:
            del u["real"]
            if "rescaled_no_contrast" in u:
                del u["rescaled_no_contrast"]
            covariance_cols = None

        # --- Compute embeddings (the PPCA path computed them above) ---
        if not getattr(args, "use_ppca", False):
            (
                latent_coords,
                latent_coords_noreg,
                latent_precision,
                latent_precision_noreg,
                est_contrasts,
                est_contrasts_noreg,
            ) = _compute_embeddings(means, u, s, ds, volume_mask, options, gpu_memory, focus_masks, zdim_for_rest, args)

        ## Make sure this makes sense
        if repeat == 1:
            for key in est_contrasts:
                est_contrasts[key] = est_contrasts[key] * contrasts_for_second
            for key in est_contrasts_noreg:
                est_contrasts_noreg[key] = est_contrasts_noreg[key] * contrasts_for_second

    # --- Post-embedding: noise residual estimate ---
    zdim = np.max(options.zs_dim_to_test)
    if not args.tilt_series:
        n_pcs_to_use = (num_foc_masks - 1) * zdim_for_rest + zdim
        try:
            # Embedding returns arrays in original dataset order (no reordering needed).
            contrasts_local_resid = est_contrasts[zdim]
            coords_local_resid = latent_coords[zdim]
            noise_var_from_het_residual, _, _ = noise.estimate_noise_from_heterogeneity_residuals_inside_mask_v2(
                ds,
                dilated_volume_mask,
                means.combined,
                u["rescaled"][:, :n_pcs_to_use],
                # //10: heterogeneity residual estimation is memory-intensive (holds full embedding + projections)
                contrasts_local_resid,
                coords_local_resid,
                utils.safe_batch_size(batch_size // 10),
                disc_type=covariance_options["disc_type"],
            )
        except Exception as exc:
            # Some CPU/mixed backend traces can hit CUDA FFI host-registration
            # errors in this optional post-embedding diagnostic path.
            if "No FFI handler registered for cuda_project" in str(exc):
                logger.warning(
                    "Skipping heterogeneity residual noise estimate due CUDA FFI host-platform mismatch: %s",
                    exc,
                )
                noise_var_from_het_residual = None
            else:
                raise
    else:
        noise_var_from_het_residual = None

    logger.info("embedding time: %s", time.time() - st_time)
    utils.report_memory_device()
    if mem_trace is not None:
        mem_trace.record("after_embedding")

    peak_gpu_gb = utils.get_peak_gpu_memory_used(device=0)
    logger.info("peak GPU memory used: %s", peak_gpu_gb)

    # End-of-run memory budget check.
    # Production: warn-and-continue.
    # Test mode (--fail-on-memory-exceed): exit non-zero with structured
    # summary if peak > requested * 1.05.
    if args.gpu_memory is not None and peak_gpu_gb is not None:
        try:
            peak_val = float(peak_gpu_gb)
        except (TypeError, ValueError):
            peak_val = None

        # Honor RECOVAR_DEBUG_FORCE_PEAK_GB so unit tests can deterministically
        # trigger the over-budget code path.
        from recovar.utils.memory_planner import _debug_force_peak_gb as _force

        forced = _force()
        if forced is not None:
            peak_val = float(forced)
            logger.info("RECOVAR_DEBUG_FORCE_PEAK_GB=%.2f overriding observed peak", forced)

        if peak_val is not None and peak_val > args.gpu_memory:
            slack_limit = args.gpu_memory * 1.05
            if peak_val > slack_limit and getattr(args, "fail_on_memory_exceed", False):
                msg = (
                    "Peak GPU usage %.2f GB exceeded the requested --gpu-budget-gb=%.2f "
                    "GB (slack limit %.2f GB). --fail-on-memory-exceed is set; "
                    "exiting non-zero. To recover, increase --gpu-budget-gb, add "
                    "--adaptive-n-pcs, or use --low-memory-option / "
                    "--very-low-memory-option."
                ) % (peak_val, args.gpu_memory, slack_limit)
                logger.error(msg)
                raise SystemExit(2)
            logger.warning(
                "Peak GPU usage (%.2f GB) exceeded --gpu-budget-gb=%.2f GB. The run "
                "completed; if this was a test, pass --fail-on-memory-exceed "
                "to surface this as a non-zero exit. Otherwise consider raising "
                "--gpu-budget-gb or adding --adaptive-n-pcs / --low-memory-option.",
                peak_val,
                args.gpu_memory,
            )

    # --- Handle complement mask trimming ---
    if args.use_complement_mask:
        import copy

        zs_full = copy.deepcopy(latent_coords)
        for key in latent_coords:
            latent_coords[key] = latent_coords[key][:, zdim_for_rest:]
        for key in latent_coords_noreg:
            latent_coords_noreg[key] = latent_coords_noreg[key][:, zdim_for_rest:]
        for key in latent_precision:
            latent_precision[key] = latent_precision[key][:, zdim_for_rest:, zdim_for_rest:]
        for key in latent_precision_noreg:
            latent_precision_noreg[key] = latent_precision_noreg[key][:, zdim_for_rest:, zdim_for_rest:]
        u["rescaled"] = u["rescaled"][:, zdim_for_rest:]
        s["rescaled"] = s["rescaled"][zdim_for_rest:]

    if getattr(args, "use_ppca", False) and len(args.zdim) > 1:
        (
            latent_coords,
            latent_coords_noreg,
            latent_precision,
            latent_precision_noreg,
            est_contrasts,
            est_contrasts_noreg,
        ) = _leading_marginal_embeddings(
            (
                latent_coords,
                latent_coords_noreg,
                latent_precision,
                latent_precision_noreg,
                est_contrasts,
                est_contrasts_noreg,
            ),
            s["rescaled"],
            args.zdim,
        )
        logger.info("PPCA: embeddings of zdim %s are the leading marginals of zdim %d", args.zdim[:-1], args.zdim[-1])

    # --- Save volumes ---
    paths.ensure_volumes_dir()
    output.save_covar_output_volumes(
        paths.output_dir, means.combined, u["rescaled"], s, volume_mask, volume_shape, voxel_size=ds.voxel_size
    )
    output.save_volume(
        volume_mask, os.path.splitext(paths.mask_volume)[0], volume_shape, from_ft=False, voxel_size=ds.voxel_size
    )
    output.save_volume(
        dilated_volume_mask,
        os.path.splitext(paths.dilated_mask_volume)[0],
        volume_shape,
        from_ft=False,
        voxel_size=ds.voxel_size,
    )

    focus_mask = focus_masks[-1]
    output.save_volume(
        focus_mask, os.path.splitext(paths.focus_mask_volume)[0], volume_shape, from_ft=False, voxel_size=ds.voxel_size
    )
    if args.use_complement_mask:
        output.save_volume(
            focus_masks[0],
            os.path.splitext(paths.complement_mask_volume)[0],
            volume_shape,
            from_ft=False,
            voxel_size=ds.voxel_size,
        )

    # --- Build result dict and save ---
    if args.tilt_series:
        particles_ind_split = [ds.halfset_original_group_indices(halfset_id) for halfset_id in range(2)]
    else:
        particles_ind_split = ind_split

    embedding_dict = output.build_embedding_dict(
        latent_coords, latent_coords_noreg, latent_precision, latent_precision_noreg, est_contrasts, est_contrasts_noreg
    )

    # Convert embeddings from dataset-local order to NaN-padded original-file
    # space (version 0.7 storage format).  Embedding results are in sorted
    # original order; we scatter them into a full-size array at the positions
    # given by the sorted halfset indices.
    def _to_nan_padded(arr, sorted_indices):
        n_original = int(np.max(sorted_indices)) + 1 if sorted_indices.size else 0
        out = np.full((n_original, *arr.shape[1:]), np.nan, dtype=arr.dtype)
        out[sorted_indices] = arr
        return out

    for entry in embedding_dict:
        for key in embedding_dict[entry]:
            if entry.startswith("contrasts") and args.tilt_series and ("shared" not in options.contrast):
                embedding_dict[entry][key] = _to_nan_padded(
                    embedding_dict[entry][key], np.sort(np.concatenate(ind_split))
                )
            else:
                embedding_dict[entry][key] = _to_nan_padded(
                    embedding_dict[entry][key], np.sort(np.concatenate(particles_ind_split))
                )

    args.halfsets = paths.particles_halfsets

    heterogeneity_method = "covariance"
    if getattr(args, "use_ppca", False):
        heterogeneity_method = (
            "ppca_projected_covariance" if getattr(args, "ppca_projected_covariance", False) else "ppca"
        )
    result_extras = {
        "heterogeneity_method": heterogeneity_method,
    }
    if ppca_info is not None:
        result_extras["ppca_info"] = ppca_info

    result = output.build_params_dict(
        volume_shape=volume_shape,
        voxel_size=ds.voxel_size,
        s_rescaled=s["rescaled"],
        noise_var_from_hf=noise_var_from_hf,
        noise_var_from_het_residual=noise_var_from_het_residual,
        noise_var_used=noise_var_used,
        noise_result=noise_result,
        ub_noise_var_by_var_est=ub_noise_var_by_var_est,
        variance_est=variance_est,
        variance_fsc=variance_fsc,
        noise_p_variance_est=noise_p_variance_est,
        covariance_options=covariance_options,
        column_fscs=column_fscs,
        picked_frequencies=picked_frequencies,
        input_args=args,
        extras=result_extras,
    )

    output.save_pipeline_results(
        paths,
        result,
        embedding_dict,
        covariance_cols,
        particles_ind_split,
        ind_split,
        zs_full=zs_full if args.use_complement_mask else None,
        ppca_loadings=ppca_loadings,
        ppca_iteration_data=ppca_iteration_data,
    )

    logger.info("total time: %s", time.time() - st_time)

    if hasattr(args, "_downsample_applied") and args._downsample_applied:
        logger.info(
            "Pipeline ran at D=%d (downsampled from original). "
            "Downstream commands (analyze, density, etc.) will "
            "automatically use the downsampled data.",
            args._downsample_applied,
        )
    else:
        logger.info("Pipeline ran at original image resolution (D=%d).", ds.grid_size)

    # Generate standard plots
    po = output.PipelineOutput(args.outdir)
    zdims = np.array(args.zdim)
    zdim_choose = np.argmin(np.abs(zdims - 10))
    zdim = zdims[zdim_choose]
    output.standard_pipeline_plots(po, zdim, paths.plots_dir)

    # Generate summary plot
    try:
        from recovar.output.plot_utils import pipeline_summary

        pipeline_summary(po, os.path.join(paths.plots_dir, "summary.png"))
        logger.info("Saved pipeline summary to output/plots/summary.png")
    except Exception as e:
        logger.warning("Could not generate summary plot: %s", e)

    if getattr(args, "tilt_diagnostics", False):
        from recovar.output.tilt_diagnostics import run_tilt_diagnostics

        run_tilt_diagnostics(
            ds,
            source_ctf_params=source_ctf_params_for_tilt_diagnostics,
            source_ctf_evaluator=source_ctf_evaluator_for_tilt_diagnostics,
            output_dir=paths.output_dir,
            plots_dir=paths.plots_dir,
            batch_size=batch_size,
        )

    return means, u, s, volume_mask, dilated_volume_mask, noise_var_used


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = add_args(parser).parse_args()

    from recovar.project.job_context import job_context

    with job_context(args, "pipeline") as ctx:
        args.outdir = ctx.output_dir
        standard_recovar_pipeline(args)


if __name__ == "__main__":
    main()
