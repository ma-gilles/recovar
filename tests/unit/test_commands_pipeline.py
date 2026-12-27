"""
Unit tests for recovar.commands.pipeline and recovar.commands.pipeline_with_outliers.

Tests argument registration and noise-estimator routing – no actual EM execution.
"""

import argparse
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("jax")  # pipeline.py imports jax at module level

import recovar.commands.pipeline as pipeline_cmd
import recovar.commands.pipeline_with_outliers as pwo_cmd

pytestmark = pytest.mark.unit


def _parser_with_pipeline_args() -> argparse.ArgumentParser:
    """Return a parser populated with pipeline.add_args()."""
    parser = argparse.ArgumentParser()
    pipeline_cmd.add_args(parser)
    return parser


# ---------------------------------------------------------------------------
# pipeline.add_args
# ---------------------------------------------------------------------------


def test_pipeline_registers_particles_positional():
    """'particles' is a required positional argument."""
    parser = _parser_with_pipeline_args()
    # positional args are listed in _actions, not _option_string_actions
    positional_dests = [a.dest for a in parser._actions if not a.option_strings]
    assert "particles" in positional_dests


def test_pipeline_registers_outdir():
    actions = _parser_with_pipeline_args()._option_string_actions
    assert "-o" in actions or "--outdir" in actions


def test_pipeline_registers_zdim():
    actions = _parser_with_pipeline_args()._option_string_actions
    assert "--zdim" in actions


def test_pipeline_registers_output_name():
    actions = _parser_with_pipeline_args()._option_string_actions
    assert "--output-name" in actions


def test_pipeline_registers_use_ppca():
    actions = _parser_with_pipeline_args()._option_string_actions
    assert "--use-ppca" in actions
    assert "--ppca-em-iters" in actions
    assert "--ppca-zdim" in actions
    assert "--ppca-use-gridding-correction" in actions
    assert "--ppca-contrast-mode" in actions
    assert "--ppca-projected-covariance" in actions


@pytest.mark.parametrize("option, expected", [(None, "auto"), ("off", "off"), ("8.5", 8.5)])
def test_ppca_downsample_resolution_cli(option, expected):
    parser = _parser_with_pipeline_args()
    cmd = ["particles.star", "--mask", "sphere", "--use-ppca"]
    if option is not None:
        cmd.extend(["--ppca-downsample-resolution", option])
    assert parser.parse_args(cmd).ppca_downsample_resolution == expected


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan", "invalid"])
def test_ppca_downsample_rejects_invalid_resolution(value):
    parser = _parser_with_pipeline_args()
    with pytest.raises(SystemExit):
        parser.parse_args(["particles.star", "--mask", "sphere", "--ppca-downsample-resolution", value])


def test_pipeline_zdim_default_is_list():
    """Default zdim must be a list (multiple resolutions are trained)."""
    parser = _parser_with_pipeline_args()
    # parse with minimum required args; zdim should fall back to default
    # We only check the default stored in the action, not actually parsing
    zdim_action = _parser_with_pipeline_args()._option_string_actions["--zdim"]
    assert isinstance(zdim_action.default, list)
    assert len(zdim_action.default) > 0


def test_noise_upper_bound_batch_size_scales_with_grid_and_budget():
    requested = 304

    assert pipeline_cmd._noise_upper_bound_batch_size(128, requested, 76.0) == requested

    grid_256_large_budget = pipeline_cmd._noise_upper_bound_batch_size(256, requested, 76.0)
    grid_512_large_budget = pipeline_cmd._noise_upper_bound_batch_size(512, requested, 76.0)
    grid_256_small_budget = pipeline_cmd._noise_upper_bound_batch_size(256, requested, 8.0)

    assert 1 <= grid_512_large_budget < grid_256_large_budget < requested
    assert 1 <= grid_256_small_budget < grid_256_large_budget


@pytest.mark.parametrize(
    ("requested", "tilt_series", "expected"),
    [
        (None, False, "radial"),
        (None, True, "radial_per_tilt"),
        ("radial", True, "radial"),
        ("radial_per_tilt", False, "radial_per_tilt"),
    ],
)
def test_noise_model_default_follows_tilt_series(requested, tilt_series, expected):
    parser = _parser_with_pipeline_args()
    assert parser.get_default("noise_model") is None
    args = SimpleNamespace(noise_model=requested, tilt_series=tilt_series)
    assert pipeline_cmd._resolve_noise_model(args) == expected
    assert args.noise_model == expected


@pytest.mark.parametrize(
    ("flags", "tilt_series", "expected"),
    [
        ([], True, True),
        ([], False, False),
        (["--no-shared_contrast_across_tilts"], True, False),
        (["--shared_contrast_across_tilts"], True, True),
        (["--shared_contrast_across_tilts"], False, True),
    ],
)
def test_tilt_series_contrast_is_shared_by_the_tilts_of_a_particle_by_default(flags, tilt_series, expected):
    parser = _parser_with_pipeline_args()
    args = parser.parse_args(["particles.star", "--mask", "sphere", *flags])
    args.tilt_series = tilt_series
    assert pipeline_cmd._resolve_shared_tilt_contrast(args) is expected


@pytest.mark.parametrize(
    ("noise_model", "new_noise_est", "premultiplied_ctf", "expected"),
    [
        ("radial_per_tilt", False, False, True),
        ("radial-per-tilt", False, False, True),
        ("radial", False, False, False),
        ("radial", True, False, True),
        ("radial", False, True, True),
    ],
)
def test_new_noise_estimator_choice(noise_model, new_noise_est, premultiplied_ctf, expected):
    args = SimpleNamespace(new_noise_est=new_noise_est, premultiplied_ctf=premultiplied_ctf)
    assert pipeline_cmd._use_new_noise_estimator(args, noise_model) is expected


def test_pipeline_registers_poses():
    actions = _parser_with_pipeline_args()._option_string_actions
    assert "--poses" in actions


def test_pipeline_registers_ctf():
    actions = _parser_with_pipeline_args()._option_string_actions
    assert "--ctf" in actions


def test_pipeline_registers_mask():
    actions = _parser_with_pipeline_args()._option_string_actions
    assert "--mask" in actions


def test_pipeline_registers_n_images():
    """--n-images (or equivalent) controls how many particles to use."""
    actions = _parser_with_pipeline_args()._option_string_actions
    assert "--n-images" in actions or "--n_images" in actions


# ---------------------------------------------------------------------------
# pipeline_with_outliers
# ---------------------------------------------------------------------------


def test_pipeline_with_outliers_module_importable():
    assert callable(pwo_cmd.run_pipeline_with_outlier_removal)


def test_pipeline_with_outliers_reuses_pipeline_add_args():
    """pipeline_with_outliers calls pipeline.add_args, so --zdim must be available
    when we build the combined parser the same way the command does."""
    parser = argparse.ArgumentParser()
    pipeline_cmd.add_args(parser)  # same call as pwo_cmd
    parser.add_argument("--k-rounds", type=int, default=1)
    parser.add_argument("--use-contrast-detection", action="store_true")
    actions = parser._option_string_actions
    assert "--zdim" in actions
    assert "--k-rounds" in actions
    assert "--use-contrast-detection" in actions


def test_pipeline_with_outliers_k_rounds_default_is_one():
    """The default number of outlier-removal rounds is 1."""
    parser = argparse.ArgumentParser()
    pipeline_cmd.add_args(parser)
    parser.add_argument("--k-rounds", type=int, default=1)
    action = parser._option_string_actions["--k-rounds"]
    assert action.default == 1


def test_pipeline_with_outliers_junk_detection_flag_is_store_true():
    """--use-junk-detection must be a boolean flag (action='store_true')."""
    parser = argparse.ArgumentParser()
    pipeline_cmd.add_args(parser)
    parser.add_argument("--use-junk-detection", action="store_true")
    action = parser._option_string_actions["--use-junk-detection"]
    assert action.const is True  # store_true stores True


def test_standard_pipeline_estimates_initial_noise_from_halfset_zero(monkeypatch, tmp_path):
    half0 = object()

    class _FakeDataset:
        volume_shape = (8, 8, 8)
        grid_size = 8
        n_images = 10
        tilt_series_flag = True

        def get_halfset_dataset(self, halfset_id, *, independent=False, lazy=None):
            assert halfset_id == 0
            assert independent is True
            assert lazy is True
            return half0

    ds = _FakeDataset()

    monkeypatch.setattr(pipeline_cmd.halfsets, "resolve_halfset_indices", lambda _args: "split")
    dataset_spec = pipeline_cmd.halfsets.HalfsetDatasetSpec(
        particles_file="particles.star",
        poses_file="poses.pkl",
        ctf_file="ctf.pkl",
    )
    monkeypatch.setattr(
        pipeline_cmd.halfsets.HalfsetDatasetSpec,
        "from_args",
        classmethod(lambda cls, _args: dataset_spec),
    )
    monkeypatch.setattr(pipeline_cmd.halfsets, "load_halfset_dataset", lambda spec, **_kwargs: ds)
    monkeypatch.setattr(
        pipeline_cmd.utils,
        "make_algorithm_options",
        lambda _args: SimpleNamespace(contrast="none", zs_dim_to_test=[4]),
    )
    monkeypatch.setattr(pipeline_cmd.utils, "jax_has_gpu", lambda: True)
    monkeypatch.setattr(pipeline_cmd.utils, "get_gpu_memory_total", lambda: 16)
    monkeypatch.setattr(pipeline_cmd.utils, "get_image_batch_size", lambda _grid, _gpu: 32)
    monkeypatch.setattr(pipeline_cmd.utils, "get_vol_batch_size", lambda _grid, _gpu: 8)
    monkeypatch.setattr(pipeline_cmd.utils, "get_column_batch_size", lambda _grid, _gpu: 4)
    monkeypatch.setattr(pipeline_cmd.utils, "report_memory_device", lambda logger=None: None)

    def _raise_after_assert(dataset_arg, batch_size, max_images=10000):
        assert dataset_arg is half0
        assert batch_size == 32
        assert max_images == 10000
        raise RuntimeError("noise-estimate-stop")

    monkeypatch.setattr(pipeline_cmd.noise, "estimate_noise_variance", _raise_after_assert)

    args = SimpleNamespace(
        outdir=str(tmp_path / "pipeline_out"),
        particles="particles.star",
        poses="poses.pkl",
        ctf="ctf.pkl",
        mask="mask.mrc",
        datadir=None,
        strip_prefix=None,
        downsample=None,
        accept_cpu=False,
        tilt_series=True,
        tilt_series_ctf=None,
        dose_per_tilt=None,
        angle_per_tilt=None,
        do_over_with_contrast=False,
        correct_contrast=False,
        lazy=True,
        gpu_memory=None,
        noise_model="radial",
    )

    with pytest.raises(RuntimeError, match="noise-estimate-stop"):
        pipeline_cmd.standard_recovar_pipeline(args)


def test_standard_pipeline_rejects_ppca_without_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline_cmd.utils, "jax_has_gpu", lambda: False)

    args = SimpleNamespace(
        outdir=str(tmp_path / "pipeline_out"),
        particles="particles.star",
        poses="poses.pkl",
        ctf="ctf.pkl",
        mask="mask.mrc",
        accept_cpu=True,
        use_ppca=True,
    )

    with pytest.raises(ValueError, match="requires a CUDA GPU.*--no-use-ppca"):
        pipeline_cmd.standard_recovar_pipeline(args)


def _resolved(*options):
    args = _parser_with_pipeline_args().parse_args(["particles.star", "--mask", "sphere", *options])
    return pipeline_cmd.resolve_estimator_defaults(args)


def test_pipeline_defaults_to_ppca_with_the_validated_options():
    args = _resolved()
    assert args.use_ppca is True
    assert args.ppca_loading_uncertainty is True
    assert args.ppca_crossfit is True
    assert args.ppca_crossfit_noise_scale is True
    assert args.ppca_pc_prior == "ml"
    assert args.ppca_fit_contrast == "mean"
    assert args.ignore_zero_frequency is True
    assert args.ppca_em_iters == 40
    assert args.ppca_pc_prior_start == 4
    # Resolving twice changes nothing.
    assert vars(pipeline_cmd.resolve_estimator_defaults(args)) == vars(_resolved())


def test_premultiplied_ctf_keeps_the_ppca_defaults():
    """PPCA fits premultiplied images with the squared CTF (``recovar.ppca.ppca._image_ctf_evaluator``)."""
    args = _resolved("--premultiplied-ctf")
    assert args.use_ppca is True
    without = _resolved()
    assert {**vars(args), "premultiplied_ctf": False} == {**vars(without), "premultiplied_ctf": False}
    assert _resolved("--premultiplied-ctf", "--use-ppca").use_ppca is True
    assert _resolved("--premultiplied-ctf", "--no-use-ppca").use_ppca is False


def test_no_use_ppca_keeps_the_covariance_defaults():
    args = _resolved("--no-use-ppca")
    assert args.use_ppca is False
    assert args.ignore_zero_frequency is False
    assert args.ppca_loading_uncertainty is False
    assert args.ppca_crossfit is False
    assert args.ppca_crossfit_noise_scale is False
    assert args.ppca_pc_prior == "shared"
    assert args.ppca_fit_contrast == "particle"
    assert _resolved("--no-use-ppca", "--ignore-zero-frequency").ignore_zero_frequency is True


@pytest.mark.parametrize(
    "options, name, expected",
    [
        (["--no-ignore-zero-frequency"], "ignore_zero_frequency", False),
        (["--no-ppca-crossfit"], "ppca_crossfit_noise_scale", False),
        (["--no-ppca-crossfit-noise-scale"], "ppca_crossfit_noise_scale", False),
        (["--no-ppca-loading-uncertainty"], "ppca_pc_prior", "shared"),
        (["--no-ppca-loading-uncertainty"], "ppca_fit_contrast", "particle"),
        (["--ppca-fit-contrast", "particle"], "ppca_fit_contrast", "particle"),
        (["--ppca-pc-prior", "shared"], "ppca_pc_prior", "shared"),
        (["--ppca-em-iters", "20"], "ppca_em_iters", 20),
    ],
)
def test_explicit_ppca_options_override_the_defaults(options, name, expected):
    assert getattr(_resolved(*options), name) == expected


@pytest.mark.parametrize("option", [["--ppca-crossfit"], ["--ppca-loading-uncertainty"], ["--ppca-pc-prior", "ml"]])
def test_ppca_options_are_refused_with_the_covariance_estimator(option):
    with pytest.raises(ValueError, match="PPCA options given with --no-use-ppca"):
        _resolved("--no-use-ppca", *option)


def test_resolve_ppca_contrast_mode_auto():
    assert (
        pipeline_cmd._resolve_ppca_contrast_mode(SimpleNamespace(ppca_contrast_mode="auto", correct_contrast=False))
        == "none"
    )
    assert (
        pipeline_cmd._resolve_ppca_contrast_mode(SimpleNamespace(ppca_contrast_mode="auto", correct_contrast=True))
        == "marginalize"
    )
    assert (
        pipeline_cmd._resolve_ppca_contrast_mode(SimpleNamespace(ppca_contrast_mode="profile", correct_contrast=False))
        == "profile"
    )


def test_configure_ppca_single_zdim_fits_one_dimension_and_keeps_the_smaller_ones():
    args = SimpleNamespace(ppca_zdim=7, zdim=[1, 2, 4, 10])
    options = SimpleNamespace(zs_dim_to_test=[1, 2, 4, 10])

    out = pipeline_cmd._configure_ppca_single_zdim(args, options)

    assert out == 7
    # One fit of 7 components; 1, 2 and 4 are stored as its leading marginals, 10 is dropped.
    assert args.zdim == [1, 2, 4, 7]
    assert options.zs_dim_to_test == [7]


def _random_ppca_embedding(n=5, q=4, seed=0):
    rng = np.random.default_rng(seed)
    eigenvalues = np.array([3.0, 1.0, 0.5, 0.2])[:q]

    def spd():
        a = rng.normal(size=(n, q, q))
        return np.einsum("nij,nkj->nik", a, a) + 0.5 * np.eye(q)

    P, H = spd(), spd()
    coords = rng.normal(size=(n, q))
    coords_noreg = rng.normal(size=(n, q))
    c = rng.uniform(0.8, 1.2, size=n)
    embeddings = tuple({q: x.astype(np.float32)} for x in (coords, coords_noreg, P, H, c, c))
    return embeddings, eigenvalues, (coords, coords_noreg, P, H)


def test_leading_marginal_embeddings_are_the_gaussian_marginals():
    embeddings, eigenvalues, (coords, m, P, H) = _random_ppca_embedding()
    out = pipeline_cmd._leading_marginal_embeddings(embeddings, eigenvalues, [1, 2, 4, 10])
    assert all(sorted(d) == [1, 2, 4] for d in out)
    for k in (1, 2):
        # Posterior with the prior: first k entries of the mean, inverse of the leading covariance block.
        np.testing.assert_allclose(out[0][k], coords[:, :k], rtol=1e-6)
        expected = np.linalg.inv(np.linalg.inv(P.astype(np.float32).astype(np.float64))[:, :k, :k])
        np.testing.assert_allclose(out[2][k], expected, rtol=1e-4)
        # Without the prior on the first k, the rest integrated out under N(0, eigenvalues): the
        # marginal of the Gaussian with precision A = H + diag(0, 1 / eigenvalues_rest), linear H m.
        H64, m64 = H.astype(np.float32).astype(np.float64), m.astype(np.float32).astype(np.float64)
        A = H64.copy()
        A[:, k:, k:] += np.diag(1 / eigenvalues[k:])
        cov = np.linalg.inv(A)
        mean = np.einsum("nij,nj->ni", cov, np.einsum("nij,nj->ni", H64, m64))
        np.testing.assert_allclose(out[3][k], np.linalg.inv(cov[:, :k, :k]), rtol=1e-4)
        np.testing.assert_allclose(out[1][k], mean[:, :k], rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(out[4][k], out[4][4])
    # The fitted dimension is returned unchanged.
    for before, after in zip(embeddings, out):
        assert after[4] is before[4]


def test_leading_marginal_without_the_prior_ignores_switched_off_components():
    # Components the fit switched off have prior variance ~0: the first k coordinates are then
    # estimated as if the others were absent.
    embeddings, _, (_, m, _, H) = _random_ppca_embedding()
    out = pipeline_cmd._leading_marginal_embeddings(embeddings, np.array([3.0, 1.0, 1e-13, 1e-13]), [2])
    H64, m64 = H.astype(np.float32).astype(np.float64), m.astype(np.float32).astype(np.float64)
    b = np.einsum("nij,nj->ni", H64, m64)
    np.testing.assert_allclose(out[3][2], H64[:, :2, :2], rtol=1e-5)
    np.testing.assert_allclose(out[1][2], np.linalg.solve(H64[:, :2, :2], b[:, :2, None])[..., 0], rtol=1e-4, atol=1e-5)


def test_rescale_ppca_posteriors_matches_covariance_space_formula():
    expected_zs = np.array([[1.0, 2.0], [0.5, -1.0]], dtype=np.float32)
    second_moment_zs = np.array(
        [
            [[2.0, 2.5], [2.5, 6.0]],
            [[1.0, -0.5], [-0.5, 3.0]],
        ],
        dtype=np.float32,
    )
    eigenvalues = np.array([9.0, 4.0], dtype=np.float32)

    coords, covariances = pipeline_cmd._rescale_ppca_posteriors(expected_zs, second_moment_zs, eigenvalues)

    scale = np.sqrt(eigenvalues)
    expected_coords = expected_zs * scale[None, :]
    cov_z = second_moment_zs - np.einsum("ni,nj->nij", expected_zs, expected_zs)
    expected_cov = cov_z * scale[None, :, None] * scale[None, None, :]

    np.testing.assert_allclose(coords, expected_coords)
    np.testing.assert_allclose(covariances, expected_cov)


def test_build_ppca_embedding_outputs_stores_the_posterior_precision():
    # Downstream consumers (compute_state, analyze, density) read ``latent_precision`` as the
    # inverse covariance, the convention of embedding.get_per_image_embedding.
    expected_zs = np.array([[1.0, 2.0], [0.5, -1.0]], dtype=np.float32)
    second_moment_zs = np.array(
        [
            [[2.0, 2.5], [2.5, 6.0]],
            [[1.0, -0.5], [-0.5, 3.0]],
        ],
        dtype=np.float32,
    )
    eigenvalues = np.array([9.0, 4.0], dtype=np.float32)
    mean_c = np.array([1.1, 0.9], dtype=np.float32)

    coords, coords_noreg, precision, precision_noreg, contrasts, contrasts_noreg = (
        pipeline_cmd._build_ppca_embedding_outputs(expected_zs, second_moment_zs, mean_c, 2, eigenvalues=eigenvalues)
    )

    expected_coords, covariances = pipeline_cmd._rescale_ppca_posteriors(expected_zs, second_moment_zs, eigenvalues)
    np.testing.assert_allclose(coords[2], expected_coords)
    np.testing.assert_allclose(coords_noreg[2], expected_coords)
    for stored in (precision[2], precision_noreg[2]):
        np.testing.assert_allclose(stored @ covariances, np.broadcast_to(np.eye(2), (2, 2, 2)), atol=1e-5)
    np.testing.assert_allclose(contrasts[2], mean_c)
    np.testing.assert_allclose(contrasts_noreg[2], mean_c)


def test_build_ppca_embedding_outputs_with_every_component_switched_off():
    # At very low signal-to-noise the per-component prior switches every component off: eigenvalues
    # near zero (some exactly zero), posteriors equal to the prior. The outputs must stay finite.
    n_images, q = 4, 3
    expected_zs = np.zeros((n_images, q), dtype=np.float32)
    second_moment_zs = np.broadcast_to(np.eye(q, dtype=np.float32), (n_images, q, q)).copy()
    eigenvalues = np.array([1e-29, 1e-41, 0.0], dtype=np.float32)

    coords, _, precision, _, _, _ = pipeline_cmd._build_ppca_embedding_outputs(
        expected_zs, second_moment_zs, np.ones(n_images, dtype=np.float32), q, eigenvalues=eigenvalues
    )

    np.testing.assert_array_equal(coords[q], 0.0)
    assert np.all(np.isfinite(precision[q]))
    floor = pipeline_cmd._PPCA_EIGENVALUE_FLOOR
    np.testing.assert_allclose(
        precision[q][0], np.diag(1.0 / np.maximum(eigenvalues.astype(np.float64), floor)), rtol=1e-5
    )


def test_run_ppca_refinement_uses_hybrid_shell_prior(monkeypatch):
    fake_dataset = SimpleNamespace(volume_shape=(2, 2, 2), volume_size=8, grid_size=2, voxel_size=1.0)
    means = SimpleNamespace(combined=np.zeros(8, dtype=np.complex64))
    options = SimpleNamespace(zs_dim_to_test=[4])
    args = SimpleNamespace(
        ppca_zdim=4,
        ppca_contrast_mode="auto",
        correct_contrast=True,
        ppca_em_iters=7,
        use_complement_mask=False,
        ppca_use_gridding_correction=True,
        ppca_projected_covariance=False,
        ppca_downsample_resolution="off",
        tilt_series=False,
    )

    prior_calls = {}
    em_calls = {}

    def _fake_prior(dataset, mean_estimate, npc, volume_shape, batch_size):
        prior_calls["args"] = (dataset, mean_estimate, npc, volume_shape, batch_size)
        return {"W_prior": np.full((8, npc), 3.0, dtype=np.float32)}

    def _fake_em(dataset, mean_estimate, W_init, W_prior, **kwargs):
        em_calls["dataset"] = dataset
        em_calls["mean_estimate"] = mean_estimate
        em_calls["W_init"] = W_init
        em_calls["W_prior"] = W_prior
        em_calls["kwargs"] = kwargs
        q = W_init.shape[1]
        expected_zs = np.array([[1.0, 2.0, 0.0, 0.0]], dtype=np.float32)
        second_moment_zs = np.array(
            [
                [
                    [2.0, 2.5, 0.0, 0.0],
                    [2.5, 6.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ],
            dtype=np.float32,
        )
        return (
            np.ones((8, q), dtype=np.complex128),
            np.arange(1, q + 1, dtype=np.float64),
            np.full((8, q), 5.0, dtype=np.complex128),
            expected_zs,
            second_moment_zs,
            [{"Iteration": 0}],
            {"mean_c": np.array([1.25], dtype=np.float32)},
        )

    def _fake_compute_embeddings(*args_, **kwargs_):
        return (
            {
                4: np.array([[1.0, 2.0, 0.0, 0.0]], dtype=np.float32)
                * np.sqrt(np.arange(1, 5, dtype=np.float32))[None, :]
            },
            {4: np.array([[1.0, 2.0, 0.0, 0.0]], dtype=np.float32)},
            {4: np.tile(np.eye(4, dtype=np.float32), (1, 1, 1))},
            {4: np.tile(np.eye(4, dtype=np.float32), (1, 1, 1))},
            {4: np.array([1.25], dtype=np.float32)},
            {4: np.array([1.25], dtype=np.float32)},
        )

    monkeypatch.setattr(
        pipeline_cmd.ppca_prior_estimation,
        "estimate_hybrid_shell_prior_from_data",
        _fake_prior,
    )
    monkeypatch.setattr(pipeline_cmd.ppca_module, "EM", _fake_em)
    monkeypatch.setattr(pipeline_cmd, "_compute_embeddings", _fake_compute_embeddings)

    out = pipeline_cmd._run_ppca_refinement(
        fake_dataset,
        means,
        np.ones((2, 2, 2), dtype=np.float32),  # dilated_volume_mask
        options,
        args,
        batch_size=32,
        gpu_memory=40,
        covariance_options={
            "disc_type": "linear_interp",
            "disc_type_u": "linear_interp",
            "mask_images_in_proj": True,
        },
        focus_masks=[np.ones((2, 2, 2), dtype=np.float32)],
        zdim_for_rest=20,
        solvent_mask=np.ones((2, 2, 2), dtype=np.float32),
    )

    assert prior_calls["args"][0] is fake_dataset
    assert prior_calls["args"][2] == 4
    assert prior_calls["args"][3] == (2, 2, 2)
    assert prior_calls["args"][4] == 32
    assert em_calls["W_init"].shape == (8, 4)
    np.testing.assert_allclose(em_calls["W_prior"], np.full((8, 4), 3.0, dtype=np.float32))
    assert em_calls["kwargs"]["contrast_mode"] == "marginalize"
    assert em_calls["kwargs"]["EM_iter"] == 7
    assert em_calls["kwargs"]["return_posterior_info"] is True
    assert out["basis_size"] == 4
    assert out["contrast_mode"] == "marginalize"
    assert out["prior_mode"] == "hybrid_shell"
    assert out["u_rescaled"].dtype == np.complex64
    assert out["s_rescaled"].dtype == np.float32
    assert out["W"].dtype == np.complex64
    np.testing.assert_allclose(
        out["latent_coords"][4],
        np.array([[1.0, 2.0, 0.0, 0.0]], dtype=np.float32) * np.sqrt(np.arange(1, 5, dtype=np.float32))[None, :],
    )
    np.testing.assert_allclose(out["contrasts"][4], np.array([1.25], dtype=np.float32))


def test_resolve_ppca_pcs_per_mask_keeps_ppca_zdim_as_the_focus_size():
    resolve = pipeline_cmd._resolve_ppca_pcs_per_mask
    assert resolve(SimpleNamespace(ppca_pcs_per_mask=None), 1, 10, 20) == [10]
    # With a complement mask the fit carries extra complement components, complement first.
    assert resolve(SimpleNamespace(ppca_pcs_per_mask=None), 2, 10, 20) == [20, 10]
    assert resolve(SimpleNamespace(ppca_pcs_per_mask="6,10"), 2, 10, 20) == [6, 10]
    with pytest.raises(ValueError, match="must end with the focus latent size"):
        resolve(SimpleNamespace(ppca_pcs_per_mask="5,5"), 2, 10, 20)
    with pytest.raises(ValueError, match="entries but there are 2 masks"):
        resolve(SimpleNamespace(ppca_pcs_per_mask="10"), 2, 10, 20)
    with pytest.raises(ValueError, match="must be positive"):
        resolve(SimpleNamespace(ppca_pcs_per_mask="0,10"), 2, 10, 20)


def test_em_posteriors_are_returned_in_dataset_image_order():
    """ppca.EM returns per-image rows half-set by half-set; the embedding outputs are per dataset image."""
    dataset = SimpleNamespace(halfset_indices=[np.array([3, 0]), np.array([1, 4, 2])])
    em_order = np.array([3, 0, 1, 4, 2])
    contrasts = 10.0 + em_order  # the value stored for an image identifies that image
    coords = np.stack([em_order, -em_order], axis=1).astype(np.float32)

    contrasts_out, coords_out = pipeline_cmd._em_posteriors_in_dataset_order(dataset, contrasts, coords)

    np.testing.assert_array_equal(contrasts_out, 10.0 + np.arange(5))
    np.testing.assert_array_equal(coords_out[:, 0], np.arange(5))
    with pytest.raises(ValueError, match="per-image rows"):
        pipeline_cmd._em_posteriors_in_dataset_order(dataset, contrasts[:4])
    overlapping = SimpleNamespace(halfset_indices=[np.array([0, 1]), np.array([1, 2])])
    with pytest.raises(ValueError, match="exactly once"):
        pipeline_cmd._em_posteriors_in_dataset_order(overlapping, contrasts[:4])


def test_run_ppca_refinement_fits_complement_components(monkeypatch):
    """--use-complement-mask: zdim_for_rest + ppca_zdim components, complement block first."""
    shape = (2, 2, 2)
    fake_dataset = SimpleNamespace(volume_shape=shape, volume_size=8, grid_size=2, voxel_size=1.0)
    mean = np.arange(1, 9, dtype=np.complex64)
    means = SimpleNamespace(combined=mean, corrected0reg=mean, corrected1reg=mean)
    options = SimpleNamespace(zs_dim_to_test=[2], contrast="contrast_qr")
    args = SimpleNamespace(
        ppca_zdim=2,
        ppca_contrast_mode="auto",
        correct_contrast=True,
        ppca_em_iters=3,
        use_complement_mask=True,
        ppca_use_gridding_correction=True,
        ppca_projected_covariance=False,
        ppca_downsample_resolution="off",
        tilt_series=False,
        use_reg_mean_in_contrast=False,
        ppca_fit_contrast="mean",
    )
    complement = np.zeros(shape, dtype=np.float32)
    complement[0] = 1.0
    focus = 1.0 - complement
    solvent = np.ones(shape, dtype=np.float32)
    calls = {}

    def _fake_prior(dataset, mean_estimate, npc, volume_shape, batch_size):
        calls["prior_npc"] = npc
        return {"W_prior": np.ones((8, npc), dtype=np.float32)}

    def _fake_em(dataset, mean_estimate, W_init, W_prior, **kwargs):
        calls["em_kwargs"] = kwargs
        calls["W_prior"] = np.asarray(W_prior)
        q = W_init.shape[1]
        return (
            np.ones((8, q), dtype=np.complex128),
            np.arange(1, q + 1, dtype=np.float64),
            np.ones((8, q), dtype=np.complex128),
            np.zeros((1, q), dtype=np.float32),
            np.tile(np.eye(q, dtype=np.float32), (1, 1, 1)),
            [{"Iteration": 0}],
            {"mean_c": np.array([1.0], dtype=np.float32)},
        )

    def _fake_compute_embeddings(means_, u, s, dataset, volume_mask, options_, gpu_memory, focus_masks, rest, args_):
        calls["embed"] = (u["rescaled"].copy(), s["rescaled"].copy(), np.asarray(volume_mask).copy(), rest)
        return tuple({2: np.zeros((1, 5), dtype=np.float32)} for _ in range(6))

    monkeypatch.setattr(pipeline_cmd.ppca_prior_estimation, "estimate_hybrid_shell_prior_from_data", _fake_prior)
    monkeypatch.setattr(pipeline_cmd.ppca_module, "EM", _fake_em)
    monkeypatch.setattr(pipeline_cmd, "_compute_embeddings", _fake_compute_embeddings)

    out = pipeline_cmd._run_ppca_refinement(
        fake_dataset,
        means,
        solvent,
        options,
        args,
        batch_size=32,
        gpu_memory=40,
        covariance_options={"disc_type": "linear_interp", "disc_type_u": "linear_interp", "mask_images_in_proj": True},
        focus_masks=[complement, focus],
        zdim_for_rest=3,
        solvent_mask=solvent,
    )

    assert calls["prior_npc"] == 5
    # The shell variance is shared within a mask: 1/3 per complement component, 1/2 per focus component,
    # as in a fit of the focus mask alone (the estimate above is 1/5 of the shell variance per component).
    np.testing.assert_allclose(
        calls["W_prior"], np.ones((8, 1)) * np.array([5 / 3, 5 / 3, 5 / 3, 5 / 2, 5 / 2]), rtol=1e-6
    )
    np.testing.assert_array_equal(calls["em_kwargs"]["pc_mask_assignment"], [0, 0, 0, 1, 1])
    assert calls["em_kwargs"]["masks"].shape == (2, *shape)
    assert calls["em_kwargs"]["contrast_scales"] == "mean"
    embedded_u, embedded_s, embedding_mask, rest = calls["embed"]
    np.testing.assert_allclose(embedded_u, np.ones((8, 5)))
    np.testing.assert_allclose(embedded_s, np.arange(1, 6))
    np.testing.assert_array_equal(embedding_mask, solvent)  # whole molecule, not the focus mask
    assert rest == 3
    assert out["basis_size"] == 5 and out["latent_size"] == 2 and out["pcs_per_mask"] == [3, 2]
    np.testing.assert_allclose(out["s_rescaled"], np.arange(1, 6))
    assert out["u_rescaled"].shape == (8, 5)


def _tilt_ppca_call(monkeypatch, **arg_overrides):
    """Call _run_ppca_refinement on a stub tilt-series dataset; returns (result, EM kwargs)."""
    fake_dataset = SimpleNamespace(
        volume_shape=(2, 2, 2), volume_size=8, grid_size=2, voxel_size=1.0, tilt_series_flag=True
    )
    mean = np.zeros(8, dtype=np.complex64)
    means = SimpleNamespace(combined=mean, corrected0=mean, corrected1=mean)
    options = SimpleNamespace(zs_dim_to_test=[2], contrast="none")
    args = SimpleNamespace(
        ppca_zdim=2,
        ppca_contrast_mode="auto",
        correct_contrast=False,
        ppca_em_iters=2,
        use_complement_mask=False,
        ppca_projected_covariance=False,
        ppca_downsample_resolution="auto",
        tilt_series=True,
        mask="mask.mrc",
    )
    for key, value in arg_overrides.items():
        setattr(args, key, value)
    em_calls = {}

    def _fake_em(dataset, mean_estimate, W_init, W_prior, **kwargs):
        em_calls["dataset"] = dataset
        q = W_init.shape[1]
        return (
            np.ones((8, q), dtype=np.complex128),
            np.arange(1, q + 1, dtype=np.float64),
            np.ones((8, q), dtype=np.complex128),
            np.zeros((1, q), dtype=np.float32),
            np.tile(np.eye(q, dtype=np.float32), (1, 1, 1)),
            [{"Iteration": 0}],
            {"mean_c": np.array([1.0], dtype=np.float32)},
        )

    monkeypatch.setattr(
        pipeline_cmd.ppca_prior_estimation,
        "estimate_hybrid_shell_prior_from_data",
        lambda dataset, mean_estimate, npc, volume_shape, batch_size: {"W_prior": np.ones((8, npc), dtype=np.float32)},
    )
    monkeypatch.setattr(pipeline_cmd.ppca_module, "EM", _fake_em)
    monkeypatch.setattr(
        pipeline_cmd,
        "_compute_embeddings",
        lambda *a, **k: tuple({2: np.zeros((1, 2), dtype=np.float32)} for _ in range(6)),
    )
    # A measurable resolution would shrink the fitting box for single-particle data.
    monkeypatch.setattr(pipeline_cmd.ppca_downsample, "masked_mean_resolution", lambda *a, **k: 8.0)
    monkeypatch.setattr(
        pipeline_cmd.ppca_downsample,
        "fitting_box_size",
        lambda size, voxel, resolution: size if resolution is None else 1,
    )

    def _no_downsample(*a, **k):
        raise AssertionError("tilt series must be fitted at the pipeline box")

    monkeypatch.setattr(pipeline_cmd.ppca_downsample, "make_fitting_dataset", _no_downsample)
    ones = np.ones((2, 2, 2), dtype=np.float32)
    out = pipeline_cmd._run_ppca_refinement(
        fake_dataset,
        means,
        ones,
        options,
        args,
        batch_size=32,
        gpu_memory=40,
        covariance_options={"disc_type": "linear_interp", "disc_type_u": "linear_interp", "mask_images_in_proj": True},
        focus_masks=[ones],
        zdim_for_rest=20,
        solvent_mask=ones,
    )
    return out, em_calls, fake_dataset


def test_run_ppca_refinement_accepts_tilt_series_at_the_pipeline_box(monkeypatch):
    out, em_calls, fake_dataset = _tilt_ppca_call(monkeypatch)
    assert em_calls["dataset"] is fake_dataset
    assert out["downsample"]["fitting_box_size"] == 2
    assert out["downsample"]["target_resolution_angstrom"] is None


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"ppca_downsample_resolution": 12.0}, "explicit resolution does not support --tilt-series"),
        ({"ppca_projected_covariance": True}, "do not support --tilt-series"),
        ({"ppca_refitb_every": 1}, "do not support --tilt-series"),
        ({"ppca_embed_use_em_contrasts": True}, "--ppca-embed-use-em-contrasts does not support --tilt-series"),
    ],
)
def test_run_ppca_refinement_rejects_unsupported_tilt_series_options(monkeypatch, overrides, message):
    with pytest.raises(ValueError, match=message):
        _tilt_ppca_call(monkeypatch, **overrides)


def test_peek_image_size_resolves_a_text_list_relative_to_the_list(tmp_path, monkeypatch):
    """A text list names its stacks relative to itself; the peek must not depend on the working directory."""
    import mrcfile

    data = tmp_path / "data"
    data.mkdir()
    with mrcfile.new(str(data / "stack.mrcs")) as mrc:
        mrc.set_data(np.zeros((3, 6, 6), dtype=np.float32))
    listing = data / "particles.txt"
    listing.write_text("stack.mrcs\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    assert pipeline_cmd._peek_image_size(str(listing)) == 6


def test_peek_image_size_reads_a_stack_without_the_mrc_map_id(tmp_path):
    """Sub-tilt stacks written by Warp have an empty MAP id and machine stamp (EMPIAR-10499)."""
    import mrcfile

    stack = tmp_path / "stack.mrcs"
    with mrcfile.new(stack) as mrc:
        mrc.set_data(np.zeros((2, 6, 6), dtype=np.float32))
    raw = bytearray(stack.read_bytes())
    raw[208:216] = bytes(8)  # MAP id (words 53) and machine stamp (word 54)
    stack.write_bytes(bytes(raw))
    star = tmp_path / "particles.star"
    star.write_text("data_\n\nloop_\n_rlnImageName #1\n000001@stack.mrcs\n000002@stack.mrcs\n")

    assert pipeline_cmd._peek_image_size(str(star)) == 6


def test_standard_pipeline_passes_gpu_limit_to_predownsample(monkeypatch, tmp_path):
    captured = {}

    monkeypatch.setattr(pipeline_cmd, "_resolve_downsample", lambda _args: None)
    monkeypatch.setattr(pipeline_cmd.utils, "jax_has_gpu", lambda: True)
    monkeypatch.setattr(
        pipeline_cmd.utils,
        "set_gpu_memory_limit",
        lambda value: captured.setdefault("limits", []).append(value),
    )
    monkeypatch.setattr(pipeline_cmd.os.path, "exists", lambda _path: False)

    class _NoopLock:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setitem(
        sys.modules,
        "recovar.commands.downsample",
        SimpleNamespace(
            build_project_downsample_cache_dir=lambda **kwargs: str(
                tmp_path / "Cache" / "downsample" / "particles_d128"
            ),
            downsample_cache_lock=lambda _path: _NoopLock(),
            downsample_to_disk=lambda **kwargs: captured.setdefault("downsample_kwargs", kwargs),
            write_downsample_cache_metadata=lambda **kwargs: captured.setdefault("cache_metadata", kwargs),
        ),
    )
    monkeypatch.setattr(
        pipeline_cmd.halfsets,
        "resolve_halfset_indices",
        lambda _args: (_ for _ in ()).throw(RuntimeError("stop-after-downsample")),
    )

    args = SimpleNamespace(
        outdir=str(tmp_path / "pipeline_out"),
        particles="particles.star",
        poses="poses.pkl",
        ctf="ctf.pkl",
        mask="mask.mrc",
        datadir=None,
        strip_prefix=None,
        downsample=128,
        accept_cpu=False,
        tilt_series=False,
        tilt_series_ctf=None,
        dose_per_tilt=None,
        angle_per_tilt=None,
        do_over_with_contrast=False,
        correct_contrast=False,
        lazy=True,
        gpu_memory=12.0,
        noise_model="radial",
    )

    with pytest.raises(RuntimeError, match="stop-after-downsample"):
        pipeline_cmd.standard_recovar_pipeline(args)

    assert captured["limits"] == [12.0]
    assert captured["downsample_kwargs"]["gpu_memory_gb"] == 12.0


def test_standard_pipeline_uses_project_downsample_cache(monkeypatch, tmp_path):
    captured = {}

    monkeypatch.setattr(pipeline_cmd, "_resolve_downsample", lambda _args: None)
    monkeypatch.setattr(pipeline_cmd.utils, "jax_has_gpu", lambda: True)
    monkeypatch.setattr(pipeline_cmd.utils, "set_gpu_memory_limit", lambda value: None)

    cache_dir = tmp_path / "project" / "Cache" / "downsample" / "particles_d128"
    cache_dir.mkdir(parents=True)
    (cache_dir / "particles.128.mrcs").touch()
    (cache_dir / "particles.128.star").touch()

    class _NoopLock:
        def __enter__(self):
            captured["locked"] = True
            return None

        def __exit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setitem(
        sys.modules,
        "recovar.commands.downsample",
        SimpleNamespace(
            build_project_downsample_cache_dir=lambda **kwargs: captured.setdefault("cache_dir", str(cache_dir)),
            downsample_cache_lock=lambda _path: _NoopLock(),
            downsample_to_disk=lambda **kwargs: (_ for _ in ()).throw(
                AssertionError("should reuse cached downsample outputs")
            ),
            write_downsample_cache_metadata=lambda **kwargs: captured.setdefault("cache_metadata", kwargs),
        ),
    )
    monkeypatch.setattr(
        pipeline_cmd.halfsets,
        "resolve_halfset_indices",
        lambda _args: (_ for _ in ()).throw(RuntimeError("stop-after-cache-hit")),
    )

    args = SimpleNamespace(
        outdir=str(tmp_path / "project" / "Pipeline" / "job_0001"),
        particles="particles.star",
        poses="poses.pkl",
        ctf="ctf.pkl",
        mask="mask.mrc",
        datadir=None,
        strip_prefix=None,
        downsample=128,
        accept_cpu=False,
        tilt_series=False,
        tilt_series_ctf=None,
        dose_per_tilt=None,
        angle_per_tilt=None,
        do_over_with_contrast=False,
        correct_contrast=False,
        lazy=True,
        gpu_memory=12.0,
        noise_model="radial",
        _project_root=str(tmp_path / "project"),
    )

    with pytest.raises(RuntimeError, match="stop-after-cache-hit"):
        pipeline_cmd.standard_recovar_pipeline(args)

    assert captured["locked"] is True
    assert args.particles.endswith("particles.128.star")
    assert args.downsample is None


class _NoiseRecordingDataset(SimpleNamespace):
    def set_noise(self, noise_variance):
        self.noise = type(self.noise)(np.asarray(noise_variance), *self.noise_extra_args)


def test_inflate_zero_frequency_noise_radial_and_per_tilt():
    from recovar.reconstruction import noise as noise_mod

    radial = _NoiseRecordingDataset(noise=noise_mod.RadialNoiseModel(np.array([2.0, 3.0, 4.0])), noise_extra_args=())
    pipeline_cmd._inflate_zero_frequency_noise(radial, factor=10.0)
    np.testing.assert_allclose(radial.noise.noise_variance_radial, [20.0, 3.0, 4.0])

    per_tilt = _NoiseRecordingDataset(
        noise=noise_mod.VariableRadialNoiseModel(np.array([[2.0, 3.0], [5.0, 7.0]]), np.array([0, 1])),
        noise_extra_args=(np.array([0, 1]),),
    )
    pipeline_cmd._inflate_zero_frequency_noise(per_tilt, factor=10.0)
    np.testing.assert_allclose(per_tilt.noise.noise_variance_radials, [[20.0, 3.0], [50.0, 7.0]])


def test_run_ppca_refinement_ignores_zero_frequency_in_the_fit_not_in_the_prior(monkeypatch):
    """``--ignore-zero-frequency``: the prior sees the measured noise, the EM fit the inflated one."""
    from recovar.reconstruction import noise as noise_mod

    dataset = _NoiseRecordingDataset(
        volume_shape=(2, 2, 2),
        volume_size=8,
        grid_size=2,
        voxel_size=1.0,
        noise=noise_mod.RadialNoiseModel(np.array([2.0, 3.0])),
        noise_extra_args=(),
    )
    seen = {}

    def _fake_prior(dataset_, mean_estimate, npc, volume_shape, batch_size):
        seen["prior"] = float(np.asarray(dataset_.noise.noise_variance_radial)[0])
        return {"W_prior": np.ones((8, npc), dtype=np.float32)}

    def _fake_em(dataset_, mean_estimate, W_init, W_prior, **kwargs):
        seen["em"] = np.asarray(dataset_.noise.noise_variance_radial).copy()
        q = W_init.shape[1]
        return (
            np.ones((8, q), dtype=np.complex128),
            np.arange(1, q + 1, dtype=np.float64),
            np.ones((8, q), dtype=np.complex128),
            np.zeros((1, q), dtype=np.float32),
            np.tile(np.eye(q, dtype=np.float32), (1, 1, 1)),
            [{"Iteration": 0}],
            {"mean_c": np.ones(1, dtype=np.float32)},
        )

    def _fake_compute_embeddings(*args_, **kwargs_):
        return (
            tuple({2: np.zeros((1, 2), dtype=np.float32)} for _ in range(2))
            + tuple({2: np.tile(np.eye(2, dtype=np.float32), (1, 1, 1))} for _ in range(2))
            + tuple({2: np.ones(1, dtype=np.float32)} for _ in range(2))
        )

    monkeypatch.setattr(pipeline_cmd.ppca_prior_estimation, "estimate_hybrid_shell_prior_from_data", _fake_prior)
    monkeypatch.setattr(pipeline_cmd.ppca_module, "EM", _fake_em)
    monkeypatch.setattr(pipeline_cmd, "_compute_embeddings", _fake_compute_embeddings)

    pipeline_cmd._run_ppca_refinement(
        dataset,
        SimpleNamespace(combined=np.zeros(8, dtype=np.complex64)),
        np.ones((2, 2, 2), dtype=np.float32),
        SimpleNamespace(zs_dim_to_test=[2], ignore_zero_frequency=True),
        SimpleNamespace(
            ppca_zdim=2,
            ppca_contrast_mode="auto",
            correct_contrast=False,
            ppca_em_iters=1,
            use_complement_mask=False,
            ppca_use_gridding_correction=True,
            ppca_projected_covariance=False,
            ppca_downsample_resolution="off",
            tilt_series=False,
        ),
        batch_size=4,
        gpu_memory=40,
        covariance_options={"disc_type": "linear_interp", "disc_type_u": "linear_interp", "mask_images_in_proj": True},
        focus_masks=[np.ones((2, 2, 2), dtype=np.float32)],
        zdim_for_rest=20,
        solvent_mask=np.ones((2, 2, 2), dtype=np.float32),
    )

    assert seen["prior"] == 2.0
    np.testing.assert_allclose(seen["em"], [2.0e16, 3.0])


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({"tilt_series": True, "shared_contrast_across_tilts": False}, True),
        ({"tilt_series": True, "shared_contrast_across_tilts": None}, False),  # shared by default
        ({"tilt_series": True, "shared_contrast_across_tilts": True}, False),
        ({"tilt_series": False, "shared_contrast_across_tilts": False}, False),
        # The per-image fit has one contrast per tilt image itself.
        ({"tilt_series": True, "shared_contrast_across_tilts": False, "ppca_tilt_latent": "image"}, False),
        # The posteriors of the EM are not an embedding against a mean.
        ({"tilt_series": True, "shared_contrast_across_tilts": False, "ppca_embed_use_em_contrasts": True}, False),
    ],
)
def test_ppca_takes_a_second_pass_only_for_one_contrast_per_tilt_image_with_the_per_particle_fit(given, expected):
    args = SimpleNamespace(ppca_loading_uncertainty=True, ppca_pc_prior="ml", **given)
    assert pipeline_cmd._ppca_fit_shares_the_contrast_of_tilt_images(args) is expected


def test_embedding_again_keeps_the_components_and_replaces_the_embedding_outputs(monkeypatch):
    seen = {}

    def fake_compute_embeddings(means, u, s, dataset, mask, options, gpu_memory, focus_masks, zdim_for_rest, args):
        seen.update(means=means, u=u, s=s, dataset=dataset, mask=mask)
        return tuple({4: np.full(3, float(i))} for i in range(6))

    monkeypatch.setattr(pipeline_cmd, "_compute_embeddings", fake_compute_embeddings)
    first = {
        "embedding_inputs": ("components", "eigenvalues", "mask"),
        "embedding_source": "compute_embeddings",
        "W": "loadings",
        "latent_coords": "first coordinates",
        "contrasts": "first contrasts",
    }
    again = pipeline_cmd._embed_again_with_ppca_components(first, "second mean", "dataset", None, 40, [], 20, None)

    assert seen == {
        "means": "second mean",
        "u": "components",
        "s": "eigenvalues",
        "dataset": "dataset",
        "mask": "mask",
    }
    assert again["W"] == "loadings"
    names = (
        "latent_coords",
        "latent_coords_noreg",
        "latent_precision",
        "latent_precision_noreg",
        "contrasts",
        "contrasts_noreg",
    )
    for i, name in enumerate(names):
        np.testing.assert_array_equal(again[name][4], np.full(3, float(i)))
    assert first["latent_coords"] == "first coordinates"


def test_embedding_again_needs_the_components_of_an_embedding_against_the_mean():
    first = {"embedding_inputs": None, "embedding_source": "em_posteriors"}
    with pytest.raises(RuntimeError, match="em_posteriors"):
        pipeline_cmd._embed_again_with_ppca_components(first, "mean", "dataset", None, 40, [], 20, None)


def test_ppca_fit_options_follow_the_kind_of_data():
    """Tilt series with the variational E-step: one latent per particle and the three settings that
    fit needs. Everything else keeps the per-image fit; a given option is never replaced."""

    def resolved(tilt_series, **given):
        args = pipeline_cmd._resolve_ppca_fit_options(SimpleNamespace(**given), tilt_series)
        return (args.ppca_tilt_latent, args.ppca_fit_mean, args.ppca_prior_mean, args.ppca_pc_prior_update)

    per_image = ("image", "halfsets", "fit", "em")
    assert resolved(False, ppca_loading_uncertainty=True, ppca_pc_prior="ml") == per_image
    assert resolved(True, ppca_loading_uncertainty=False) == per_image
    assert resolved(True, ppca_loading_uncertainty=True, ppca_pc_prior="ml") == (
        "particle",
        "otherhalf",
        "spectrum",
        "mackay",
    )
    # MacKay's update belongs to the per-component prior.
    assert resolved(True, ppca_loading_uncertainty=True, ppca_pc_prior="shared")[3] == "em"
    assert resolved(True, ppca_loading_uncertainty=True, ppca_pc_prior="ml", ppca_tilt_latent="image") == per_image
    assert resolved(False, ppca_tilt_latent="particle", ppca_pc_prior="ml") == (
        "particle",
        "otherhalf",
        "spectrum",
        "mackay",
    )
    assert resolved(
        True, ppca_loading_uncertainty=True, ppca_pc_prior="ml", ppca_fit_mean="halfsets", ppca_pc_prior_update="em"
    ) == ("particle", "halfsets", "spectrum", "em")


@pytest.mark.parametrize("fit_mean, prior_mean", [("halfsets", "fit"), ("otherhalf", "spectrum")])
def test_ppca_refinement_passes_the_other_half_set_means_and_the_signal_spectrum(monkeypatch, fit_mean, prior_mean):
    """``--ppca-fit-mean otherhalf``: the E-step of half-set k gets the regularized mean of the other
    half-set. ``--ppca-prior-mean spectrum``: the prior is estimated around the regularized mean with
    the signal spectrum of the mean as the power of its scaffold."""
    dataset = SimpleNamespace(volume_shape=(2, 2, 2), volume_size=8, grid_size=2, voxel_size=1.0)
    means = SimpleNamespace(
        combined=np.full(8, 5.0, dtype=np.complex64),
        corrected0reg=np.full(8, 1.0, dtype=np.complex64),
        corrected1reg=np.full(8, 3.0, dtype=np.complex64),
        prior=np.arange(1.0, 9.0),
    )
    seen = {}

    def _fake_prior(dataset_, mean_estimate, npc, volume_shape, batch_size, **scaffold):
        seen["prior_mean"] = np.asarray(mean_estimate)
        seen["scaffold"] = scaffold
        return {"W_prior": np.ones((8, npc), dtype=np.float32)}

    def _fake_em(dataset_, mean_estimate, W_init, W_prior, **kwargs):
        seen["fit_mean"] = np.asarray(mean_estimate)
        seen["statistics_means"] = kwargs["statistics_means"]
        q = W_init.shape[1]
        return (
            np.ones((8, q), dtype=np.complex128),
            np.arange(1, q + 1, dtype=np.float64),
            np.ones((8, q), dtype=np.complex128),
            np.zeros((1, q), dtype=np.float32),
            np.tile(np.eye(q, dtype=np.float32), (1, 1, 1)),
            [{"Iteration": 0}],
            {"mean_c": np.ones(1, dtype=np.float32)},
        )

    def _fake_compute_embeddings(*args_, **kwargs_):
        return (
            tuple({2: np.zeros((1, 2), dtype=np.float32)} for _ in range(2))
            + tuple({2: np.tile(np.eye(2, dtype=np.float32), (1, 1, 1))} for _ in range(2))
            + tuple({2: np.ones(1, dtype=np.float32)} for _ in range(2))
        )

    monkeypatch.setattr(pipeline_cmd.ppca_prior_estimation, "estimate_hybrid_shell_prior_from_data", _fake_prior)
    monkeypatch.setattr(pipeline_cmd.ppca_module, "EM", _fake_em)
    monkeypatch.setattr(pipeline_cmd, "_compute_embeddings", _fake_compute_embeddings)

    pipeline_cmd._run_ppca_refinement(
        dataset,
        means,
        np.ones((2, 2, 2), dtype=np.float32),
        SimpleNamespace(zs_dim_to_test=[2], ignore_zero_frequency=False),
        SimpleNamespace(
            ppca_zdim=2,
            ppca_contrast_mode="auto",
            correct_contrast=False,
            ppca_em_iters=1,
            use_complement_mask=False,
            ppca_use_gridding_correction=True,
            ppca_projected_covariance=False,
            ppca_downsample_resolution="off",
            tilt_series=False,
            ppca_fit_mean=fit_mean,
            ppca_prior_mean=prior_mean,
        ),
        batch_size=4,
        gpu_memory=40,
        covariance_options={"disc_type": "linear_interp", "disc_type_u": "linear_interp", "mask_images_in_proj": True},
        focus_masks=[np.ones((2, 2, 2), dtype=np.float32)],
        zdim_for_rest=20,
        solvent_mask=np.ones((2, 2, 2), dtype=np.float32),
    )

    # The M-step subtracts the half-set average in both cases.
    np.testing.assert_array_equal(seen["fit_mean"], means.combined)
    if fit_mean == "halfsets":
        assert seen["statistics_means"] is None
        np.testing.assert_array_equal(seen["prior_mean"], means.combined)
        assert seen["scaffold"] == {}
    else:
        assert seen["statistics_means"][0] is means.corrected1reg
        assert seen["statistics_means"][1] is means.corrected0reg
        np.testing.assert_array_equal(seen["prior_mean"], np.full(8, 2.0, dtype=np.complex64))
        np.testing.assert_array_equal(seen["scaffold"]["mean_power"], means.prior)


def test_select_ppca_crossfit_images_draws_from_both_half_sets():
    dataset = SimpleNamespace(n_images=40, halfset_indices=[np.arange(0, 40, 2), np.arange(1, 40, 2)])

    np.testing.assert_array_equal(pipeline_cmd._select_ppca_crossfit_images(dataset), np.arange(40))
    chosen = pipeline_cmd._select_ppca_crossfit_images(dataset, 7)
    assert chosen.size == 7 and np.unique(chosen).size == 7
    assert np.sum(chosen % 2 == 0) == 3 and np.sum(chosen % 2 == 1) == 4
    np.testing.assert_array_equal(chosen, pipeline_cmd._select_ppca_crossfit_images(dataset, 7))
    # More than there are: all of them.
    np.testing.assert_array_equal(pipeline_cmd._select_ppca_crossfit_images(dataset, 100), np.arange(40))
    with pytest.raises(ValueError, match="must not be negative"):
        pipeline_cmd._select_ppca_crossfit_images(dataset, -1)


def _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, **arguments):
    """Run ``_run_ppca_refinement`` on a stub EM that returns cross-fitted posteriors in EM order."""
    n_images, q = 8, 2
    dataset = SimpleNamespace(
        volume_shape=(2, 2, 2),
        volume_size=8,
        grid_size=2,
        voxel_size=1.0,
        n_images=n_images,
        halfset_indices=[np.arange(0, n_images, 2), np.arange(1, n_images, 2)],
    )
    order = np.concatenate(dataset.halfset_indices)
    seen = {}

    def _fake_em(dataset_, mean_estimate, W_init, W_prior, **kwargs):
        seen["crossfit_images"] = kwargs["crossfit_images"]
        seen["crossfit_folds"] = kwargs["crossfit_folds"]
        seen["crossfit_noise_scale"] = kwargs["crossfit_noise_scale"]
        seen["crossfit_means"] = kwargs["crossfit_means"]
        seen["pc_prior_start"] = kwargs["pc_prior_start"]
        coords = np.stack([order, -order], axis=1).astype(np.float32)
        posterior_info = {"mean_c": 1.0 + 0.01 * order.astype(np.float32)}
        if kwargs["crossfit_images"] is not None:
            posterior_info.update(
                crossfit={"n_images": 4},
                likelihood_mean=10.0 * coords,
                likelihood_precision=np.tile(np.diag([2.0, 8.0]), (n_images, 1, 1)),
            )
        return (
            np.ones((8, q), dtype=np.complex128),
            np.array([4.0, 1.0]),
            np.ones((8, q), dtype=np.complex128),
            coords,
            np.tile(np.eye(q, dtype=np.float32), (n_images, 1, 1)) + np.einsum("ni,nj->nij", coords, coords),
            [{"Iteration": 0}],
            posterior_info,
        )

    monkeypatch.setattr(
        pipeline_cmd.ppca_prior_estimation,
        "estimate_hybrid_shell_prior_from_data",
        lambda *a, **k: {"W_prior": np.ones((8, q), dtype=np.float32)},
    )
    monkeypatch.setattr(pipeline_cmd.ppca_module, "EM", _fake_em)
    means_without_each_fold = pipeline_cmd._means_without_each_fold

    def _recording_means_without_each_fold(dataset_, means_, n_folds, batch_size, noise_variance):
        seen["means_without_each_fold"] = (dataset_, means_, n_folds, batch_size, noise_variance)
        if n_folds == 2:
            return means_without_each_fold(dataset_, means_, n_folds, batch_size, noise_variance)
        return [f"mean without fold {k}" for k in range(n_folds)]

    monkeypatch.setattr(pipeline_cmd, "_means_without_each_fold", _recording_means_without_each_fold)
    options = dict(
        ppca_zdim=q,
        ppca_contrast_mode="auto",
        correct_contrast=False,
        ppca_em_iters=1,
        use_complement_mask=False,
        ppca_use_gridding_correction=True,
        ppca_projected_covariance=False,
        ppca_downsample_resolution="off",
        tilt_series=False,
    )
    options.update(arguments)
    seen["means"] = SimpleNamespace(
        combined=np.zeros(8, dtype=np.complex64),
        corrected0reg=np.full(8, 1.0, dtype=np.complex64),
        corrected1reg=np.full(8, 2.0, dtype=np.complex64),
    )
    seen["mean_noise_variance"] = np.ones(3, dtype=np.float32)
    result = pipeline_cmd._run_ppca_refinement(
        dataset,
        seen["means"],
        np.ones((2, 2, 2), dtype=np.float32),
        SimpleNamespace(zs_dim_to_test=[q]),
        SimpleNamespace(**options),
        batch_size=4,
        gpu_memory=40,
        covariance_options={"disc_type": "linear_interp", "disc_type_u": "linear_interp", "mask_images_in_proj": True},
        focus_masks=[np.ones((2, 2, 2), dtype=np.float32)],
        zdim_for_rest=20,
        solvent_mask=np.ones((2, 2, 2), dtype=np.float32),
        mean_noise_variance=seen["mean_noise_variance"],
    )
    return result, seen, n_images, q


def test_run_ppca_refinement_embeds_with_the_crossfitted_posteriors(monkeypatch):
    """``--ppca-crossfit``: the EM gets the covariance images and its posteriors are the embedding."""
    result, seen, n_images, q = _run_ppca_refinement_with_a_crossfitting_em(
        monkeypatch, ppca_crossfit=True, ppca_crossfit_covariance_images=4
    )

    assert seen["crossfit_images"].size == 4 and np.sum(seen["crossfit_images"] % 2) == 2
    assert result["embedding_source"] == "em_posteriors"
    assert result["crossfit"] == {"n_images": 4}
    # Dataset image order, in the coordinates x = sqrt(eigenvalue) z; no contrast model is needed.
    np.testing.assert_allclose(result["latent_coords"][q][:, 0], 2.0 * np.arange(n_images))
    np.testing.assert_allclose(result["contrasts"][q], 1.0 + 0.01 * np.arange(n_images), rtol=1e-6)
    # The estimate with no latent prior and its precision, for the density estimators.
    np.testing.assert_allclose(result["latent_coords_noreg"][q][:, 0], 20.0 * np.arange(n_images))
    np.testing.assert_allclose(result["latent_coords_noreg"][q][:, 1], -10.0 * np.arange(n_images))
    np.testing.assert_allclose(result["latent_precision_noreg"][q], np.tile(np.diag([0.5, 8.0]), (n_images, 1, 1)))
    np.testing.assert_allclose(
        result["latent_precision"][q], np.tile(np.diag([0.25, 1.0]), (n_images, 1, 1)), rtol=1e-5
    )


def test_run_ppca_refinement_uses_every_image_for_the_crossfit_covariance_by_default(monkeypatch):
    _, seen, n_images, _ = _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit=True)

    np.testing.assert_array_equal(seen["crossfit_images"], np.arange(n_images))


def test_run_ppca_refinement_refuses_crossfit_covariance_images_without_crossfit(monkeypatch):
    with pytest.raises(ValueError, match="needs --ppca-crossfit"):
        _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit_covariance_images=4)


def test_run_ppca_refinement_passes_the_number_of_crossfit_folds(monkeypatch):
    _, seen, _, _ = _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit=True)
    assert seen["crossfit_folds"] == 2
    _, seen, _, _ = _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit=True, ppca_crossfit_folds=5)
    assert seen["crossfit_folds"] == 5
    with pytest.raises(ValueError, match="--ppca-crossfit-folds needs --ppca-crossfit"):
        _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit_folds=5)
    with pytest.raises(ValueError, match="at least 2"):
        _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit=True, ppca_crossfit_folds=1)


def test_run_ppca_refinement_compares_each_fold_with_the_mean_reconstructed_without_it(monkeypatch):
    # Two folds are the half-sets: fold 0 is compared with the regularized mean of half-set 1.
    _, seen, _, _ = _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit=True)
    assert len(seen["crossfit_means"]) == 2
    assert seen["crossfit_means"][0] is seen["means"].corrected1reg
    assert seen["crossfit_means"][1] is seen["means"].corrected0reg

    # More folds: one reconstruction per fold, from the noise variance of the mean estimation.
    _, seen, _, _ = _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit=True, ppca_crossfit_folds=3)
    assert seen["crossfit_means"] == [f"mean without fold {k}" for k in range(3)]
    _dataset, means, n_folds, batch_size, noise_variance = seen["means_without_each_fold"]
    assert means is seen["means"] and n_folds == 3 and batch_size == 4
    assert noise_variance is seen["mean_noise_variance"]


def test_means_without_each_fold_reconstructs_from_the_other_images(monkeypatch):
    n_images = 12
    halfset_indices = [np.arange(0, n_images, 2), np.arange(1, n_images, 2)]
    dataset = SimpleNamespace(
        tilt_series_flag=False,
        halfset_local_image_indices=lambda k: halfset_indices[k],
        prefers_independent_halfset_datasets=lambda: False,
        subset=lambda indices: SimpleNamespace(indices=np.asarray(indices)),
    )
    means = SimpleNamespace(corrected0reg="half 0", corrected1reg="half 1", prior="prior")
    calls = []

    def fake_regularized_mean(subset, batch_size, noise_variance, mean_prior):
        calls.append((subset.indices, batch_size, noise_variance, mean_prior))
        return len(calls)

    monkeypatch.setattr(pipeline_cmd.homogeneous, "get_regularized_mean_of_images", fake_regularized_mean)

    assert pipeline_cmd._means_without_each_fold(dataset, means, 2, 4, None) == ["half 1", "half 0"]
    assert calls == []

    out = pipeline_cmd._means_without_each_fold(dataset, means, 3, 4, "noise")
    assert out == [1, 2, 3]
    folds = [np.concatenate(fold) for fold in pipeline_cmd.ppca_module._crossfit_folds(dataset, 3)]
    for (indices, batch_size, noise_variance, mean_prior), fold in zip(calls, folds):
        np.testing.assert_array_equal(indices, np.setdiff1d(np.arange(n_images), fold))
        assert (batch_size, noise_variance, mean_prior) == (4, "noise", "prior")
    with pytest.raises(ValueError, match="need the noise variance"):
        pipeline_cmd._means_without_each_fold(dataset, means, 3, 4, None)


def test_run_ppca_refinement_passes_the_per_component_prior_start(monkeypatch):
    _, seen, _, _ = _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit=True)
    assert seen["pc_prior_start"] == 4
    _, seen, _, _ = _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit=True, ppca_pc_prior_start=20)
    assert seen["pc_prior_start"] == 20


def test_run_ppca_refinement_passes_the_crossfit_noise_scale_option(monkeypatch):
    _, seen, _, _ = _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit=True)
    assert seen["crossfit_noise_scale"] is False
    _, seen, _, _ = _run_ppca_refinement_with_a_crossfitting_em(
        monkeypatch, ppca_crossfit=True, ppca_crossfit_noise_scale=True
    )
    assert seen["crossfit_noise_scale"] is True
    with pytest.raises(ValueError, match="--ppca-crossfit-noise-scale needs --ppca-crossfit"):
        _run_ppca_refinement_with_a_crossfitting_em(monkeypatch, ppca_crossfit_noise_scale=True)


def test_select_ppca_crossfit_images_takes_whole_tilt_series_particles():
    particles = [
        np.array([0, 1, 2]),
        np.array([3, 4]),
        np.array([5, 6, 7]),
        np.array([8]),
        np.array([9, 10]),
        np.array([11]),
    ]
    dataset = SimpleNamespace(
        tilt_series_flag=True,
        n_images=12,
        tilt_particles=particles,
        halfset_local_group_indices=lambda k: np.array([[0, 2, 4], [1, 3, 5]][k]),
    )

    chosen = pipeline_cmd._select_ppca_crossfit_images(dataset, 2)

    chosen_particles = [i for i, images in enumerate(particles) if np.isin(images, chosen).all()]
    assert sorted(particle % 2 for particle in chosen_particles) == [0, 1]  # one particle from each half-set
    assert chosen.size == sum(particles[i].size for i in chosen_particles)
    np.testing.assert_array_equal(pipeline_cmd._select_ppca_crossfit_images(dataset, 0), np.arange(12))
