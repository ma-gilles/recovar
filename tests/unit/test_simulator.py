import numpy as np
import pytest
import builtins

pytest.importorskip("jax")
pytest.importorskip("scipy")

import recovar.simulation.simulator as simulator
from recovar import core

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("dtype", [simulator.jnp.float32, simulator.jnp.float64])
def test_normal_from_host_random_bits_matches_jax(dtype):
    key = simulator.jax.random.PRNGKey(17)
    shape = (7, 4, 4)
    bits = simulator._make_host_random_bits(key, shape, dtype)

    actual = np.asarray(simulator._normal_from_random_bits(simulator.jnp.asarray(bits), dtype))
    expected = np.asarray(simulator.jax.random.normal(key, shape, dtype=dtype))

    np.testing.assert_array_equal(actual, expected)


def test_noise_rng_stream_is_independent_of_processing_batch_size():
    key = simulator.jax.random.PRNGKey(0)
    subkeys = []
    for _ in range(2):
        key, subkey = simulator.jax.random.split(key)
        subkeys.append(subkey)

    noise_image = np.ones((4, 4), dtype=np.float32)
    expected = np.concatenate(
        [
            np.asarray(simulator.make_noise_batch(subkeys[0], noise_image, (5, 4, 4))),
            np.asarray(simulator.make_noise_batch(subkeys[1], noise_image, (3, 4, 4))),
        ],
        axis=0,
    )

    pieces = []
    for batch_st, batch_end in [(0, 3), (3, 6), (6, 8)]:
        pieces.append(
            np.asarray(
                simulator.make_noise_batch_from_rng_stream(
                    subkeys,
                    noise_rng_batch_size=5,
                    batch_st=batch_st,
                    batch_end=batch_end,
                    n_images=8,
                    noise_image=noise_image,
                    images_batch_shape=(batch_end - batch_st, 4, 4),
                )
            )
        )

    actual = np.concatenate(pieces, axis=0)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_fixed_noise_transform_stream_is_exact_across_processing_batches():
    key = simulator.jax.random.PRNGKey(29)
    subkeys = []
    for _ in range(2):
        key, subkey = simulator.jax.random.split(key)
        subkeys.append(subkey)

    noise_image = np.ones((4, 4), dtype=np.float32)

    def generate_batches(batch_ranges):
        return np.concatenate(
            [
                np.asarray(
                    simulator.make_noise_batch_from_rng_stream(
                        subkeys,
                        noise_rng_batch_size=5,
                        batch_st=batch_st,
                        batch_end=batch_end,
                        n_images=8,
                        noise_image=noise_image,
                        images_batch_shape=(batch_end - batch_st, 4, 4),
                        noise_transform_batch_size=2,
                    )
                )
                for batch_st, batch_end in batch_ranges
            ],
            axis=0,
        )

    expected = generate_batches([(0, 8)])
    actual = generate_batches([(0, 3), (3, 6), (6, 8)])
    np.testing.assert_array_equal(actual, expected)


def test_set_constant_ctf_sets_expected_columns():
    params = np.arange(2 * 11, dtype=np.float32).reshape(2, 11)
    out = simulator.set_constant_ctf(params.copy())
    np.testing.assert_array_equal(out[:, 0], 0.0)
    np.testing.assert_array_equal(out[:, 1], 0.0)
    np.testing.assert_array_equal(out[:, 4], 0.0)
    np.testing.assert_array_equal(out[:, 5], -1.0)


def test_uniform_rotation_sampling_reproducible():
    r1 = simulator.uniform_rotation_sampling(8, grid_size=64, seed=123)
    r2 = simulator.uniform_rotation_sampling(8, grid_size=64, seed=123)
    np.testing.assert_allclose(r1, r2)


def test_nonuniform_rotation_sampling_reproducible():
    r1 = simulator.nonuniform_rotation_sampling(8, grid_size=64, seed=123)
    r2 = simulator.nonuniform_rotation_sampling(8, grid_size=64, seed=123)
    np.testing.assert_allclose(r1, r2)


def test_kent_sampling_scheme_uses_internal_fallback_without_sphstat(monkeypatch):
    n_images = 32
    ctf_params = np.zeros((n_images, int(core.CTFParamIndex.TILT_ANGLE) + 1), dtype=np.float32)
    monkeypatch.setattr(
        simulator,
        "generate_simulated_params_from_real",
        lambda n, _dataset_params_fn, _grid_size: (ctf_params[:n], None, None),
    )

    real_import = builtins.__import__

    def _import_without_sphstat(name, *args, **kwargs):
        if name == "sphstat":
            raise ImportError("forced missing sphstat")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _import_without_sphstat)

    ctf1, rot1, trans1 = simulator.kent_sampling_scheme(n_images, grid_size=64, seed=123)
    ctf2, rot2, trans2 = simulator.kent_sampling_scheme(n_images, grid_size=64, seed=123)

    assert ctf1.shape == ctf_params.shape
    assert rot1.shape == (n_images, 3, 3)
    assert trans1.shape == (n_images, 2)
    np.testing.assert_allclose(rot1, rot2)
    np.testing.assert_allclose(trans1, trans2)
    np.testing.assert_allclose(ctf1, ctf2)
    np.testing.assert_allclose(
        rot1 @ np.transpose(rot1, (0, 2, 1)),
        np.broadcast_to(np.eye(3), rot1.shape),
        atol=1e-6,
        rtol=1e-6,
    )


def test_cryo_rotation_batch_properties_and_shapes():
    single = simulator.cryo_rotation_batch([0.0, 0.0, 2.0], np.pi / 3)
    assert single.shape == (3, 3)
    np.testing.assert_allclose(single @ single.T, np.eye(3), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.linalg.det(single), 1.0, atol=1e-6, rtol=1e-6)

    U = np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0]])
    theta = np.array([0.2, -0.1])
    batch = simulator.cryo_rotation_batch(U, theta)
    assert batch.shape == (2, 3, 3)
    np.testing.assert_allclose(
        batch @ np.transpose(batch, (0, 2, 1)),
        np.broadcast_to(np.eye(3), batch.shape),
        atol=1e-6,
        rtol=1e-6,
    )


def test_cryo_rotation_batch_rejects_bad_inputs():
    with pytest.raises(ValueError):
        simulator.cryo_rotation_batch(np.zeros((2, 2)), 0.0)
    with pytest.raises(ValueError):
        simulator.cryo_rotation_batch([0.0, 0.0, 0.0], 0.0)


def test_generate_contrast_params_shape():
    contrast, noise_scale = simulator.generate_contrast_params(10, noise_scale_std=0.2, contrast_std=0.1)
    assert contrast.shape == (10,)
    assert noise_scale.shape == (10,)


def test_get_noise_model_white():
    out = simulator.get_noise_model("white", grid_size=16)
    np.testing.assert_array_equal(out, np.ones(16 // 2 - 1))


def test_get_pose_ctf_generator_dispatch():
    assert simulator.get_pose_ctf_generator("uniform") is simulator.random_sampling_scheme
    assert simulator.get_pose_ctf_generator("noctf") is simulator.noctf_random_sampling_scheme
    assert simulator.get_pose_ctf_generator("kent") is simulator.kent_sampling_scheme

    f_nonuniform = simulator.get_pose_ctf_generator("nonuniform")
    assert callable(f_nonuniform)

    f_kent_args = simulator.get_pose_ctf_generator([10, 5, [1, 0, 0], [0, 1, 0]])
    assert callable(f_kent_args)

    f_default = simulator.get_pose_ctf_generator("unknown-option")
    assert callable(f_default)


def _make_fake_param_generator(n_cols=9):
    def _generator(n_images, grid_size):
        ctf = np.zeros((n_images, n_cols), dtype=np.float32)
        ctf[:, core.CTFParamIndex.VOLT] = 300.0
        ctf[:, core.CTFParamIndex.CS] = 2.7
        ctf[:, core.CTFParamIndex.W] = 0.1
        ctf[:, core.CTFParamIndex.CONTRAST] = 1.0
        rots = np.tile(np.eye(3, dtype=np.float32), (n_images, 1, 1))
        trans = np.zeros((n_images, 2), dtype=np.float32)
        return ctf, rots, trans

    return _generator


@pytest.mark.parametrize("n_ctf_cols", [9, 11])
def test_generate_simulated_dataset_tilt_branch_wires_ctf_and_metadata(monkeypatch, n_ctf_cols):
    volumes = np.ones((2, 4**3), dtype=np.complex64)
    voxel_size = 1.5
    n_images = 6
    n_tilts = 3
    volume_distribution = np.array([0.6, 0.4], dtype=np.float32)
    noise_variance = np.ones(3, dtype=np.float32)

    created = []

    def _fake_cryo_dataset(image_stack, voxel_size, metadata, ctf_evaluator=None, grid_size=None, **kwargs):
        obj = type("FakeDataset", (), {})()
        obj.n_images = metadata.n_images
        obj.image_shape = (grid_size, grid_size)
        obj.CTF_params = metadata._ctf_params
        obj.ctf_evaluator = ctf_evaluator
        obj.grid_size = grid_size
        obj.voxel_size = voxel_size
        obj.volume_shape = (grid_size, grid_size, grid_size)
        obj.translations = metadata._translations
        obj.rotation_matrices = metadata._rotation_matrices
        created.append(obj)
        return obj

    monkeypatch.setattr(simulator.cryoem_dataset, "CryoEMDataset", _fake_cryo_dataset)
    monkeypatch.setattr(simulator.utils, "get_gpu_memory_total", lambda: 10)
    monkeypatch.setattr(simulator.utils, "get_image_batch_size", lambda grid_size, gpu_mem: 2)
    monkeypatch.setattr(
        simulator,
        "simulate_data",
        lambda experiment_dataset, volumes, noise_variance, batch_size, image_assignments, per_image_contrast, per_image_noise_scale, **kwargs: (
            np.zeros(
                (experiment_dataset.n_images, experiment_dataset.image_shape[0], experiment_dataset.image_shape[1]),
                dtype=np.float32,
            )
        ),
    )

    out = simulator.generate_simulated_dataset(
        volumes=volumes,
        voxel_size=voxel_size,
        volume_distribution=volume_distribution,
        n_images=n_images,
        noise_variance=noise_variance,
        noise_scale_std=0.0,
        contrast_std=0.0,
        put_extra_particles=False,
        dataset_param_generator=_make_fake_param_generator(n_ctf_cols),
        n_tilts=n_tilts,
        dose_per_tilt=2.0,
        angle_per_tilt=5.0,
        image_offset_n_std=0.0,
    )

    main_image_stack, ctf_params, rots, trans, simulation_info, _, tilt_groups = out
    assert main_image_stack.shape == (n_images, 4, 4)
    np.testing.assert_array_equal(tilt_groups, np.array([0, 0, 0, 1, 1, 1]))
    assert ctf_params.shape[1] == 11  # base 9 + dose + angle
    # The real generators already return 11 columns; dose must land in DOSE, not be appended.
    np.testing.assert_array_equal(ctf_params[:, core.CTFParamIndex.DOSE], ((np.arange(n_images) % n_tilts) + 0.5) * 2.0)
    np.testing.assert_array_equal(ctf_params[:, core.CTFParamIndex.TILT_ANGLE], 0)
    np.testing.assert_array_equal(
        ctf_params[:, core.CTFParamIndex.BFACTOR],
        -4 * ((np.arange(n_images) % n_tilts) + 0.5) * 2.0,
    )
    assert simulation_info["n_tilts"] == n_tilts
    np.testing.assert_array_equal(simulation_info["tilt_groups"], tilt_groups)
    assert created[0].ctf_evaluator.mode == core.CTFMode.CRYO_ET


def test_generate_simulated_dataset_extra_particles_and_outliers(monkeypatch):
    np.random.seed(0)
    volumes = np.ones((1, 4**3), dtype=np.complex64)
    voxel_size = 1.0
    n_images = 5
    volume_distribution = np.array([1.0], dtype=np.float32)
    noise_variance = np.ones(3, dtype=np.float32)
    outlier_volume = np.ones((4**3,), dtype=np.complex64)

    class _FakeDatasetObj:
        def __init__(self, n_images, grid_size, ctf_eval, ctf_params, rots, trans):
            self.n_images = n_images
            self.image_shape = (grid_size, grid_size)
            self.ctf_evaluator = ctf_eval
            self.CTF_params = ctf_params
            self.rotation_matrices = rots
            self.translations = trans
            self.grid_size = grid_size
            self.voxel_size = voxel_size
            self.volume_shape = (grid_size, grid_size, grid_size)

    def _fake_cryo_dataset(image_stack, voxel_size, metadata, ctf_evaluator=None, grid_size=None, **kwargs):
        return _FakeDatasetObj(
            metadata.n_images,
            grid_size,
            ctf_evaluator,
            metadata._ctf_params,
            metadata._rotation_matrices,
            metadata._translations,
        )

    monkeypatch.setattr(simulator.cryoem_dataset, "CryoEMDataset", _fake_cryo_dataset)
    monkeypatch.setattr(simulator.utils, "get_gpu_memory_total", lambda: 10)
    monkeypatch.setattr(simulator.utils, "get_image_batch_size", lambda grid_size, gpu_mem: 2)

    call_values = [1.0, 10.0, 99.0]
    calls = {"n": 0}

    def _fake_simulate_data(
        experiment_dataset,
        volumes,
        noise_variance,
        batch_size,
        image_assignments,
        per_image_contrast,
        per_image_noise_scale,
        **kwargs,
    ):
        val = call_values[calls["n"]]
        calls["n"] += 1
        return np.full(
            (experiment_dataset.n_images, experiment_dataset.image_shape[0], experiment_dataset.image_shape[1]),
            val,
            dtype=np.float32,
        )

    monkeypatch.setattr(simulator, "simulate_data", _fake_simulate_data)

    out = simulator.generate_simulated_dataset(
        volumes=volumes,
        voxel_size=voxel_size,
        volume_distribution=volume_distribution,
        n_images=n_images,
        noise_variance=noise_variance,
        noise_scale_std=0.0,
        contrast_std=0.0,
        put_extra_particles=True,
        percent_outliers=0.4,
        outlier_volume=outlier_volume,
        dataset_param_generator=_make_fake_param_generator(),
        image_offset_n_std=0.0,
    )
    main_image_stack, _, _, _, simulation_info, _, _ = out
    assert calls["n"] == 3  # main + extra + outlier

    image_assignments = simulation_info["image_assignment"]
    n_outliers = int(np.round(0.4 * n_images))
    assert np.sum(image_assignments == -1) == n_outliers

    # Non-outliers should be main(1) + extra(10) = 11, outliers replaced by 99.
    means = main_image_stack.mean(axis=(1, 2))
    np.testing.assert_array_equal(np.sort(np.unique(means)), np.array([11.0, 99.0], dtype=np.float32))


def _simulate_tiny(out_dir, **kwargs):
    """Simulate 7 particles of a Gaussian blob in ``out_dir``; returns the particle table and the simulation info."""
    import starfile

    from recovar import utils

    out_dir.mkdir()
    x = np.linspace(-1.0, 1.0, 16)
    blob = np.exp(-(x[:, None, None] ** 2 + x[None, :, None] ** 2 + 2 * x[None, None, :] ** 2) / 0.1)
    utils.write_mrc(str(out_dir / "vol0000.mrc"), blob.astype(np.float32), voxel_size=2.0)
    np.random.seed(0)
    _, info = simulator.generate_synthetic_dataset(
        str(out_dir),
        2.0,
        str(out_dir / "vol"),
        7,
        grid_size=16,
        dataset_params_option="uniform",
        put_extra_particles=False,
        percent_outliers=0.0,
        **kwargs,
    )
    return starfile.read(out_dir / "particles.star")["particles"], info


def test_particles_per_micrograph_groups_consecutive_particles_and_changes_nothing_else(tmp_path):
    default, default_info = _simulate_tiny(tmp_path / "default")
    grouped, grouped_info = _simulate_tiny(tmp_path / "grouped", particles_per_micrograph=3)
    assert default["rlnMicrographName"].astype(str).tolist() == [str(k + 1) for k in range(7)]
    assert grouped["rlnMicrographName"].tolist() == ["mic000001"] * 3 + ["mic000002"] * 3 + ["mic000003"]
    assert default_info["particles_per_micrograph"] is None and grouped_info["particles_per_micrograph"] == 3
    rest = [column for column in default.columns if column != "rlnMicrographName"]
    assert list(grouped.columns) == list(default.columns)
    assert grouped[rest].equals(default[rest])


@pytest.mark.parametrize(
    "kwargs, message", [({"particles_per_micrograph": 0}, "at least 1"), ({"n_tilts": 3}, "tilt series")]
)
def test_particles_per_micrograph_rejects_empty_micrographs_and_tilt_series(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _simulate_tiny(tmp_path / "rejected", **{"particles_per_micrograph": 2, **kwargs})
