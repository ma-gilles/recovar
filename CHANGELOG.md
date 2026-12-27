# Changelog

## [Unreleased] (dev branch)

### Added
- Project directory system: `recovar init_project`, `recovar project_status`, `--project` flag for auto-numbered job directories
- Job metadata: every job creates `job.json`, `command.txt`, `run.log`, `README.txt`
- Per-zdim embedding directories (`model/zdim_4/latent_coords.npy`) instead of monolithic `embeddings.pkl`
- Organized output layout: `plots/`, `data/`, `kmeans/`, `traj000/` subdirectories in analyze output
- Per-volume diagnostics in `diagnostics/{stem}/` subdirectories
- `--save-all-plots` flag for junk/outlier detection commands
- Web GUI v2 (`recovar gui`): complete rewrite with FastAPI backend + React/TypeScript frontend
  - Per-job executor selection (SLURM / Local GPU toggle)
  - Settings page with layered config (built-in < user-global TOML < per-project TOML < per-job override)
  - GPU picker and local execution settings (setup command, env vars)
  - Jobs survive GUI server restarts (SQLite-backed job tracking with reconnect)
  - Interactive latent space explorer with PCA/UMAP scatter plots (50K+ points)
  - 3D volume viewer (vtk.js isosurface rendering) and slice viewer
  - Lasso/rectangle selection for particle subset export
  - File browser with path validation
- Built-in fast-marching C++ extension (replaces external `scikit-fmm` dependency)
- CLAUDE.md infrastructure for AI-assisted development
- CI pipeline: ruff lint/format + unit tests on every push/PR
- `@claude` GitHub integration for PR review and issue handling
- Pre-commit hooks (ruff format + lint)
- CONTRIBUTING.md, REVIEW.md, issue/PR templates
- Claude Code hooks: baseline protection, tolerance guard, auto-formatting
- Git worktree-based development workflow
- Performance regression tracking (per-GPU baselines)

### Changed
- The pipeline's heterogeneity estimator is PPCA by default (cross-fitted latent model with its noise scale, variational E-step, one prior variance per component and shell, zero frequency ignored, 40 EM iterations, 10 components). `--no-use-ppca` selects the covariance estimator. PPCA needs a CUDA GPU and stores the embeddings of the `--zdim` values up to `--ppca-zdim` (the smaller ones are the leading marginals of the fit). With `--premultiplied-ctf`, which PPCA does not model, the default stays covariance. PPCA sizes its EM batches to the GPU budget. See docs/guide/pipeline.md
- Repository migrated from `heterogeneity_dev` to `recovar`
- Documentation cleaned up for public use (no hardcoded paths)
- Development branch is `dev` (not `main`)
- Renamed job types: `ComputeState` -> `ReconstructState`, `ComputeTrajectory` -> `ReconstructTrajectory` (directory names in project mode)
- Volume naming: `center000.mrc`/`state000.mrc` (zero-padded, with half-maps alongside)
- K-means results saved to `data/kmeans_result.pkl` (was `centers.pkl`)
- Removed `filtered_noB.mrc` from volume outputs
- Old Flask-based GUI (`recovar/gui/`) removed, replaced by `recovar/gui_v2/`

### Fixed
- `outlier_detection`: the anomaly detection no longer depends on the signs of the components. The isolation forest scored a mirrored embedding with a different forest, so two runs of the same pipeline could flag sets of particles that differ by a quarter. Coordinates are now oriented before the detectors are fitted, and the forest has 1000 trees in place of 100.
- `junk_particle_detection`: the adaptive threshold is the middle of the step between the low and the high cluster scores. It was the score at the sharpest bend, which rounding put on either side of the step, so the highest-scoring junk cluster was kept in some runs and removed in others.
- `junk_particle_detection`: no longer creates and removes `/tmp/cluster_<i>_reconstruction`, a directory with a fixed name that nothing was written to. Two runs on the same machine removed each other's directory and one of them stopped with `FileNotFoundError`.
- `pipeline` with PPCA on tilt series and `--no-shared_contrast_across_tilts` (the setting of `pipeline_with_outliers`): the mean, the contrasts and the coordinates are estimated a second time with the contrasts of the tilt images in the mean, keeping the fitted components. Tilt images that do not show the particle were part of the mean they were compared with, and their contrast stayed above the threshold of the contrast-based outlier detection (141 of 1,352 such images found on a synthetic set, 828 with the second pass).
- CUDA coordinate swap in `_rot_to_compact` (commit ba75416)
- Half-image catastrophic cancellation in `compute_projected_covariance`

## [0.4.5] - 2025

Initial public release on PyPI.

- Regularized covariance estimation and kernel regression
- Cryo-EM and cryo-ET support
- Focus mask support
- Outlier detection
- Web GUI
- Docker/Singularity container support
