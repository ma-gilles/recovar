# Test Development Rules

## Hard Rules (non-negotiable)

### NEVER widen tolerance to make tests pass
Do not change `_TOL`, `tol_frac`, `HIGH_VARIANCE_TOKENS`, or add skip/ignore logic for specific metrics. If a test fails, **fix the code**, not the test. You may **suggest** a tolerance change and wait for explicit approval, but never implement it unilaterally.

### NEVER modify files in `tests/baselines/`
Baselines are ground truth generated from the OLD published recovar code (`~/recovar`) with PDB volumes and GT mask. They represent the correct behavior of the published algorithm. Modifying them silently accepts regressions. Only exception: the user explicitly says "regenerate the baseline for X".

### NEVER use `pytest -q` for long-running tests
The `-q` flag suppresses all output until completion. For multi-hour GPU tests, this gives zero progress visibility. Use no flag or `-v` instead.

### Comparison tables must be visible
Use `logging.info()` or `sys.stderr` for regression comparison tables — NOT `print()` (pytest captures stdout on pass). Every regression test must save scores to JSON AND print a comparison table showing current vs baseline with % change.

## Test Tiers & Markers

| Marker | Flag | Purpose |
|--------|------|---------|
| `unit` | (always runs) | Fast isolated tests, no GPU, no subprocess |
| `integration` | `--run-integration` | Multi-module, may spawn subprocesses |
| `gpu` | `--run-gpu` | Requires CUDA GPU |
| `slow` | `--run-slow` | Takes more than a few seconds |
| `tiny_metrics` | `--run-tiny-metrics` | Quick quality check (32^3, ~800 images) |
| `long_test` | `--long-test` | Full regression suite (128^3, 50k images, 6-12h) |
| `gpu_memory_matrix` | `--long-test` | 14-cell GPU memory matrix (7 budgets x 2 backends); also exposed via `scripts/run_gpu_memory_matrix.sh` |

`--long-test` implies `--run-integration`, `--run-slow`, `--run-gpu`.

The `gpu_memory_matrix` marker exists alongside `long_test` so the
GPU integration matrix can be selected explicitly (e.g.
`pytest -m gpu_memory_matrix --long-test`) or driven from the Slurm
submitter for parallel cells.

All data is generated synthetically — no external downloads needed.

## Baseline Management

```
tests/baselines/
  run_test_all_metrics/long_generated/     # SPA + ET quality baselines (from OLD code)
  run_test_outliers_pipeline/long_generated/ # Outlier baselines (from OLD code)
  compute_state_regression/                 # compute_state baselines
  pipeline_functions_isolated/              # Per-function baselines
  pipeline_with_indices/                    # Subset selection baselines
  */perf*.json                              # Performance baselines (one entry per GPU model)
```

**Quality baselines** (`all_scores*.json`): Sacred. From OLD code. NEVER auto-update.
**Performance baselines** (`perf*.json`): From NEW code, one entry per GPU model. Warn on regression, don't fail. A GPU model without an entry is not compared.

Each stage holds wall time, peak GPU memory and peak host memory (`recovar/perf_tracking.py`):
- GPU peak: the allocator's own peak when the stage runs a command in its own process (exact). A stage that runs in the test process after a larger one has only a 10 Hz sample, a lower bound, and is marked `peak_gpu_memory_sampled`.
- A stage that runs a command: the memory the calling process holds when the command starts, plus the command's exact peak.

Rebuild them from at least three runs per GPU model, never from one (the same code varies by 10-20% from node to node):
1. Run the long tests with `RECOVAR_PERF_RECORD_DIR=<dir>` (one directory per run; `scripts/run_tests_parallel.sh` sets it).
2. `python scripts/update_perf_baselines.py --dry-run <dir> [<dir> ...]`, then without `--dry-run`. It writes the median per stage and GPU model.

### Baseline generation workflow
1. **Current code** generates synthetic datasets
2. **Old `~/recovar` code** (conda env) runs pipeline on that data
3. **Current code** computes metrics on the old output

**Cryo-ET exception.** The cryo-ET quality baselines (`run_test_all_metrics/long_generated/all_scores_cryo_et.json`,
`run_test_outliers_pipeline/long_generated/all_scores_cryo_et.json`, `pipeline_with_indices/cryo_et_baseline.json`)
come from cryoet-dev `1af04bd53` plus the simulator dose fix, not from `~/recovar`. The simulated tilt series carry
per-tilt dose in the STAR file, and old `~/recovar` ignores it (it uses a fixed per-tilt dose model). See
`run_test_outliers_pipeline/BASELINE_ORIGINS.md` for jobs and dates.

## How to Add Tests

- **Unit tests** → `tests/unit/`. Mark `@pytest.mark.unit`. No GPU, no subprocesses.
- **Integration tests** → `tests/integration/`. Mark `integration`, add `slow`/`gpu` as needed.
- **Quality regression** → mark `long_test`. Use `log_comparison_table()` from `helpers/metrics_regression.py`.
- Keep tests deterministic: `conftest.py` auto-seeds numpy with `seed=0`.
- One behavior per test; prefer small focused tests over omnibus.

## GPU Test Patterns

```python
# Subprocess tests must use gpu_subprocess_env() for proper GPU isolation
from conftest import gpu_subprocess_env
subprocess.run(cmd, check=True, env=gpu_subprocess_env())
```

This sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`, pins `XLA_PYTHON_CLIENT_MEM_FRACTION=.90` for reproducible baselines, auto-selects least-loaded GPU, and isolates Python paths.

## Key Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `LONG_METRICS_OUTPUT_BASE` | pytest tmp_path | Redirect large outputs off home quota |
| `LONG_METRICS_TOL_FRAC` | 0.01 | Allowed relative metric degradation |
| `LONG_METRICS_WRITE_BASELINE` | 0 | Set to 1 to regenerate baselines |
| `CUDA_VISIBLE_DEVICES` | auto-selected | GPU selection |
