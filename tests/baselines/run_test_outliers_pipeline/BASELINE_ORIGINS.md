# Outlier Pipeline Baseline Origins

## Current baselines (2026-12-28)

All five outlier and index quality baselines were rebuilt together:

- `long_generated/all_scores.json`, `long_generated/all_scores_cryo_et.json`, `tiny_baseline.json`
  (this folder);
- `../pipeline_with_indices/spa_baseline.json`, `../pipeline_with_indices/cryo_et_baseline.json`.

Each value is the per-metric median of six runs of commit `661485463`, rounded to 4 decimals: three
runs on H100 (Slurm job 20874102) and three on A100 (job 20874105). A test runs once and is compared
with these numbers; the six runs only place the stored number in the middle of the run-to-run spread.

Why they were rebuilt:

- The long outlier tests and the two tests of `test_pipeline_with_indices_long.py` now run the default
  estimator (PPCA) instead of the covariance estimator. `tiny_baseline.json` is still a covariance run.
- The detection changed: the anomaly detectors no longer depend on the sign of the components, the
  junk threshold sits in the middle of the step between score groups, and PPCA re-estimates the mean
  and the contrasts when each tilt image has its own contrast.

Precision of rounds 1 / 2 (particle precision for tilt series), previous baseline -> median, with the
range of the six runs:

| Baseline | Previous | Median | Range of six runs |
| --- | --- | --- | --- |
| `long_generated/all_scores.json` | 0.716 / 0.317 | 0.942 / 0.727 | 0.941-0.944 / 0.715-0.743 |
| `tiny_baseline.json` | 0.211 | 0.955 | 0.952-0.962 |
| `pipeline_with_indices/spa_baseline.json` | 0.775 / 0.184 | 0.946 / 0.755 | 0.937-0.954 / 0.730-0.783 |
| `pipeline_with_indices/cryo_et_baseline.json` | 0.703 / 0.478 | 0.810 / 0.520 | 0.762-0.821 / 0.500-0.593 |
| `long_generated/all_scores_cryo_et.json` | 0.824 / 0.518 | 0.731 / 0.447 | 0.711-0.741 / 0.440-0.460 |

Recall is 1.000 in every run except the image recall of the tilt-series long test (0.776 / 0.908,
previous 0.789 / 0.904). The lowest of the six runs is at most 2.7% below the median for the outlier
tests (limit 5%) and 6.0% for the index tests (limit 20%).

The tilt-series long baseline is LOWER than the covariance baseline it replaces. With PPCA
coordinates the isolation forest flags 20% of the particles (17% with covariance; 10% are outliers),
the robust covariance detector is told to flag the mean of the other two detectors' fractions, and
its surplus falls on the most outlying clean state: 50 to 58 clean particles of 1,286 are flagged in
round 1 against 30 before. All 143 outlier particles are found by both estimators.

The sections below describe earlier baselines and are kept as history.

## SPA baselines (from OLD ~/recovar; replaced 2026-12-28)
- `long_generated/all_scores.json` — generated from OLD ~/recovar code
- `tiny_baseline.json` — generated from OLD ~/recovar code

## ET baselines (from current branch; replaced 2026-12-28)
- `long_generated/all_scores_cryo_et.json` — regenerated from branch
  `claude/clean-embedding-ordering_allpass` (2026-03-24). NOT from ~/recovar.
  Reason: embedding ordering change (sorted-original vs halfset-concatenated)
  causes KMeans to produce different clusters, giving different but equally
  valid outlier classification. Old baseline was incompatible with new ordering.

## Cryo-ET baselines on dosed tilt series (2026-10-18)
The simulator used to drop the per-tilt dose: it appended dose and tilt as CTF columns
11-12 while the generators already return 11 columns, so cryo-ET fixtures had dose 0
(`rlnMicrographPreExposure=0`). With the fix, tilts carry 1.5-19.5 e/A^2, which makes the
data harder. These cryo-ET baselines were regenerated on the dosed data from the control
cryoet-dev `1af04bd53` + the dose fix (`bb37e9097`), H100, custom CUDA library:
- `../run_test_all_metrics/long_generated/all_scores_cryo_et.json`: job 15788276; legacy
  alias keys (`constrasts_*`, `contrasts_*`, `pcs_relative_variance_*`) set to the values
  of the metrics they alias.

The two outlier-pipeline cryo-ET baselines were then regenerated again with junk detection
in round 1 only (78eafa9af), from the same control plus that commit (`bf539fd2d`):
- `long_generated/all_scores_cryo_et.json` (this folder): per-metric median of four runs,
  rounded to 4 decimals (Slurm job 15875161). Round-2 precision spans 0.723-0.768.
- `../pipeline_with_indices/cryo_et_baseline.json`: per-metric median of four runs (Slurm
  job 15875162). Round-2 particle precision spans 0.478-0.485.

Before 78eafa9af, junk detection in round 2 put its cutoff at the largest bend of a smooth
score curve and flagged anywhere from 10% to 80% of clusters run to run. The SPA outlier
and indices baselines still come from old ~/recovar; the SPA tests pass against them with
the change (job 15875163).

Old ~/recovar cannot produce these: it ignores the STAR dose and applies its own fixed
per-tilt dose model.

## All other regression baselines
All non-outlier baselines (compute_state, metrics, PDB trajectory, etc.)
remain from OLD ~/recovar and should NOT be regenerated from new code.
