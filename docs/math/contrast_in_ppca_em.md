# Contrast marginalization in the PPCA EM

## Model

Per-image forward model with contrast:

$$
y_n = c_n \, P_n(W z_n + \mu) + \varepsilon_n,
\qquad z_n \sim \mathcal{N}(0, I_K), \quad \varepsilon_n \sim \mathcal{N}(0, \sigma_n^2 I).
$$

After noise-whitening ($\tilde y = y/\sigma$, $\tilde P = P \cdot \mathrm{CTF}/\sigma$):

$$
\tilde y_n = c_n \, \tilde P_n(W z_n + \mu) + \tilde\varepsilon_n.
$$

$W$ is $(N_\mathrm{vol}, K)$ in Fourier and is kept orthogonalized as $W = U S$
after each M-step SVD, so $\Sigma = W W^* = U S^2 U^*$.

## E-step: sufficient statistics

Let $B_n = \tilde P_n W$ (noise-whitened projected basis, shape $(K, N_\mathrm{pix})$).
With Hermitian half-spectrum weights $w$, the six sufficient statistics per image are:

| Symbol | Code name | Formula | Shape |
|--------|-----------|---------|-------|
| $H_n$ | `AU_t_AU` | $\operatorname{Re}(B_n^* \operatorname{diag}(w)\, B_n)$ | $(K,K)$ |
| $g_n$ | `AU_t_images` | $\operatorname{Re}(B_n^* \operatorname{diag}(w)\, \tilde y_n)$ | $(K,)$ |
| $h_n$ | `AU_t_Amean` | $\operatorname{Re}(B_n^* \operatorname{diag}(w)\, \tilde P_n\mu)$ | $(K,)$ |
| $t_n$ | `image_T_A_mean` | $\operatorname{Re}(\tilde y_n^* \operatorname{diag}(w)\, \tilde P_n\mu)$ | scalar |
| $\nu_n$ | `A_mean_norm_sq` | $\|\tilde P_n\mu\|_w^2$ | scalar |
| $\|y\|^2_n$ | `image_norms_sq` | $\|\tilde y_n\|_w^2$ | scalar |

These are computed in `_e_step_half_inner` from the existing
noise-whitened half-spectrum quantities.

When `disc_type_mean="cubic"`, `EM_step_half` precomputes periodic cubic
B-spline coefficients once per EM step via `core.precompute_cubic_coefficients`
before `_e_step_half_inner` slices the mean. Passing raw Fourier samples
directly into cubic interpolation gives the wrong scale.

## E-step: latent posterior

Given the sufficient statistics, the per-image posterior over $(z, c)$ is
handled by `contrast_posterior.solve_latent_posterior()` with three modes:

- **none**: $c = 1$ deterministically.  Standard PPCA, no overhead.
- **profile**: MAP over $c$ via grid search (backward-compatible with RECOVAR).
- **marginalize**: exact quadrature over $c$ with the collapsed marginal score
  $J(c) = r(c) - q(c)^T A(c)^{-1} q(c) + \log\det A(c) - 2\log p(c)$,
  where $A(c) = I + c^2 H$, $q(c) = c(g - ch)$,
  $r(c) = \|y\|^2 - 2ct + c^2\nu$.

The solver returns the moments needed by the M-step:

| Moment | Used for |
|--------|----------|
| $E[z \mid y]$ | diagnostics |
| $E[cz \mid y]$ | RHS term 1 |
| $E[c^2 z \mid y]$ | RHS term 2 (mean correction) |
| $E[c^2 z z^T \mid y]$ | LHS |
| $E[c \mid y]$ | logging |

## Prior

The latent prior is $z \sim \mathcal{N}(0, I)$ always.  The signal scale
is absorbed into $W$: after SVD orthogonalization, $W = U \cdot \operatorname{diag}(S)$
and $\Sigma = W W^* = U S^2 U^*$.

The contrast solver's `lambdas` parameter is $\Lambda = I$ (the prior
covariance of $z$).  The Gram matrix $H = B^* B$ already absorbs $S$
through $W$.

**Warmup**: The first few EM iterations use random $W$, making $H \gg I$.
This causes the contrast posterior to collapse to the grid boundary.
We skip contrast estimation for the first 3 iterations
(`contrast_mode="none"`), then switch to the requested mode.

## M-step: contrast-weighted backprojection

The expected complete-data log-likelihood w.r.t. $(z_n, c_n)$ gives:

$$
\sum_n E_{z,c|y}\!\bigl[\|\tilde y_n - c_n \tilde P_n(W z_n + \mu)\|^2\bigr]
$$

Taking the gradient w.r.t. $W$ and setting to zero:

$$
\underbrace{\sum_n \tilde P_n^* \tilde P_n \otimes E[c_n^2 z_n z_n^T]}_{\text{LHS}}
\; W
=
\underbrace{\sum_n \tilde P_n^* \tilde y_n \, E[c_n z_n]^T}_{\text{RHS term 1}}
\;-\;
\underbrace{\sum_n \tilde P_n^* \tilde P_n \mu \, E[c_n^2 z_n]^T}_{\text{RHS term 2}}
$$

In the code (`E_M_step_batch_half`):

```
LHS(ξ) += backproject(CTF² ⊗ E[c²zz^T]_tri)    # CUDA fused kernel
RHS(ξ) += backproject(CTF · ỹ · E[cz]*)          # half-image adjoint
RHS(ξ) -= backproject(CTF · P̃μ · E[c²z]*)        # mean correction
```

When $c = 1$: $E[cz] = E[z]$, $E[c^2z] = E[z]$, $E[c^2zz^T] = E[zz^T]$,
and the two RHS terms combine to $\text{backproject}(\mathrm{CTF} \cdot (\tilde y - \tilde P\mu) \cdot E[z]^*)$
— identical to the original code.

## Contrast on the mean only (fit of the loadings)

`contrast_scales="mean"` of `EM` (`--ppca-fit-contrast mean`) fits the loadings under

$$
\tilde y_n = c_n \tilde P_n \mu + \tilde P_n W z_n + \tilde\varepsilon_n ,
$$

in which the latent carries the amplitude of the deviation ($z_n$ here is $c_n z_n$ of the
model above, so the loadings span the same subspace; their scale differs by
$E[c^2]^{1/2}$, and the cross-fit re-estimates the latent covariance under the model
above). With $c_n \sim \mathcal N(c_0, s^2)$ the posterior of $(c_n, z_n)$ is jointly
Gaussian, with precision and linear term

$$
\begin{pmatrix} \nu_n + 1/s^2 & h_n^T \\ h_n & I + H_n \end{pmatrix},
\qquad
\begin{pmatrix} t_n + c_0/s^2 \\ g_n \end{pmatrix},
$$

so the E-step is closed form, no quadrature (`_mean_contrast_posterior`). The M-step for
$W$ has the left-hand side $\sum_n \tilde P_n^* \tilde P_n\, E[z_n z_n^T]$ and the
right-hand side $\sum_n \tilde P_n^*\big(\tilde y_n E[z_n]^T - \tilde P_n\mu\, E[c_n z_n]^T\big)$.

The evidence of the latent does not depend on the contrast in this model, which removes
the contrast bias of the variational E-step (`ppca_loading_uncertainty.md`, "Contrast bias
from loadings the data do not determine"). The cross-fitted latent covariance, the contrast
prior and the embedding use $c_n \tilde P_n(\mu + W z_n)$ whichever model fitted the loadings.

It is the pipeline default with the variational E-step (`resolve_estimator_defaults`).
Embedding scores on synthetic sets (contrast of standard deviation 0.3; "masks" is a focus
and a complement mask, 30 components; one run each):

| Set | `particle` | `mean` |
|-----|-----------|--------|
| Single particle, IgG, noise 10 | 0.634 | 0.633 |
| Single particle, ribosome, noise 10 | 0.533 | 0.532 |
| Tilt series, IgG, noise 10 | 0.898 | 0.895 |
| Tilt series, IgG, noise 30 | 0.830 | 0.785 |
| Tilt series, ribosome, noise 10 | 0.773 | 0.741 |
| Tilt series, ribosome, noise 30 | 0.048 | 0.451 |
| Tilt series, IgG, masks, noise 10 | 0.758 | 0.878 |
| Tilt series, IgG, masks, noise 30 | 0.000 | 0.826 |
| Tilt series, ribosome, masks, noise 30 | not run | 0.631 |

All with the cross-fit means of `ppca_crossfit.md`, "The mean a fold is compared with".

## Tilt series

The tilt images of a particle share one conformation and, by default, one contrast
(`--shared_contrast_across_tilts`, for the covariance estimator too;
`--no-shared_contrast_across_tilts` estimates one per tilt image, and PPCA then embeds with
the pipeline's per-particle embedding). With the variational E-step the fit of the loadings
uses that model: the statistics of the tilt images of a particle are summed (`group_ids` of
`E_M_step_batch_half`) and the particle gets one latent and one contrast. This is
`--ppca-tilt-latent particle`, the default for tilt series. `--ppca-tilt-latent image`
treats every tilt image as an independent sample in the fit, as for single-particle images:
the loadings then estimate the same covariance with an E-step that does not know which
images belong together. With either fit the latent covariance, the contrast prior and the
posteriors of the cross-fit use one latent and one contrast per particle
(`ppca_crossfit.md`, "Tilt series"), and the pipeline embeds each particle with that
posterior.

**One contrast per tilt image.** With `--no-shared_contrast_across_tilts` and the per-particle
fit, the contrast of a tilt image is estimated only in the embedding, against a mean that
every tilt image entered with the weight of its particle. A tilt image that does not show the
particle (`pipeline_with_outliers` looks for those by their contrast) is then part of the
mean it is compared with, and its contrast comes out too high. The pipeline takes one more
step of the alternation between the contrasts and the mean of the model
$y_i = c_i A_i(\mu + W z_p) + \varepsilon$: the mean is estimated again with the contrasts
$c_i$ of the first embedding in the CTF, and the contrasts and coordinates are estimated
again against it (`_embed_again_with_ppca_components`, the second pass of
`--do-over-with-contrast`). The loadings $W$ stay those of the fit. On a synthetic set of
1,429 tilt-series particles in which 1,352 of the 10,000 tilt images show another volume,
the median contrast of those images goes from 0.20 to 0.09 (0.09 with the covariance
estimator, which fits twice), and `pipeline_with_outliers` finds 828 and 834 of them in its
first round in two runs, against 141 without the second pass and 857 with the covariance
estimator. Fitting the loadings again in the second pass, as the covariance path does, is
worse: particles of another volume have a low contrast in every tilt image, the second fit
gives them little weight, and they no longer stand out in the embedding (10 of 143 found by
the anomaly detection, against 143).

The per-particle fit needs three settings, which are its defaults
(`_resolve_ppca_fit_options`); without the first two it embeds worse than the per-image fit.

- **The mean of the E-step** (`--ppca-fit-mean otherhalf`, `statistics_means` of `EM`). The
  mean is reconstructed from every image, so it holds the noise of the image it is compared
  with. Let $T$ be the energy of the projected true mean in an image (whitened) and $S$ the
  sum over its pixels of CTF$^2$ over the data precision of the voxel, about (volume voxels /
  images): the inner product of the image's noise with its own contribution to the mean.
  The least-squares contrast against the unregularized mean is $(c^\ast T + S)/(T + S)$ for a
  true contrast $c^\ast$: pulled to one. On synthetic tilt series the contrast prior of the
  fit had standard deviation 0.13 against 0.315 around the true mean ($S \approx 1.4\,T$),
  and the contrast variance left over was fitted by a component (correlation 0.60 between
  a coordinate and the simulated contrast). A regularized mean of the same images gives
  $E[c] > 1$ instead. The E-step needs the expectation of the density given the other
  images: the images of each half-set are compared with the regularized mean of the other
  half-set (slope of the true contrast on the estimate 0.96, no component along the
  contrast). The M-step still subtracts the half-set average: with one mean per half-set
  the residuals of the two half-sets are offset and the loadings fit the offset.
- **The starting prior of the loadings** (`--ppca-prior-mean spectrum`). In shells with no
  reliable direct estimate the prior variance starts as a multiple of the shell power of
  the mean (`estimate_hybrid_shell_prior_from_data`). The power of the unregularized mean
  there is its reconstruction noise: at noise level 30 the last shell started at
  $9.2\times10^2$, against 2.0 around the true mean. The type-II update does not move a
  shell where the data say nothing, and with the variational E-step that prior variance is
  the posterior variance of the loadings, which enters the latent precision for every pixel
  of every tilt image of the particle. The latent is then shrunk to zero, the loadings
  receive no data and their covariance stays the prior: nine of ten components ended with
  their starting prior at every shell. This is a stationary point of the bound reached from
  the start, not a property of the model. The scaffold now uses the signal spectrum of the
  mean estimated for its regularization (from the half-set FSC), and the direct estimate is
  taken around the regularized mean.
- **The update of the per-component prior** (`--ppca-pc-prior-update mackay`). From the
  lower start the EM update regrows the variance of shells with weak signal slowly; MacKay's
  update has the same fixed points and reaches them in far fewer iterations
  (`ppca_loading_uncertainty.md`, "The update: EM or MacKay's"). It also switches off the
  components that the data do not support.

Synthetic tilt series (21 tilts per particle, 3000 particles, simulated contrast of standard
deviation 0.3), embedding score / component score against the true components:

| Case | Per-image fit | Per-particle fit |
|------|---------------|------------------|
| IgG, noise 10 | 0.895 / 0.477 | 0.890 / 0.588 |
| IgG, noise 30 | 0.785 / 0.288 | 0.798 / 0.469 |
| IgG, focus mask, noise 10 | 0.875 / 0.616 | 0.898 / 0.699 |
| IgG, focus mask, noise 30 | 0.828 / 0.452 | 0.803 / 0.606 |
| IgG, focus and complement masks, noise 30 | 0.826 / 0.451 | 0.808 / 0.607 |
| Ribosome assembly, focus mask, noise 10 | 0.794 / 0.494 | 0.796 / 0.582 |
| Ribosome assembly, focus mask, noise 30 | 0.625 / 0.257 | 0.714 / 0.494 |
| Ribosome assembly, focus and complement masks, noise 10 | 0.804 / 0.488 | 0.809 / 0.591 |
| 5NRL, noise 10 | 0.000 / 0.001 | 0.542 / 0.175 |

The components are closer to the truth in every case; the embedding is within 0.03 except
where it improves. For single particles the three settings change little (embedding score
0.01 lower to 0.04 higher with a mask, 0.00 to 0.06 lower without one, no gain on
experimental data sets) and they stay off.

Experimental data (EMPIAR-10499, 10 tilts per particle, 16,466 particles fitted and 2,000
held out). Each held-out particle's Fourier pixels are split at random into two halves; the
particle is embedded from one half and the other half is predicted from that embedding. The
whitened residual energy the ten components remove beyond the mean, per particle:

| Fit | Per-image fit | Per-particle fit |
|-----|---------------|------------------|
| Without contrast correction | 13.0 | 16.4 |
| With `--correct-contrast` (beyond a free contrast per particle) | 2.8 | 7.2 |

On the synthetic tilt series this quantity is higher for the per-particle fit in all 15 cases
run with both fits, as is the component score, and the ratio of the two fits' values follows
the difference in component score (rank correlation 0.83; the values span 0.01 to 130 across
cases, and their plain difference does not follow it). The largest component of the per-particle fits is the
mean at low resolution (93% of its energy below 125 Å, cosine 0.92 with the mean there),
with or without contrast correction, and the first component of the per-image fits has the
same cosine: contrast correction does not remove this direction on these data. After it the
per-image fits have one or two components before the eigenvalues drop more than tenfold to a
flat floor; the eigenvalues of the per-particle fits fall off gradually.

Known limit. When the states differ in mass (the ribosome assembly intermediates), the
per-particle fit gives part of that difference to the contrast: correlation of the estimated
with the simulated contrast 0.69 to 0.74 at noise level 10, against 0.80 to 0.81 with the
per-image fit, and contrasts spread too wide (slope of the truth on the estimate 0.54 to
0.66). In $y = c\,A\mu + AWz$ the two descriptions $c\,\mu + Wz = (c - \gamma^\top z)\,\mu +
(W + \mu\gamma^\top) z$ give the same images, and the shell prior charges a multiple of the
mean in a loading more than the contrast prior charges the same variance. Three changes of
the model were tried and rejected, because each ended with a loading equal to the mean, which
the cross-fit cannot separate from the contrast: an unpenalized step along this direction
after the M-step, a prior with a free variance along the mean, and a contrast prior whose
mean follows the latent, $c \mid z \sim N(1 + \gamma^\top z, s^2)$. Conformational changes
(IgG) are not affected (correlation 0.94 against 0.93).

Not supported for tilt series: a reduced fitting box (`--ppca-downsample-resolution` other
than `auto`, which keeps the pipeline box), `--ppca-embed-use-em-contrasts`, and the
projected-covariance and RefitB refinements.

## Code references

| What | Where |
|------|-------|
| Sufficient statistics | `recovar/ppca/ppca.py:_e_step_half_inner` |
| Contrast solver | `recovar/ppca/contrast_posterior.py:solve_latent_posterior` |
| Backprojection | `recovar/ppca/ppca.py:E_M_step_batch_half` |
| Cubic mean preparation | `recovar/ppca/ppca.py:_prepare_mean_estimate_for_slicing` |
| Eigenvalue / warmup | `recovar/ppca/ppca.py:EM` (loop body) |
| EM threading | `recovar/ppca/ppca.py:EM_step_half` |
| Tilt-series batching | `recovar/ppca/ppca.py:_iter_processed_batches_half` |
| Tilt-series option checks | `recovar/commands/pipeline.py:_run_ppca_refinement` |
| Defaults of the tilt-series fit | `recovar/commands/pipeline.py:_resolve_ppca_fit_options` |
| Mean of the E-step statistics | `recovar/ppca/ppca.py:_e_step_half_inner` (`mean_for_statistics`) |
| Per-particle posteriors (tilt series) | `recovar/ppca/ppca.py:_posteriors_from_statistics` |
| Shared tilt contrast default | `recovar/commands/pipeline.py:_resolve_shared_tilt_contrast` |
| Second pass for one contrast per tilt image | `recovar/commands/pipeline.py:_embed_again_with_ppca_components` |
| Spectral eigendecomp | `recovar/ppca/contrast_posterior.py:_spectral_decomposition` |
