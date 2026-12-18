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

For cryo-ET the EM treats every tilt image as an independent sample with its own latent and
contrast, exactly as for single-particle images; only the batching differs (whole particles
are packed into each batch). The fitted loadings estimate the same covariance. The latent
covariance, the contrast prior and the posteriors of the cross-fit then use one latent and
one contrast per particle, shared by its tilt images (`ppca_crossfit.md`, "Tilt series"), and
the pipeline embeds each particle with that posterior. One contrast per particle is the
pipeline default for tilt series (`--shared_contrast_across_tilts`, for the covariance
estimator too); `--no-shared_contrast_across_tilts` estimates one per tilt image, and PPCA then
embeds with the pipeline's per-particle embedding.

Tying the tilts of a particle to one latent and one contrast inside the E-step of the fit
(summing the statistics over the particle, `group_ids` of `E_M_step_batch_half`) is the
option `--ppca-tilt-latent particle`; the default is `image`. On synthetic tilt series (21
tilts, 3000 particles, contrast of standard deviation 0.3) the per-particle fit embedded
worse than the per-image fit with the contrast on the mean only: embedding score 0.60
against 0.83 with a focus and a complement mask at noise level 30, and 0.73 against 0.79
with one mask. With the masks one of its components followed the contrast (correlation 0.60
between a coordinate and the simulated contrast, against 0.11).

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
| Per-particle posteriors (tilt series) | `recovar/ppca/ppca.py:_posteriors_from_statistics` |
| Shared tilt contrast default | `recovar/commands/pipeline.py:_resolve_shared_tilt_contrast` |
| Spectral eigendecomp | `recovar/ppca/contrast_posterior.py:_spectral_decomposition` |
