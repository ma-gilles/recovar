# PPCA eigenvalues from images held out of the loading fit

This note derives the option `heldout_images` of `recovar.ppca.ppca.EM` (pipeline flag
`--ppca-heldout-refit N`). Implementing functions: `_latent_statistics`,
`_fit_latent_covariance`, `_diagonalize_latent_covariance` and
`_refit_latent_covariance_on_heldout`.

## Model

Same model as `ppca_loading_uncertainty.md`, with the latent covariance written out:

$$
y_i = c_i\, C_i P_i (\mu + U z_i) + \varepsilon_i,\qquad z_i \sim N(0, B).
$$

$U$ is the orthonormal basis of the fitted loadings, $W = U\,\mathrm{diag}(\sqrt{s})\,V^T$.
The EM of `EM` fixes the prior of the latents to the identity and lets $W$ carry the
scale, so its estimate of $B$ in the coordinates of $U$ is $\mathrm{diag}(s)$. The
eigenvalues $s$ are what the pipeline stores: they are the prior of the regularised
embedding, they scale the variance map, and they are the prior for any image embedded
later.

## Two biases of the fitted eigenvalues

1. **Shrinkage.** The M-step returns the mode of $W$ under its Gaussian prior. The
   prior pulls the scale of every component down by an amount that depends on the
   number of free voxels, not on the signal (see `ppca_loading_uncertainty.md`). On
   synthetic data with a mask, $\sum s$ is 0.2 to 0.3 of the truth.
2. **Selection.** $U$ is chosen to explain the fitting images, so the variance of
   those images along $U$ includes the noise that $U$ was fitted to. Re-estimating
   $B$ on the fitting images with $U$ fixed removes the shrinkage and keeps this
   second bias: the estimate is 1.2 to 3.2 times the truth on synthetic data, and
   1.8 to 6.5 times the variance measured on new images of real data without a mask.

Neither bias is present in the likelihood of images that did not take part in the
fit of $U$.

## Estimator

Leave $n$ images out of the loading fit. With $U$ fixed, take the maximum-likelihood
$B$ of those images:

$$
\hat B = \arg\max_B \sum_{i \in \text{held out}} \log p(y_i \mid U, B).
$$

This is a $q \times q$ problem. It is solved by EM on $B$ alone
(`_fit_latent_covariance`). With whitened operators $A_i = C_i P_i/\sigma$, the
per-image statistics (`_latent_statistics`) are

$$
H_i = (A_i U)^T (A_i U),\quad g_i = (A_i U)^T y_i,\quad h_i = (A_i U)^T A_i\mu,
$$

and for $c_i = 1$ each iteration is

$$
\Sigma_i = (B^{-1} + H_i)^{-1},\quad m_i = \Sigma_i (g_i - h_i),\quad
B \leftarrow \frac1n \sum_i \big(\Sigma_i + m_i m_i^T\big).
$$

With a contrast model the moments $E[z z^T \mid y_i]$ are those of the
contrast-marginalised posterior of the E-step (`contrast_posterior.solve_latent_posterior`,
evaluated in the coordinates $z = L z'$, $B = L L^T$, in which the prior is the
identity), with the contrast prior the EM ended with.

The loadings are then replaced by $W = (U R)\,\mathrm{diag}(\sqrt{\hat s})$ with
$\hat B = R\,\mathrm{diag}(\hat s)\,R^T$, and the latent posteriors are re-expressed in
these coordinates so that $W z$ is unchanged (`_refitb_coordinate_change`). The fitted
subspace, the embedding from the EM posteriors and the volumes they describe do not
change; only the eigenvalues and the rotation within the subspace do.

The loadings are treated as known here (no loading-covariance term), because every
consumer of the eigenvalues does the same: the pipeline embedding, the variance map
and the embedding of new images all use $U$ as a fixed basis.

## Multi-mask fits

Components belong to masks and cannot be rotated across masks. The update keeps $B$
block diagonal over the mask groups (the off-block entries are set to zero after each
iteration, which is the maximum-likelihood update under that constraint) and each
block is diagonalised on its own (`_diagonalize_latent_covariance`).

## The held-out images

They are drawn at random, half from each half-set
(`recovar.commands.pipeline._select_ppca_heldout_images`). Their latent posteriors are
an E-step under the fitted model, so they are embedded like the other images; they are
only absent from the M-step of the loadings.

## Tilt series

The EM fits the loadings with one latent per tilt image, while the pipeline embeds one
latent per particle. The held-out set is made of whole particles, and the statistics
$H, g, h, t, \nu, |y|^2$ of a particle are the sums over its tilt images
(`_latent_statistics`), so $\hat B$ is the covariance of the per-particle latent that
the embedding estimates, with one contrast per particle when a contrast model is on.

## Limits

- The noise update (`update_noise`) and the in-sample refinements (`refitb_every`,
  `projcov_every`) are refused together with held-out images.
