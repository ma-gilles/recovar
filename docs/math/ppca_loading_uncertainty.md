# Uncertainty of the loadings in the PPCA E-step

This note derives the option `loading_uncertainty` of `recovar.ppca.ppca.EM`
(pipeline flag `--ppca-loading-uncertainty`). Implementing functions:
`_shell_averaged_loading_covariance`, `_loading_covariance_latent_precision`,
`E_M_step_batch_half` and the contrast-prior update in `EM`.

## Model

Image $i$ with pose $R_i$, CTF $C_i$, radial noise variance $\sigma^2$ and contrast $c_i$:

$$
y_i = c_i\, C_i P_i (\mu + W z_i) + \varepsilon_i,\qquad
z_i \sim N(0, I_q),\qquad c_i \sim N(1, s^2),\qquad
W_k(\xi) \sim N\!\big(0, \tau^2(|\xi|)\big).
$$

$P_i$ slices the volume at pose $R_i$. $W$ is restricted to a real-space support
(the mask). The EM of `EM` integrates over $z_i$ and $c_i$ and returns the mode in
$W$ (M-step: `_pcg_hard_mstep`, see `masked_mstep.md`).

## What goes wrong with the mode in W

The likelihood is invariant under $W \to W G$, $z \to G^{-1} z$ for any invertible
$q\times q$ matrix $G$. Only the prior of $z$ fixes $G$, so the images determine
the scale of a component with about one unit of information per image. The
log-prior of $W$, $\sum_\xi |W_k(\xi)|^2/\tau^2$, changes with that same scale by
about one unit per free voxel of the component. When the free voxels are as many
as the images, the mode in $W$ is therefore pulled towards a smaller scale,
whatever the signal-to-noise ratio of each voxel. Three symptoms follow:

1. the fitted loadings carry a fraction of the true power, by the same factor in
   every well-determined shell;
2. the latents inflate to compensate: $\frac1N\sum_i E[z_i z_i^T \mid y_i]$ has
   trace well above $q$ (it equals $q$ at a maximum-likelihood stationary point);
3. with a contrast model, the prior of $z$ resists the inflated latents and the
   contrast absorbs part of the difference: $E[c_i]$ drifts above one.

The mode is a poor summary here: a Gaussian prior in many dimensions has its mass
on a shell of radius $\sqrt{d}$ in prior units, not at its mode.

## Variational E-step

Treat $W$ as a latent with a factorised posterior $q(W)\,\prod_i q(z_i, c_i)$
(variational Bayes for PCA, Bishop 1999). The update of $q(z_i, c_i)$ replaces
every function of $W$ by its expectation under $q(W)$. The only term quadratic in
$W$ is the latent precision

$$
H_i = \frac{1}{\sigma^2} W^T P_i^T C_i^2 P_i W ,
\qquad
E_{q(W)}[H_i] = H_i(\bar W) + \sum_p \frac{C_i(p)^2}{\sigma^2(p)}\,
\operatorname{Cov}\big(W(R_i p)\big),
$$

where $p$ runs over the Fourier pixels of the image and $\bar W$ is the mean of
$q(W)$. The linear terms ($g_i$, $h_i$ in the code) use $\bar W$ unchanged. So the
E-step is the usual one with $H_i$ increased by the second term, for the Gaussian
posterior of $z_i$ and for the contrast posterior alike
(`contrast_posterior.solve_latent_posterior` receives the increased $H_i$).

The update of $q(W)$ given the latent moments is Gaussian with precision
$A(\xi) + \Lambda(\xi)$ per Fourier voxel,

$$
A(\xi) = \sum_i \frac{C_i^2}{\sigma^2}\, E[c_i^2 z_i z_i^T] \ \text{(backprojected)},
\qquad \Lambda(\xi) = \tau^{-2}(|\xi|)\, I_q ,
$$

and its mean is the M-step solution already computed. Nothing changes in the
M-step.

### Approximations

- **Fourier-diagonal covariance.** $\operatorname{Cov}(W(\xi)) = (A(\xi)+\Lambda(\xi))^{-1}$
  ignores the coupling between Fourier voxels created by the support constraint
  and by the gridding kernel.
- **Support fraction.** A component restricted to a support that fills a fraction
  $f$ of the box has $f$ times as many free parameters. For a covariance that
  varies slowly in Fourier space this leaves a fraction $f$ of the variance in each
  Fourier voxel, so the covariance is multiplied by $\sqrt{f_k f_l}$ (per-component
  masks under multi-mask).
- **Shell average.** The covariance is averaged over Fourier shells,
  $\bar\Sigma(r)$. The added precision then does not depend on the pose:
  $\sum_p C_i(p)^2/\sigma^2(p)\ \bar\Sigma(|p|)$, one matrix product per batch.
  This assumes the views cover the sphere evenly enough.

The first E-step has no covariance (the loadings are the random start). Each
later E-step uses the covariance implied by the latent moments of the previous
one.

### Size of the term

With even coverage, $A(\xi) \approx \frac{N}{2r}\frac{C^2}{\sigma^2} E[zz^T]$ at
radius $r$, and summing over the pixels of an image gives

$$
\sum_p \frac{C^2}{\sigma^2}\,\bar\Sigma(|p|) \;\approx\; \frac{f\,V}{N}\; E[zz^T]^{-1},
$$

with $V$ the number of Fourier voxels where the data dominate the prior. The
correction is of order (free voxels) / (images), the same ratio that sets the
shrinkage of the mode.

## Amplitude of the prior

The covariance term removes the shrinkage only if the prior is calibrated, that
is if the posterior second moment of the loadings matches the prior variance on
average. The objective is invariant under $W \to \alpha W$, $z \to z/\alpha$ in
its likelihood term, and its derivative along that direction gives, at a fixed
point of the E- and M-steps,

$$
\sum_i \mathrm{tr}\,E[z_i z_i^T \mid y_i] - Nq
  \;=\; \sum_{\xi,k} \Lambda_k(\xi)\,|E[W_k(\xi)]|^2 \;-\; \gamma ,
\qquad
\gamma = \sum_i \mathrm{tr}\big(D_i\, E[c_i^2 z_i z_i^T \mid y_i]\big),
$$

with $D_i$ the latent precision that the covariance term adds for image $i$.
$\gamma$ is the number of loading parameters that the data determine (for the
exact covariance, $\gamma = \sum_{\xi,k} 1 - \Lambda_k(\xi)\,\mathrm{Cov}(W)_{kk}(\xi)$).
A prior that is too tight leaves the left-hand side positive (latents inflated),
a prior that is too loose leaves it negative. The prior variance from
`estimate_hybrid_shell_prior_from_data` is therefore multiplied by one amplitude
$a$, re-estimated after every M-step from the fourth iteration on with MacKay's
fixed-point rule

$$
a \leftarrow a \cdot \frac{\sum_{\xi,k} \Lambda_k(\xi)\,|E[W_k(\xi)]|^2}{\gamma},
$$

whose fixed point is the stationary point of the variational objective in $a$
and, by the identity above, has $\frac1N\sum_i \mathrm{tr}\,E[z_i z_i^T] = q$.
$\gamma$ is accumulated in the E-step from the term that was actually added
(`E_M_step_batch_half`, `moments_out["determined_parameters"]`), so the rule is
consistent with the approximations of the covariance; the penalty is
`_prior_penalty`. Only the amplitude is learned: the shell profile and the equal
split between components are kept. One amplitude per component was tried on a
toy model and pruned components.

## Contrast prior

With the latent scale consistent, the contrast needs no separate normalisation.
Under this option the contrast prior is $N(1, s^2)$ and $s^2$ is a parameter with
the closed-form M-step

$$
s^2 = \frac1N \sum_i E\big[(c_i - 1)^2 \mid y_i\big]
    = \frac1N \sum_i \big(E[c_i^2\mid y_i] - 2E[c_i\mid y_i] + 1\big),
$$

which replaces the step `W *= mean(E[c])` of the default path. The prior mean is
fixed at one: a common factor of all contrasts is not identifiable from the mean
volume's scale.

## What to check

`iteration_data[k]["trace_Cz"]` is the trace of $\frac1N\sum_i E[z_i z_i^T\mid y_i]$.
It should approach $q$, and the logged ratio of the prior-amplitude rule should
approach one (`iteration_data[k]["prior_amplitude"]` is the amplitude).
`iteration_data[k]["mean_c_bar"]` should stay near one and `contrast_prior_std`
near the spread of the true contrasts.

## Limits

- The returned loadings are still the mean of $q(W)$: their total power stays
  below the truth in poorly determined shells (ordinary Wiener shrinkage).
- The M-step penalises the loadings $V$ while the data see $KV$ ($K$ the gridding
  kernel, close to one near the box centre). The covariance term ignores $K$, so
  it over-counts the free parameters away from the centre, most without a mask;
  the amplitude rule then settles on a tighter prior.
- The pipeline's separate embedding step does not use the covariance term. Use
  `--ppca-embed-use-em-contrasts` to keep the contrasts of the EM.
- A component of the heterogeneity along the mean volume is not separable from
  contrast by any estimator of this model; the split between the two is set by
  the priors.
