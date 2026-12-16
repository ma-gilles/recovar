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
It equals $q$ only if the amplitude of the prior on $W$ is calibrated (see Limits):
at a fixed point it exceeds $q$ by (penalty on the loadings $-$ number of
parameters the data determine)$/N$. Values above $q$ mean the loadings are
under-scaled for their prior, values below $q$ the opposite.
`iteration_data[k]["mean_c_bar"]` should stay near one and `contrast_prior_std`
near the spread of the true contrasts.

## Limits

- The returned loadings are still the mean of $q(W)$: their total power stays
  below the truth in poorly determined shells (ordinary Wiener shrinkage).
- The pipeline's separate embedding step does not use the covariance term. Use
  `--ppca-embed-use-em-contrasts` to keep the contrasts of the EM.
- A component of the heterogeneity along the mean volume is not separable from
  contrast by any estimator of this model; the split between the two is set by
  the priors.
- The covariance term is approximate. Against the exact posterior of $W$ in a small dense
  model (a $10^3$ grid, 3000 Fourier slices with trilinear interpolation, unit noise, $q=1$,
  the prior of the production M-step), the added precision $\sum_p \mathrm{Cov}(W)(R_i p)$
  from the lumped, shell-averaged covariance is 1.1 to 1.6 times the exact value when the
  component is restricted to a support of 3% to 26% of the box (1.1 to 1.2 times when the
  prior is at least as strong as the data). Without a mask it is 1.6 times the exact value
  where the data dominate and 0.7 times where the prior dominates. These factors are of
  order one and do not explain where `trace_Cz` ends; the fixed prior amplitude does (next
  item).
- The amplitude of the prior on $W$ is not re-estimated. With the variational
  E-step the latent trace reaches $q$ only if that amplitude is calibrated: at a
  fixed point
  $\sum_i \operatorname{tr}E[z_i z_i^T] - Nq = \sum_{\xi,k}\Lambda_k|E[W_k]|^2 - \gamma$
  with $\gamma = \sum_i \operatorname{tr}(D_i\,E[c_i^2 z_i z_i^T])$ the number of
  parameters the data determine and $D_i$ the added precision. Re-estimating one
  amplitude with MacKay's fixed-point rule (amplitude $\times$ penalty$/\gamma$
  each iteration) was implemented in `79deea987` and removed again: it improved
  the contrast slightly when the signal is strong (contrast error 0.086 against
  0.100 on IgG-1D, 0.215 against 0.280 on Ribosembly, 100k images, noise level
  1), but at low signal-to-noise the amplitude runs away to zero and the
  components vanish (noise level 10 and above, 5NRL at noise level 1, tilt
  series of 5NRL). The factorised posterior counts every loading as determined
  whenever the latent second moments are non-zero, also when they are only the
  prior's, so the bound favours the empty model. The prior of the pipeline
  (`estimate_hybrid_shell_prior_from_data`) stays in place, and `trace_Cz`
  reports the remaining mismatch.

## One prior variance per component and shell (`--ppca-pc-prior ml`)

Implementing functions: `_per_component_shell_prior` (update), `_shell_averaged_loading_covariance`
(posterior covariance and, for MacKay's update, the fraction of each shell the data determine),
`_component_shell_statistics` (diagnostics), options `pc_prior` and `pc_prior_update` of
`recovar.ppca.ppca.EM`.

The model above gives every component the same prior, $W_k(\xi) \sim N(0, \tau^2(|\xi|))$, with
$\tau^2$ the total shell variance of the data divided by $q$. The components carry very different
variances: a weak component gets a prior far wider than its signal, so its noise is not shrunk
(the half-set fits of the cross-fit agree on only the first several directions on real data). The
option gives each component its own shell variance, $W_k(\xi) \sim N(0, \tau_k^2(|\xi|))$, and
estimates it by type-II maximum likelihood. Under the factorised posterior $q(W)$ the EM update of
$\tau^2_k$ maximises $E_{q(W)} \log p(W \mid \tau^2)$:

$$
\tau_k^2(s) = \frac{1}{|S_s|} \sum_{\xi \in S_s} \Big( |\bar W_k(\xi)|^2 + \operatorname{Cov}\big(W(\xi)\big)_{kk} \Big),
$$

with $S_s$ the Fourier voxels of shell $s$ and $\operatorname{Cov}$ the shell-averaged posterior
covariance above. A component restricted to a real-space support that fills a fraction $f_k$ of the
box has about $f_k |S_s|$ free coefficients in shell $s$ and, drawn from its prior, $E|W_k(\xi)|^2 =
f_k \tau_k^2$ (the same factor as in its posterior covariance above), so the update divides the right
side by $f_k$; a shell without data then keeps its variance. This is variational Bayesian PCA with automatic relevance determination (Bishop
1999), with one relevance parameter per component and shell: where a component has no signal its
variance decreases towards zero and its loading with it. The update starts after a few EM
iterations (`pc_prior_start`), when the loadings have left their random start, and every variance
is kept above $10^{-6}$ times the shared prior of its shell so that the M-step stays well
conditioned. The prior is no longer invariant under rotations of the components; the likelihood
still is, so the rotation is set where the data say little, in favour of concentrating the signal
of a shell in few components.

### The update: EM or MacKay's (`--ppca-pc-prior-update`)

Given the latent moments, the shell's loadings have a Gaussian posterior and the marginal likelihood
of $\tau_k^2(s)$ is stationary where $\tau_k^2 = |S_s|^{-1} \sum_{\xi} (|\bar W_k|^2 +
\operatorname{Cov}_{kk})/f_k$, the EM update above. Writing $\gamma_k(s) = 1 - |S_s|^{-1}
\sum_\xi \operatorname{Cov}(W(\xi))_{kk} / \tau_k^2$ for the fraction of the shell's coefficients
that the data determine (0 where they say nothing, 1 where they fix the loading; the support
fraction cancels), the same condition reads $\tau_k^2 = |S_s|^{-1} \sum_\xi |\bar W_k|^2 / (f_k
\gamma_k)$, MacKay's (1992) update (`--ppca-pc-prior-update mackay`). The two iterations have the
same fixed points and differ in speed. For one coefficient with data precision $a$ and a signal
whose maximum-likelihood variance gives it a signal-to-noise ratio $x = a \tau^2$, the distance to
the fixed point shrinks per iteration by $(1 + 2x)/(1 + x)^2 = 1 - x^2/(1+x)^2$ with EM and by
$1/(1 + x)$ with MacKay's update: at $x = 0.1$, 0.99 against 0.91, about 280 iterations against 24
for a tenfold reduction. High shells and weak components have small $x$, so after the default 20
EM iterations their variances are still near their starting value. Where a component's signal is
below the noise ($\tau^2 \to 0$ is the maximum) EM slows down as $\tau^2$ shrinks, while MacKay's
update keeps shrinking it by a constant factor. In a shell where the data determine less than one
coefficient ($f_k |S_s| \gamma_k < 1$, e.g. beyond the images' Nyquist) MacKay's ratio is 0/0 and
the EM update, which then leaves the variance unchanged, is used.

Diagnostics stored with the cross-fit summary: `component_fsc`, the Fourier shell correlation of
each component between the two fits without a half-set (in the coordinates of the joint loadings),
`component_power` and `component_fold_power`, and the final `pc_prior_shells`.
