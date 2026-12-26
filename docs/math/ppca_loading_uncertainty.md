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

### Premultiplied CTFs

Images stored after multiplication by their CTF (`--premultiplied-ctf`) are
$\tilde y_i = C_i y_i = c_i\, C_i^2 P_i (\mu + W z_i) + C_i \varepsilon_i$: the same model with
the CTF $C_i^2$ and the noise variance $C_i^2 \sigma^2$. Every statistic of the E- and M-steps
is then that of $y_i$: for a model image $x$, $\tilde y^* C^2 x / (C^2 \sigma^2) = y^* C x /
\sigma^2$ and $|C^2 x|^2 / (C^2 \sigma^2) = |C x|^2 / \sigma^2$. The fit uses the noise variance
$(C_i^2 + 10^{-4})\, \sigma^2$ (`_image_ctf_evaluator`, `_image_noise_variance`,
`PREMULTIPLIED_NOISE_FLOOR`): the added term stands for noise that the CTF did not multiply,
keeps the whitening defined at the zeros of the CTF, and changes the weight of a pixel by the
factor $C^2/(C^2 + 10^{-4})$. The mean and the covariance estimator use the same model of a
premultiplied image without that term.

Two limits. A stack that was cropped in real space after the multiplication has, near the
zeros of the CTF, more noise and signal than $C^2$ predicts (the crop mixes neighbouring
frequencies); the statistics above weight those pixels by $C^2$, so they stay bounded, but the
squared norm of the whitened image does not. The noise update from the residuals
(`update_noise`) uses that norm and is refused for premultiplied images; the noise scale of
the cross-fit (`ppca_crossfit.md`) uses the norm of the image's projection on the model and
is not affected.

Check on simulated data (2026-12-25, noise level 10, contrast spread 0.3, same seed stored
before and after the multiplication; PC accuracy about the true mean, embedding accuracy):

| Data set | Images as recorded | Premultiplied | Covariance, premultiplied |
| --- | --- | --- | --- |
| IgG-1D, 100,000 single particles | 0.593, 0.633 | 0.585, 0.656 | 0.384, 0.048 |
| IgG-1D, 3,000 particles x 21 tilts | 0.587, 0.890 | 0.588, 0.889 | 0.469, 0.205 |
| Ribosembly, 3,000 particles x 21 tilts | 0.451, 0.684 | 0.449, 0.656 | 0.358, 0.199 |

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

## Contrast bias from loadings the data do not determine

With the model $y = c\,A(\mu + Wz) + \varepsilon$ the contrast multiplies the latent
precision: the posterior of $z$ given $c$ has precision $I + c^2(H + D)$, with $D$ the added
term of the variational E-step. Integrating $z$ out leaves the factor
$\det\!\big(I + c^2(H + D)\big)^{-1/2}$ in the posterior of $c$. For a component the data
determine, $D$ is small and the factor comes with the fit of the image along that
component. For a component whose loadings are still at their prior, $D$ is large and
nothing balances it: where $c^2 D \gg 1$ each such component multiplies the posterior of
$c$ by $1/c$. The contrast is pulled below one, by more the more undetermined components
there are and the less the image says about its contrast ($\nu = |A\mu|^2$ small). It is an
artefact of the factorised posterior: the bound charges the latent for the uncertainty of
the loadings and has no term that gives it back.

Measured mean $E[c]$ of the fit: on single-particle sets at noise level 10 (ten components)
0.76 to 0.88 at the third iteration and 0.96 to 0.98 at the last, so the fit recovers once
the loadings are determined. On synthetic tilt series at noise level 30 with a focus and a
complement mask (30 components, one latent and one contrast per tilt image) it stayed at
0.29 to 0.35; the fit then leaves most of the mean in every residual, the components fit
the mean, and no heterogeneity is found (every score zero). Ten components on the same data
reach 0.77 and work.

Two options of the fit remove or reduce it. Both leave the cross-fitted latent model and
the embedding unchanged ($y = c\,A(\mu + Wz)$, one contrast per particle).

- `--ppca-fit-contrast mean` (`contrast_scales` of `EM`), the pipeline default with the
  variational E-step: in the fit the contrast multiplies the mean only,
  $y = c\,A\mu + AWz$. The posterior of $(c, z)$ is jointly Gaussian
  (`_mean_contrast_posterior`), the evidence of the latent does not depend on $c$, and
  there is no bias; the latent then carries the amplitude of the deviation. Results:
  `contrast_in_ppca_em.md`, "Contrast on the mean only".
- `--ppca-tilt-latent particle` (`tilt_latent` of `EM`): the tilt images of a particle
  share one latent and one contrast in the E-step, the model of the data. The statistics
  add up over the particle (`group_ids` of `E_M_step_batch_half`), so the contrast is read
  from all its tilt images at once: mean $E[c]$ 0.90 to 0.92 on the two masked sets above,
  1.00 with ten components. It reduces the bias without removing it. On its own it embeds
  worse than the first option; with the other half-set's mean in the E-step and the starting
  prior from the signal spectrum of the mean it is the default for tilt series, together
  with the first option (`contrast_in_ppca_em.md`, "Tilt series").

`test_undetermined_loadings_bias_the_particle_contrast_low_but_not_the_mean_contrast`
(`tests/unit/test_ppca.py`) reproduces the bias and its absence on a toy problem.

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
