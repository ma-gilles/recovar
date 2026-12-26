# Cross-fitted latent model for PPCA

This note derives the option `crossfit_images` of `recovar.ppca.ppca.EM` (pipeline flags
`--ppca-crossfit` and `--ppca-crossfit-covariance-images N`). Implementing functions:
`EM` (`fit_datasets`), `_fold_span_bases`,
`_latent_statistics`, `_fit_latent_covariance`, `_diagonalize_latent_covariance`,
`_crossfit_latent_model`, `_latent_posteriors`, and in the pipeline
`_select_ppca_crossfit_images` and `_build_ppca_embedding_outputs`.

## Model

Same model as `ppca_loading_uncertainty.md`, with the latent covariance written out:

$$
y_i = c_i\, C_i P_i (\mu + U z_i) + \varepsilon_i,\qquad z_i \sim N(0, B),\qquad
c_i \sim N(1, s^2).
$$

$U$ is the orthonormal basis of the fitted loadings, $W = U\,\mathrm{diag}(\sqrt{s_W})\,V^T$.
The EM of `EM` fixes the prior of the latents to the identity and lets $W$ carry the
scale, so its estimate of $B$ in the coordinates of $U$ is $\mathrm{diag}(s_W)$. The
eigenvalues are what the pipeline stores: they are the prior of the embedding, they
scale the variance map, and they are the prior for any image embedded later.

## Three biases of a fit that reuses its images

1. **Shrinkage of the eigenvalues.** The M-step returns the mode of $W$ under its
   Gaussian prior. The prior pulls the scale of every component down by an amount that
   depends on the number of free voxels, not on the signal (see
   `ppca_loading_uncertainty.md`).
2. **Selection.** $U$ is chosen to explain the fitted images, so the variance of those
   images along $U$ includes the noise that $U$ was fitted to. Re-estimating $B$ on
   the fitted images with $U$ fixed removes the shrinkage and keeps this bias.
3. **Self-influence of the embedding.** The noise of image $i$ is part of $W$: the
   M-step adds $C_i P_i^T y_i\, E[z_i]^T$ to its right-hand side. Projecting $y_i$ on
   $W$ therefore returns part of that noise as signal. With
   $G(\xi) = \big(\sum_j C_j^2 E[z_j z_j^T] + \tau^{-2}\big)^{-1}$ the covariance of
   the loadings at frequency $\xi$, the linear term $g_i - h_i$ of the latent posterior
   gains, to first order, $T_i\, E[z_i]$ with
   $T_i = \sum_\xi C_i^2(\xi)\,|y_i(\xi)|^2\, G(\xi)/\sigma^2$. The coordinates of
   fitted images are inflated along the directions the images themselves support, by
   an amount that grows with the noise and falls with the number of images. Images
   that were not fitted do not show it: under the same fit their coordinates have a
   smaller norm and separate the states better.

Biases 2 and 3 are the same event seen in $B$ and in $z_i$. None of the three is present
in the likelihood of an image under loadings that were fitted without it.

## Principle

The posterior of the latent of image $i$ under the full model is

$$
p(z_i \mid Y) \;\propto\; p(z_i) \int p(y_i \mid z_i, W)\; p(W \mid Y_{-i})\, dW ,
$$

where $Y_{-i}$ are the other images: the loadings that image $i$ should be compared
with are those informed by everything except image $i$. The usual E-step replaces
$p(W \mid Y_{-i})$ by a point at the mode of $p(W \mid Y)$, which contains $y_i$.
Cross-fitting replaces it by a point at loadings that were estimated without the
half-set of image $i$. The same substitution is made in the likelihood that defines $B$
and $s^2$.

Once the loadings do not depend on image $i$, the integral over their remaining
uncertainty has no first-order effect on $z_i$: the term $z^T T_i z$ that the
variational E-step adds to the latent precision (`ppca_loading_uncertainty.md`)
compensates the dependence of a joint fit, and applying it to independent loadings
counts the uncertainty of the loadings a second time. The cross-fitted statistics and
posteriors therefore take the loadings as known (`loading_cov_shell=None`). Measured
check: adding the term to the cross-fitted statistics shrank the sum of the eigenvalues
to 0.13 to 0.37 of the truth on two low-signal synthetic sets.

## Loadings without a half-set

After the fit on all images, the same EM is run on each half-set alone, from the same
start and with the same options (`EM` with `fit_datasets`). This gives $W_{-0}$ (fitted
on half-set 1) and $W_{-1}$ (fitted on half-set 0): no image of half-set $k$ entered
$W_{-k}$ at any iteration. The cost is one more EM run in total (two runs on half of the
images).

With the per-component prior of `ppca_loading_uncertainty.md` (`--ppca-pc-prior ml`) the
half-set fits take the prior learned on all images, held fixed from the iteration where the
fit on all images starts to update it (`pc_prior="fixed"` of `EM`). The prior is a
hyperparameter of the model, one variance per component and shell, and is fitted once on all
images like the noise variance; the loadings, which have one coefficient per voxel, are what
the cross-fit keeps away from the images they score. An earlier version learned the prior
again inside each half-set fit. With half of the images the evidence for a weak component is
halved, the update switches it off, and the span of $W_{-k}$ misses a component that $W$
keeps: on a synthetic set at noise level 10 after 80 EM iterations, $W$ kept three components
and one half-set fit two (cosine 0.004 between the third direction of the spans), so the
images of that half-set could not measure the third coordinate. Their posterior along it fell
back to the prior, and the estimate without the prior (`likelihood_mean`, read by the density
estimators) had a per-image precision with median condition number $3\times10^5$ against 6
after 40 iterations.

A cheaper construction was tried and rejected: keep the latent moments of the last
joint E-step and solve the M-step on the sums of one half-set. It removes the direct
term of bias 3, but the moments of the other half-set were computed with loadings that
had seen image $i$. With $S_j = (I + H_j)^{-1}$ the posterior covariance of image $j$,
the perturbation $\delta W = n_i\, m_i^T/N$ that image $i$ makes in the joint loadings
changes the moments by $\delta m_j = S_j\, m_i\,(n_i \cdot y_j)/N$, and the M-step on
half-set 1 returns

$$
n_i^T\, \delta W_{-0} \;\approx\; \frac{2}{N^2} \sum_{j} (n_i\cdot y_j)^2\; m_i^T S_j
\;\approx\; \frac{D}{N}\; m_i^T \bar S ,
$$

against $n_i^T \delta W = (D/N)\, m_i^T$ for the direct term ($D$ whitened pixels). The
leak is the direct term times the mean posterior covariance $\bar S$, which is close to
the identity when single images carry little signal: exactly where bias 3 matters. On
two low-signal synthetic sets the covariance fitted with these loadings was 3 to 5
times the truth. Iterating the EM a few more times on each half-set from these
loadings does not help either, because the EM forgets its start slowly in the same
regime.

The mean volume $\mu$ is still the one of all images; its dependence on a single image
is of order $1/N$ and is not amplified by a latent.

## The bases each image is compared with

$W_{-k}$ is estimated from half of the images, so the prior shrinks it more than the
joint $W$ (bias 1 again); its span differs slightly, and an independent EM run ends in
its own rotation of the latent coordinates. The latent coordinates must mean the same
thing for every image and for the stored basis: they are the coordinates $z$ along $U$.
Only the span of $W_{-k}$ is used, through two orthonormal-basis constructions
(`_fold_span_bases`). Let $U_{-k}$ be the orthonormal basis of that span that the SVD of
$W_{-k}$ returns, and $U_{-k}^T U = P \Sigma Q^T$. The singular values $\Sigma$ are the
cosines of the principal angles between the two spans, reported in
`posterior_info["crossfit"]["subspace_cosines"]`.

- The **aligned basis** $\tilde U_{-k} = U_{-k} P Q^T$ is the orthonormal basis of the span
  nearest to $U$ (orthogonal Procrustes). Its column $j$ is the direction that $W_{-k}$
  fits in place of $U_j$. The latent covariance is fitted with each image of half-set $k$
  measured along it (next section). Turned into loadings like $U$ below, it also gives the
  components of each half-set fit for the per-component diagnostics
  (`component_fold_power`, `component_fsc`).
- The **projection** $P_{-k} U$, $P_{-k} = U_{-k} U_{-k}^T$, is the part of each stored
  component that $W_{-k}$ can represent. The posterior of each image is computed with it
  (see "Posteriors and embedding"). In these terms $P_{-k} U = \tilde U_{-k}\, Q \Sigma Q^T$.

Neither the scale of $W_{-k}$ (its shrinkage) nor its rotation enters. $U_{-k}$ is used as
the SVD returns it, never as $W_{-k}$ divided by its singular values: a component that a
fit switched off has a singular value near zero, and that division would turn rounding
errors into a direction.

## Latent covariance and contrast prior

With the bases fixed, $B$ and $s^2$ maximise the likelihood of the chosen images, each
measured along the aligned basis of the span that did not see it:

$$
(\hat B, \hat s^2) = \arg\max_{B, s^2} \sum_k \sum_{i \in \text{half-set } k}
\log p(y_i \mid \tilde U_{-k}, B, s^2).
$$

This is a small problem, solved by EM (`_fit_latent_covariance`). With whitened
operators $A_i = C_i P_i/\sigma$, the per-image statistics (`_latent_statistics`) are

$$
H_i = (A_i \bar U)^T (A_i \bar U),\quad g_i = (A_i \bar U)^T y_i,\quad
h_i = (A_i \bar U)^T A_i\mu,
$$

with $\bar U = \tilde U_{-k}$ for an image of half-set $k$,

and for $c_i = 1$ an EM step is

$$
\Sigma_i = (B^{-1} + H_i)^{-1},\quad m_i = \Sigma_i (g_i - h_i),\quad
B \leftarrow \frac1n \sum_i \big(\Sigma_i + m_i m_i^T\big).
$$

With a contrast model the moments are those of the contrast-marginalised posterior
(`contrast_posterior.solve_latent_posterior`, in the coordinates $z = L z'$,
$B = L L^T$), and the same step updates $s^2 \leftarrow \frac1n\sum_i E[(c_i - 1)^2 \mid y_i]$.

EM on $B$ converges slowly when single images say little about their latent. The EM map
is accelerated by squared extrapolation (SQUAREM, Varadhan and Roland 2008): two EM
steps define an extrapolated $B$, which is kept only if it is a valid covariance whose
likelihood is not below that of the first of the two steps. The likelihood never
decreases and the fixed points are those of EM. The steps run in double precision: in
single precision their changes stall near the stopping threshold of $10^{-6}$.

The fit stops when one EM step changes $B$ (relative Frobenius norm) and $\log\tau$ by less
than $10^{-6}$, or after 5,000 EM steps per stage (`max_iters`). The limit matters for one
kind of data: a component that the images do not support has maximum-likelihood variance
zero, and EM approaches a zero variance with steps that fall like one over their number,
which the extrapolation shortens by a constant factor only. On 100,000 single-particle
images without a mask at noise 10 the two stages took 1,800 and 1,400 steps. A stage that
reaches the limit is reported (a warning, `converged=False` in `LatentCovarianceFit` and in
the cross-fit summary); what is left to move then is the variance of the weakest components,
which is over-stated. With the earlier limit of 1,000 steps that fit stopped with the four
largest eigenvalues within 0.5% of their values at the tolerance, the next five 5 to 18%
above them, and posterior coordinates that differed by 0.2% in all.

The tolerance is on the step, not on the distance to the maximum, and for a component
without support the two differ: continued to 13,000 steps per stage (tolerance $10^{-9}$,
not reached), the same fit lowered the variances of components 7 to 9 by a further factor
of 4 to 5, still falling, for a gain of 6 in log-likelihood, while components 1 to 3 moved
by 0.2% or less, component 4 by 1.5% and components 5 and 6 by 15%. The reported variance of a component that the images do
not support is therefore an upper bound that depends on where the EM stopped; its
posterior coordinates are shrunk to nearly zero either way (posterior-mean variance under
0.4% of the prior variance for those three components). An extrapolation in the logarithm
of $B$, where every component's relative change counts equally, was tried and did not
help: one step length for all components amplifies the rounding noise of the converged
ones, and its trials are rejected.

The loadings become $W = (U R)\,\mathrm{diag}(\sqrt{\hat s})$ with
$\hat B = R\,\mathrm{diag}(\hat s)\,R^T$; an image of half-set $k$ is scored with
$P_{-k} W = (P_{-k} U R)\,\mathrm{diag}(\sqrt{\hat s})$.

$\hat B$ is the variance of images along directions fitted without them, and it is stored
as the variance along $U$: coordinate $j$ of $\tilde U_{-k}$ stands for coordinate $j$ of
$U$, to within their principal angle. Fitting $B$ with the projection $P_{-k} U$ instead,
under the model $y_i = c_i A_i(\mu + P_{-k} U z_i)$, is not equivalent. Take one component
that $W_{-k}$ reproduces with cosine $\gamma$, so $P_{-k} U_j = \gamma\, \tilde U_{-k,j}$:
the images show variance $v$ along $\tilde U_{-k,j}$, the model predicts
$\gamma^2 B_{jj}$ there, and the fit returns $B_{jj} = v/\gamma^2$: all the signal along the
half-set fit's own direction is put on $z_j$. In a one-component picture where $U_j$ and
$\tilde U_{-k,j}$ have cosines $a$ and $a'$ with the true direction of variance $s$, and
$\gamma \approx a a'$, the variance along $U_j$ is $a^2 s$. The fit with the projection returns
$s/a^2$, too large by $1/a^4$; the fit with the aligned basis returns $a'^2 s$, too small by
$a'^2/a^2$ ($a' \le a$: $W_{-k}$ is fitted on half as many images). Measured on six real
sets (EMPIAR-10076 with and without a mask, 10180, 10028, 10073, 10345; ten components, two
folds), the eigenvalues fitted with the projection were up to 2.6 times those fitted with
the aligned basis, on the components with the lowest cosines. On images that no fit saw,
whitened, with their Fourier pixels split at random into two sets, the stored model
predicted each set from the embedding of the other less well with the projection's
eigenvalues on all six sets (gain in held-out log-likelihood at Nyquist, for example 11.2
against 12.8 on 10180 and 4.42 against 4.47 on 10028).

By default every image contributes to this fit. `--ppca-crossfit-covariance-images N`
restricts it to $N$ images drawn at random, half from each half-set
(`_select_ppca_crossfit_images`); $B$ has $q(q+1)/2$ parameters, so a few thousand
images already determine it.

## Noise scale of the latent statistic

The model says that an image is $c\,A(\mu + \bar U z)$ plus noise of unit variance (after
whitening). An image enters the latent model only through its projection on the span of
$A\mu$ and $A\bar U$, the statistic and its Gram matrix

$$
s_i = \begin{pmatrix} (A_i\mu)^T y_i \\ g_i \end{pmatrix},\qquad
\Gamma_i = \begin{pmatrix} |A_i\mu|^2 & h_i^T \\ h_i & H_i \end{pmatrix},\qquad
s_i \mid c, z \sim N\big(\Gamma_i\theta,\ \Gamma_i\big),\quad \theta = (c,\ c z)
$$

(without a contrast, $s_i = g_i - h_i$ and $\Gamma_i = H_i$). Whatever the $q$ components
leave out is also projected on that span: heterogeneity outside the components, and the
interpolation error of the projections. It adds to the variance of $s_i$, and a fit of $B$
alone attributes it to the latent variables: $\hat B$ comes out too large and the
posteriors are regularised too little. Measured with the true coordinates $a_i$ on
synthetic data, $(g_i - h_i - H_i a_i)^T H_i^{-1} (g_i - h_i - H_i a_i)/q$ averages 1.4 to
1.5 where ten components hold three quarters of the variance and 2.2 to 8.5 where they
hold a third, in place of 1.

`learn_noise_scale` (`--ppca-crossfit-noise-scale`) gives the statistic the noise
$\tau\,\Gamma_i$ with one scalar $\tau$ for the dataset, estimated with $B$ and $s^2$ by
maximum likelihood of the statistics:

$$
(\hat\tau, \hat B, \hat s^2) = \arg\max \sum_i \log \int N\big(s_i;\ \Gamma_i\theta,\ \tau\Gamma_i\big)\,
p(z \mid B)\,p(c \mid s^2)\,dz\,dc .
$$

$N(s;\Gamma\theta,\tau\Gamma) \propto \tau^{-d/2}\exp\!\big(-\tfrac{1}{2\tau}s^T\Gamma^{-1}s\big)
\exp\!\big(\tfrac1\tau(s^T\theta - \tfrac12\theta^T\Gamma\theta)\big)$ with $d = q + 1$ ($q$ without a
contrast): for a fixed $\tau$ this is the likelihood above with every statistic divided
by $\tau$ and the image norm $|y_i|^2$ replaced by that of its projection,
$s_i^T\Gamma_i^{-1}s_i$, so the same EM fits $(B, s^2)$. $\tau$ has an EM step of its own:
given $\theta$ the statistic is Gaussian with covariance $\tau\Gamma_i$, so the expected
complete-data log-likelihood depends on $\tau$ through
$-\tfrac{nd}{2}\log\tau - \tfrac{1}{2\tau}\sum_i R_i$ and

$$
\tau \leftarrow \max\Big(1,\ \frac{1}{nd}\sum_i R_i\Big), \qquad
R_i = E\big[(s_i - \Gamma_i\theta)^T\Gamma_i^{-1}(s_i - \Gamma_i\theta)\,\big|\,s_i\big]
= s_i^T\Gamma_i^{-1}s_i - 2\big(t_i E[c] + g_i^T E[cz]\big) + \nu_i E[c^2] + 2h_i^T E[c^2 z]
+ \mathrm{tr}\big(H_i E[c^2 z z^T]\big),
$$

with the posterior moments of the E-step ($R_i = (g_i-h_i)^T H_i^{-1}(g_i-h_i) - 2(g_i-h_i)^T E[z] +
\mathrm{tr}(H_i E[zz^T])$ without a contrast). That function of $\tau$ has one maximum, so
the step constrained to $\tau \ge 1$ clips. $(B, s^2, \tau)$ are updated together and the
map of $(B, \log\tau)$ is accelerated by squared extrapolation (`_fit_latent_covariance`).
The fit without a scale is run first: if the step of $\tau$ at its fixed point stays at 1,
that fit is the constrained maximum and is returned unchanged, so the result is exactly the
fit without a scale when the likelihood asks for no more; otherwise the EM continues from it
with $\tau$ free. (Until December 2026 $\tau$ was found by a bounded one-dimensional search
with a full fit of $B$ per value: the same likelihood at four or more times the EM steps
(1048 against 259 on simulated statistics, 2,600 to 3,700 on 100,000 images with 30
components), and $\log\tau$ resolved to 0.05 only.) The likelihood of the whole image is not used for $\tau$: it
would measure the noise level over all pixels, almost all of which are outside the span
and unaffected. The posteriors are then computed with the noise variance of every image
multiplied by $\hat\tau$ (`_latent_posteriors`), which is the posterior of $(c, z)$ under
that model, and $\hat\tau$ is returned in `posterior_info["crossfit"]["noise_scale"]`.

One scalar is the simplest such model: the variance added by what the components leave
out is not exactly proportional to $\Gamma_i$. Measured against the true coordinates on a
synthetic set of 100 states, the error of the maximum-likelihood coordinates is 7 to 13
times the noise variance in every component where the likelihood gives $\hat\tau = 9.6$, and
5 to 6 times after removing the mean error of each state: about a third of the excess is
a displacement of the state, the same for all its images. The posterior mean is
compared with the true coordinate, for which all of it is error, and $\hat\tau$ is used
there. The likelihood term returned for density estimators (`latent_precision_noreg`)
keeps the precision of the image noise alone, $c^2 H$: a deconvolution with the noise
multiplied by $\hat\tau$ treats the displacement of a state as noise and gave a worse
density on that set (error 0.48 against 0.25; 0.23 at the best scale, near 2).

$\tau$ is constrained to $\tau \ge 1$: it is variance added to the image noise by what the
components leave out, and an error of the noise estimate is not its business. The
constraint matters with a contrast prior. $B$ and $\tau$ are separated only by the
variation of $\Gamma_i$ between images ($\Gamma_i B \Gamma_i + \tau\Gamma_i$), and a contrast
variance multiplies the signal part alone, so a large $s^2$ imitates coordinates with heavier
tails than a Gaussian and leaves too much variance explained in the mean direction, which a
small $\tau$ then takes back. On the same 100-state set fitted with a contrast prior (true
contrast constant, true $\tau$ 2.2 from the true coordinates) the unconstrained maximum was
$\hat s = 0.43$, $\hat\tau = 0.69$, and the embedding was worse than without a scale (0.487
against 0.521). With a contrast prior the estimate is low in general (1.09 where the truth
is 1.49 on the antibody set), so the scale then corrects less than it should.

Not available with a profiled contrast, which has no marginal likelihood.

## Posteriors and embedding

The returned posteriors of every image are an E-step under $(\hat B, \hat s^2)$ with the
loadings of the other half-set (`_latent_posteriors`). The pipeline uses them as the
embedding. For density estimators that deconvolve the per-image noise, the same pass
returns the likelihood of the latent on its own: at the posterior-mean contrast $c$,
$p(y \mid z, c)$ is Gaussian in $z$ with precision $c^2 H$ and mean
$(c^2 H)^{-1}(c\,g - c^2 h)$. These fill `latent_coords_noreg` and
`latent_precision_noreg`.

The posterior is that of the coordinates $z$ along $U$: prior $N(0, \hat B)$, and the image
compared with $P_{-k} U z$, the stored components restricted to what $W_{-k}$ can represent
(with the noise scale $\hat\tau$ and the contrast prior fitted with $\hat B$). In the latent coordinates of the
returned loadings, $w$ with $U z = W w$, this is an E-step with the loadings $P_{-k} W$ and
the identity prior, so the returned posteriors are in the same coordinates as those of a
fit without cross-fitting and only the rotation to the stored basis follows (`EM`).

An earlier version computed the posterior of the coordinates $w$ along $\tilde U_{-k}$ under
$W_{-k}$'s own span and mapped it to the stored basis, $z = M_k w$ with
$M_k = U^T \tilde U_{-k}$. That is a different model: the volume of the image lies in the span
of $W_{-k}$, and its coordinate along a component that $W_{-k}$ misses is known to be close
to zero. Where $M_k$ is close to singular, the mapped covariance $M_k \mathrm{Cov}(w) M_k^T$
is too, and its inverse (the precision that `compute_state` and the density estimators read)
is very large along that direction. With the per-component prior of
`ppca_loading_uncertainty.md` the fit switches off the components that the data do not
support; on two synthetic sets at noise level 10 the map, built in coordinates divided by
the square roots of those near-zero eigenvalues, stored coordinates up to $10^4$ prior
standard deviations away and a precision of the first component $3\times 10^4$ times too
large, and the state maps lost most of their resolution (FSC area 0.85 to 0.31 and 0.74 to
0.11). On a real set (EMPIAR-10028) a half-set that reproduces two components with cosines
0.11 and 0.01 gave a map with condition number 125. The projection compares the image with
what $W_{-k}$ can represent and leaves the rest to the prior, so no map is inverted and the
posterior covariance is never singular.

When the spans agree ($M_k$ orthogonal) the two coincide. When they do not, and per-image
signal is low (the posterior close to the prior), both shrink a coordinate by its cosine.
They differ for a well-measured image along a component that $W_{-k}$ reproduces poorly: the
earlier map shrinks the coordinate by the cosine, the projection divides the measured
part by it. The first is right if $W_{-k}$'s span is the better estimate, the second if
$U$'s is; $U$ is fitted on twice as many images, and it is the basis that is stored.

## The mean a fold is compared with

The statistics of an image involve the mean through $h = (AU)^H A\mu$, $t = y^H A\mu$ and
$\nu = |A\mu|^2$ (`contrast_in_ppca_em.md`), and the contrast is read from $t$ and $\nu$: with
no components and a flat prior, $\hat c = t/\nu$. The mean of the fit, $\hat\mu$, is the
average of the two unregularized half-set reconstructions. It is the true mean plus the noise
of every image it was reconstructed from, $\hat\mu = \mu + \delta$. Write
$S = |A\mu|^2$ for the power of the true mean in an image (whitened, like everything here)
and $L = E|A\delta|^2$ for that of the noise of the mean. Then, for an image of contrast $c$,

$$E[\nu] = S + L,\qquad E[t] = c\,S + L .$$

The $L$ in $t$ is the image's own noise: it went into $\hat\mu$, so $y$ and $A\hat\mu$ share
it, and the expected product is the same $L$ (the leverage of the image in the
reconstruction). The least-squares contrast is therefore

$$\hat c \approx \frac{c\,S + L}{S + L} = 1 + \frac{S}{S + L}\,(c - 1),$$

compressed towards one by $S/(S+L)$. $L$ does not shrink with the noise of the image: it is
about the number of voxels of the reconstruction divided by the number of particles, and an
unregularized reconstruction has most of its voxels at resolutions where it holds only
noise. The same happens under the full model, since the components change $t$ and $\nu$ by
terms that do not involve $\delta$.

Two changes remove it, and the cross-fit makes both (`crossfit_means` of `EM`,
`_means_without_each_fold` in the pipeline):

1. The mean is the regularized reconstruction, the posterior mean of the density under the
   spectral prior of the mean estimation, $m = f\hat\mu$ with the Wiener filter
   $f = S_k/(S_k + L_k)$ per shell $k$. Then $E[\nu] = \sum_k f_k^2 (S_k + L_k) = \sum_k f_k S_k$
   and the part of $t$ that carries the contrast is $c \sum_k f_k S_k$: the slope is one.
   (Replacing a noisy regressor by its conditional expectation is the usual correction for
   errors in variables.)
2. It is reconstructed without the image's fold, so that the image's noise is not in it:
   the term $\sum_k f_k L_k$ in $t$, which would add a constant to every contrast, is gone.

For two folds these are the regularized reconstructions of the half-sets, which the mean
estimation already makes (`corrected0reg`, `corrected1reg`): fold $k$ is compared with the
one of the other half-set. With more folds the mean is reconstructed once per fold from the
other images, under the same prior (`get_regularized_mean_of_images`). Only the statistics
of the cross-fit change (latent covariance, contrast prior, posteriors). The fits of the
loadings keep $\hat\mu$: each image's residual $y - \hat c A\hat\mu$ is orthogonal to
$A\hat\mu$ whatever the accuracy of $\hat c$, so a compressed contrast does not put the mean
into the components, and a regularized mean would leave the part of the true mean that the
filter removes, $(1 - f)\mu$, in every residual.

Giving the E-steps of the fits the regularized mean of the other half-set as well (for $h$, $t$ and $\nu$, with the M-step
still subtracting the estimate from every image) was tried: no change with the contrast on
the mean only (embedding score 0.788 against 0.785 on tilt-series IgG at noise level 30,
0.633 against 0.634 on single-particle IgG at noise level 10), and a collapse with the
contrast on the whole particle (0.000 against 0.830 on the tilt-series set).

Measured on synthetic sets with a true contrast of standard deviation 0.3, least-squares
contrast $t/\nu$ without components against the simulated contrast (slope, intercept;
`report/et_contrast/contrast_raw_means_20031421.out` of the 2026-12 campaign):

| set (box 128) | mean of the fit | regularized, all images | regularized, own half-set | regularized, other half-set |
| --- | --- | --- | --- | --- |
| tilt series, IgG, noise 1 | 0.86, 0.15 | 1.00, 0.05 | 1.01, 0.08 | 1.00, 0.01 |
| tilt series, IgG, noise 10 | 0.41, 0.63 | 1.01, 0.17 | 1.03, 0.26 | 1.02, 0.01 |
| tilt series, IgG, noise 30 | 0.19, 0.86 | 1.03, 0.36 | 1.06, 0.59 | 1.04, 0.01 |
| tilt series, ribosome assembly, noise 10 | 0.26, 0.79 | 1.04, 0.34 | 1.05, 0.48 | 1.04, 0.00 |
| single particles, IgG, noise 1 | 0.94, 0.06 | 1.01, 0.04 | 1.01, 0.07 | 1.01, 0.00 |
| single particles, IgG, noise 10 | 0.62, 0.41 | 1.02, 0.16 | 1.02, 0.24 | 1.02, 0.00 |

The tilt-series sets have 3,000 particles of 21 tilt images, the single-particle sets
100,000 images; $L$ is about 170 per tilt-series particle and 5 per single-particle image.
The correlation with the simulated contrast rises with the regularized means (IgG tilt
series: 0.87 to 0.91 at noise 10, 0.62 to 0.80 at noise 30), because shells that hold only
noise no longer enter $t$.

## Multi-mask fits

Components belong to masks and cannot be rotated across masks. The projections and the
alignment of the bases are done mask group by mask group (a component is projected on the
span of its own group's components of $W_{-k}$), the EM update keeps $B$ block diagonal over the
groups (the constrained maximum-likelihood update), and each block is diagonalised on
its own (`_diagonalize_latent_covariance`).

## Tilt series

The EM fits the loadings with one latent per tilt image, while the pipeline embeds one
latent per particle. The model of a particle with tilt images $j$ is

$$y_j = c\, A_j(\mu + W z) + \varepsilon_j,\qquad z \sim N(0, I),\quad c \sim N(1, s^2),$$

one latent and one contrast shared by its tilt images. Given $(z, c)$ the tilt images are
independent, so the particle's likelihood is that of one image whose statistics
$H, g, h, t, \nu, |y|^2$ are the sums over its tilt images (`_latent_statistics`). Half-sets
hold whole particles, so $\hat B$ and $\hat s^2$ are the cross-fitted latent covariance and
contrast prior of the particles.

The posteriors are the same per-particle model: each particle of fold $k$ with the summed
statistics along $P_{-k} W$, the prior $(\hat B, \hat s^2)$ and the noise scale $\hat\tau$
(`_posteriors_from_statistics`, called from `EM`). The pipeline embeds tilt series with them
when the contrast is shared by the tilt images of a particle, its default
(`--shared_contrast_across_tilts`); with `--no-shared_contrast_across_tilts` (one contrast per
tilt image) it keeps its own per-particle embedding with the joint basis, which takes the
cross-fitted eigenvalues but keeps bias 3.

## More than two folds

With two folds each image is compared with loadings estimated from half of the images.
When a component is limited by the number of images rather than by overfit, the
half-data loadings miss part of it and the embedding loses accuracy; the cosines above
show it. `crossfit_folds = K > 2` (`--ppca-crossfit-folds K`) is the same construction
with $K$ folds: each half-set is split at random into $K$ parts, fold $f$ is part $f$ of
both half-sets (`_crossfit_folds`; a tilt-series particle stays in one fold), $W_{-f}$ is
fitted on the other $K - 1$ folds from the same start, and everything above holds with
"half-set $k$" replaced by "fold $f$". The loadings an image is scored with then use a
fraction $(K-1)/K$ of the images, and the difference between $W_{-f}$ and $W$ shrinks
like $1/\sqrt{K-1}$. The price is $K$ extra EM runs on $(K-1)/K$ of the images, against
two on half of them.

The spans of the $W_{-f}$ differ from that of $U$ and from each other; each image is
compared with the projection of $U$ on the span of its own fold's $W_{-f}$, as described
under "Posteriors and embedding" (`fold_of_image` gives the fold of each image).

## Limits

- With two folds (the default) each image is compared with loadings estimated from half
  of the images, which costs accuracy when the loadings are limited by the number of
  images rather than by overfit. More folds reduce this at the price of more EM runs.
- The fit takes about twice the time of the EM without cross-fitting with two folds, and
  about $K + 1$ times with $K > 2$.
- The noise update (`update_noise`) and the in-sample refinements (`refitb_every`,
  `projcov_every`) are refused together with cross-fitting.
- **Contrast against a component shaped like the mean.** In $y = c\,A(\mu + U z)$ a
  component whose projection resembles that of the mean changes the image almost as the
  contrast does, so the split of that variance between the contrast prior $s^2$ and the
  latent covariance $B$ is nearly flat in the likelihood, and nothing in the model keeps
  the components orthogonal to the mean (the covariance estimator removes the mean from
  its components). With a tight mask the fit gives part of the contrast to such a
  component. Measured on the statistics of one fit (IgG-1D, 100,000 images, noise 10,
  mask from the half-maps, simulated contrast of standard deviation 0.30): the fitted
  standard deviation is 0.237, the component whose projection has cosine 0.75 with that
  of the mean gets 2.2 times the variance it has when the true contrasts are given, and
  the posterior-mean contrasts are too narrow (slope of the truth on them 1.58). Fixing
  $s$ at 0.30 lowers the log-likelihood by 575, so this is the maximum of the model and
  not a failure of the optimiser. Their correlation with the truth (0.70) is the same
  with either split. Fitted standard deviations: 0.29 to 0.32 without a mask, 0.19 to
  0.28 with one.

  Two contributions were separated. A latent that is far from Gaussian lowers $s^2$,
  because with a Gaussian latent the contrast is also read from the tails of the
  coordinates of strong components: statistics simulated from the model with the same
  per-image geometry give 0.292 with a Gaussian latent and 0.277 with a uniform one. And
  the regularized mean a fold is compared with lacks something the components hold: the
  mean of the coordinate along that component is 0.58 of its standard deviation in both
  folds. A mean of the coordinates per fold, estimated with $B$, raises the
  log-likelihood by 1,860 and moves the fitted standard deviation to 0.243 only (slope
  1.47) after eight alternations of the fit of $B$ with the step of the means, which
  were still moving by 0.02 standard deviations per step. It is not part of the fit.
