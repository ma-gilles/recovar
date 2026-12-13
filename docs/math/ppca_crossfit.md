# Cross-fitted latent model for PPCA

This note derives the option `crossfit_images` of `recovar.ppca.ppca.EM` (pipeline flags
`--ppca-crossfit` and `--ppca-crossfit-covariance-images N`). Implementing functions:
`EM` (`fit_datasets`), `_orthonormal_basis_aligned_with`,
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

## A common orthonormal basis

$W_{-k}$ is estimated from half of the images, so the prior shrinks it more than the
joint $W$ (bias 1 again); its span differs slightly, and an independent EM run ends in
its own rotation of the latent coordinates. The latent coordinates must mean the same
thing for both half-sets and for the stored basis. Each $W_{-k}$ is
therefore replaced by an orthonormal basis of its span,

$$
\tilde U_{-k} = \arg\min_{V^T V = I,\ \mathrm{span}(V) = \mathrm{span}(W_{-k})} \| V - U \|_F ,
$$

the orthogonal Procrustes solution: with $U_{-k}$ any orthonormal basis of that span
and $U_{-k}^T U = P \Sigma Q^T$, $\tilde U_{-k} = U_{-k} P Q^T$
(`_orthonormal_basis_aligned_with`). The singular values $\Sigma$ are the cosines of
the principal angles between the two spans and are reported in
`posterior_info["crossfit"]["subspace_cosines"]`.

## Latent covariance and contrast prior

With the bases fixed, $B$ and $s^2$ maximise the likelihood of the chosen images, each
under the basis that did not see it:

$$
(\hat B, \hat s^2) = \arg\max_{B, s^2} \sum_k \sum_{i \in \text{half-set } k}
\log p(y_i \mid \tilde U_{-k}, B, s^2).
$$

This is a small problem, solved by EM (`_fit_latent_covariance`). With whitened
operators $A_i = C_i P_i/\sigma$, the per-image statistics (`_latent_statistics`) are

$$
H_i = (A_i \tilde U)^T (A_i \tilde U),\quad g_i = (A_i \tilde U)^T y_i,\quad
h_i = (A_i \tilde U)^T A_i\mu,
$$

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

The loadings become $W = (U R)\,\mathrm{diag}(\sqrt{\hat s})$ with
$\hat B = R\,\mathrm{diag}(\hat s)\,R^T$, and the loadings of each half-set
$(\tilde U_{-k} R)\,\mathrm{diag}(\sqrt{\hat s})$.

By default every image contributes to this fit. `--ppca-crossfit-covariance-images N`
restricts it to $N$ images drawn at random, half from each half-set
(`_select_ppca_crossfit_images`); $B$ has $q(q+1)/2$ parameters, so a few thousand
images already determine it.

## Noise scale of the latent statistic

The model says that an image is $c\,A(\mu + \tilde U z)$ plus noise of unit variance (after
whitening). An image enters the latent model only through its projection on the span of
$A\mu$ and $A\tilde U$, the statistic and its Gram matrix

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
$s_i^T\Gamma_i^{-1}s_i$, so the same EM fits $(B, s^2)$. $\tau$ is found by a bounded
one-dimensional search over $\log\tau \ge 0$, each value with its own fit
(`_fit_latent_covariance`); $\tau = 1$ is evaluated itself, so the result is exactly the
fit without a scale when the likelihood asks for no more. The likelihood of the whole image is not used for $\tau$: it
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

Under the loadings of the other half-set the volume of an image is
$\mu + \tilde U_{-k} w$, a point of their span, and the posterior above is that of $w$.
The stored basis is $U$, so what is returned is the posterior of the coordinates of that
volume along $U$, $z = U^T \tilde U_{-k}\, w$: a linear map $M_k = U^T \tilde U_{-k}$ of a
Gaussian, with mean $M_k E[w]$ and covariance $M_k \,\mathrm{Cov}(w)\, M_k^T$ (`EM`,
`_map_posteriors`); the likelihood term has mean $M_k \hat w$ and precision
$M_k^{-T} (c^2 H) M_k^{-1}$. Without this map the coordinates of the two half-sets would
refer to two different bases, and their difference would be an error of the embedding:
on eight synthetic runs the map raised the embedding score by 0.005 to 0.04. Where
$W_{-k}$ reproduces a stored component with a small cosine, the map shrinks that
coordinate and its variance by the cosine: the model that did not see the image says
that its volume has little of that component. $M_k$ is returned in the coordinates of the
stored basis as `posterior_info["crossfit"]["fold_to_stored_coordinates"]`.

## Multi-mask fits

Components belong to masks and cannot be rotated across masks. The alignment of the
bases is done mask group by mask group, the EM update keeps $B$ block diagonal over the
groups (the constrained maximum-likelihood update), and each block is diagonalised on
its own (`_diagonalize_latent_covariance`).

## Tilt series

The EM fits the loadings with one latent per tilt image, while the pipeline embeds one
latent per particle. The statistics $H, g, h, t, \nu, |y|^2$ of a particle are the sums
over its tilt images (`_latent_statistics`), and half-sets hold whole particles, so
$\hat B$ is the cross-fitted covariance of the per-particle latent, with one contrast
per particle when a contrast model is on. The embedding of tilt series is still the
per-particle embedding of the pipeline with the joint basis: it takes the cross-fitted
eigenvalues but keeps bias 3.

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

The bases $\tilde U_{-f}$ differ from $U$ and from each other; the returned posteriors
are mapped to the stored basis fold by fold as described under "Posteriors and
embedding" (`fold_of_image` gives the fold of each image).

## Limits

- With two folds (the default) each image is compared with loadings estimated from half
  of the images, which costs accuracy when the loadings are limited by the number of
  images rather than by overfit. More folds reduce this at the price of more EM runs.
- The fit takes about twice the time of the EM without cross-fitting with two folds, and
  about $K + 1$ times with $K > 2$.
- The noise update (`update_noise`) and the in-sample refinements (`refitb_every`,
  `projcov_every`) are refused together with cross-fitting.
