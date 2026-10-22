# Data quality: spatial autocorrelation

This note measures what `docs/04-spatial-autocorrelation.md` asserts. That note
explains why a buffer between the train, validation and test blocks is
necessary, chooses a 1 km target, and implements it as a one-patch Chebyshev
exclusion that yields a real gap of 2560 m. It also admits, in writing:

> There is no a specific formula that tells you how much buffer you have to
> insert between each set.

That is true, and it is not a reason to stop. There is no closed form, but there
is a measurement. This note replaces the assertion with a number.

## The question

One question, phrased so that it has a numeric answer:

**How much spatial correlation survives at the 2.56 km gap between splits?**

If the answer is "effectively none", the held-out metrics from Phase 7 measure
generalisation across geography, which is the operational task. If the answer is
"a substantial amount", those metrics are inflated and the buffer needs to grow
— which means re-extracting patches, which is why this measurement is taken
before training rather than after.

Three reported quantities, in increasing order of how much they matter:

| Quantity         | Meaning                                                           | Decorrelated when |
| ---------------- | ----------------------------------------------------------------- | ----------------- |
| Fitted range `a` | Lag at which the variogram reaches its sill                       | `a << 2560 m`     |
| `rho(2560 m)`    | Residual correlation at the *minimum* gap                         | near 0            |
| `rho_eff`        | `rho(d)` integrated over the real train-test pixel-pair distances | near 0            |

The third is the one that belongs in the README. `rho(2560 m)` is the worst
case: it describes the closest pair of pixels that straddle a split boundary.
But most test pixels sit far further than the minimum from any train pixel, so
the expected leakage is lower than the worst case. Reporting only the worst case
would be pessimistic; reporting only the average would hide the tail. Report
both, and say which is which.

## The estimator

Every curve in this note comes from one pass of *pair sampling*, which is the
only approach that scales to the 26.2 million pixels of a 5120 x 5120 raster
without materialising anything quadratic.

For each lag bin `b` with bounds `[h_lo, h_hi)`:

```text
draw N anchor pixels uniformly at random over the valid domain
draw an angle    theta ~ U(0, 2*pi)
draw a radius    r     ~ U(h_lo, h_hi)
partner pixel    = anchor + (round(r*cos(theta)/res), round(r*sin(theta)/res))
discard the pair if the partner is out of bounds, or either endpoint is NaN
```

and accumulate, per bin, three running sums:

```text
count      n(b)     = number of surviving pairs
sq_diff    S2(b)    = sum over pairs of (z_i - z_j)^2
cov        Sxy(b)   = sum over pairs of (z_i - zbar)*(z_j - zbar)
```

Everything else is arithmetic on those three numbers.

### The three classical curves are one curve

```text
semivariogram    gamma(h) = S2(b) / (2*n(b))
correlogram      rho(h)   = 1 - gamma(h)/s^2
Geary's C        C(h)     = gamma(h)/s^2 = 1 - rho(h)
```

where `s^2` is the global variance of the field over the valid domain.

These are not three independent pieces of evidence. Under second-order
stationarity `E[(Z_i - Z_j)^2] = 2*s^2*(1 - rho)`, so the semivariogram, the
correlogram and Geary's C are algebraic rearrangements of each other. They are
all reported because all three are conventional in different literatures —
geostatistics reads variograms, ecology reads Moran's I, and the remote sensing
papers cite both — but presenting them as mutual confirmation would be padding.
They confirm nothing except the arithmetic.

### A stationarity check that costs one extra line

`rho` can be obtained two ways from the same accumulators:

```text
rho_variogram(h)  = 1 - gamma(h)/s^2          # assumes second-order stationarity
rho_covariance(h) = Sxy(b) / (n(b) * s^2)     # direct covariance estimate
```

They agree only if the field is second-order stationary. Where they diverge,
there is a **trend** across the AOI rather than pure autocorrelation, and this
matters for a reason that is easy to miss: a buffer does not fix a trend. If the
north of the AOI is systematically brighter than the south, then a north-heavy
training set and a south-heavy test set are biased with respect to each other no
matter how wide the gap between them. The two curves plotted together are the
detector for that failure mode; a single curve hides it.

### Categorical labels need different estimators

A variogram on class codes is meaningless — class 8 (Permanent water bodies) is
not "one more than" class 7 (Herbaceous wetland), and squaring their difference
computes nothing. The labels get two purpose-built estimators instead.

**Chance-corrected agreement.** Let `A(h)` be the probability that two pixels
separated by `h` carry the same label, and let `A_chance = sum_k p_k^2` be the
agreement expected if labels were independent, where `p_k` is the frequency of
class `k`:

```text
kappa(h) = (A(h) - A_chance) / (1 - A_chance)
```

`kappa(h) -> 0` is decorrelation. The chance correction is what makes this
readable: raw agreement in this AOI has a floor near 0.28 simply because
Cropland is 40 % of the training pixels, and an uncorrected curve flattening at
0.28 looks like residual correlation when it is only the base rate.

**Per-class indicator Moran's I.** For each class `k`, build the 0/1 indicator
field and run the continuous estimator on it. This matters more than the
aggregate curve, because the classes do not behave alike: Cropland is large
contiguous fields and will show a long range, while Built-up is fragmented and
will show a short one. Since Built-up is 6.1 % of train but 1.0 % of val, the
per-class range is what determines whether the rare-class metrics can be trusted
at all.

## Fitting a range

Two models are fitted to `gamma(h)`, and both are reported with their residual
sum of squares.

```text
spherical     gamma(h) = c0 + c1 * (1.5*(h/a) - 0.5*(h/a)^3)   for h <= a
                       = c0 + c1                                for h >  a

exponential   gamma(h) = c0 + c1 * (1 - exp(-h/phi))
              practical range = 3*phi   (the lag at which 95 % of the sill is reached)
```

Fitting both is not indecision, because the two support materially different
conclusions. The spherical model reaches its sill exactly at `a`: beyond that
distance, correlation is zero, full stop. The exponential model *never* reaches
its sill — it approaches asymptotically, so correlation is never exactly zero at
any finite distance. If the exponential fits better, the honest conclusion is
not "the buffer decorrelates the splits" but "the buffer reduces residual
correlation to `rho(2560 m) = X`, and X is small enough / not small enough to
ignore." Which model wins is therefore part of the result, not a modelling
detail to settle silently.

`c0` is the nugget: apparent variance at zero separation, arising from sensor
noise, sub-pixel heterogeneity and geolocation error. A large nugget relative to
`c1` means the field is noisy at short range, which is itself informative — it
caps how well any model can do.

## The number that actually answers the question

The variogram range characterises the *landscape*. It does not directly measure
*this dataset's* leakage, because it knows nothing about how the splits were
laid out. That takes a second pass, conditioned on split membership.

From `block_labels` and `keep_mask` in `data/patches/patches_metadata.json`,
reconstruct the geometry of every retained patch, then:

1. **Verify the gap.** Compute the minimum edge-to-edge distance between any
   train patch and any test patch. This must come out at exactly 2560 m. The
   Chebyshev buffer is *claimed* to guarantee it in `docs/04`; this asserts it
   against the persisted metadata. An off-by-one in the buffer radius would show
   up here and nowhere else.

1. **Build the real separation distribution.** Sample train-pixel / test-pixel
   pairs and histogram their separations. The minimum is 2560 m by construction,
   but the distribution has most of its mass far above that.

1. **Integrate.** `rho_eff = E[rho(d)]` over that distribution, using the
   measured `rho(d)` from the first pass. Likewise `kappa_eff` for the labels.

`rho_eff` is the expected residual correlation between a training pixel and a
test pixel drawn at random — that is, the actual leakage, as opposed to its
worst case. This is the figure for the README.

## Tooling, and why there are three implementations

| Layer                                | Tool                | Why this one                                                               |
| ------------------------------------ | ------------------- | -------------------------------------------------------------------------- |
| Full-raster curves, cross-split pass | pair sampling, ours | scales to 26.2 M pixels; conditions sampling on split membership           |
| Model fitting, variogram cross-check | `scikit-gstat`      | maintained spherical/exponential fitting; independent check on a subsample |
| Moran's I / Geary's C correlogram    | `esda` + `libpysal` | permutation inference — p-values, not just point estimates                 |

The division is deliberate and each layer earns its place.

The hand-written core is not avoidable. `libpysal` builds explicit spatial
weights matrices, which caps it at a few thousand points; neither it nor
`scikit-gstat` exposes any way to condition pair sampling on which split a pixel
belongs to, and that conditioning is the whole of the cross-split pass above.

What `esda` buys is worth stating precisely, because it is the difference
between a claim and a result: `esda.Moran(..., permutations=999)` returns a
pseudo p-value under the null of spatial randomness. That upgrades

> `rho(2560 m) = 0.04`

to

> `rho(2560 m) = 0.04`, not distinguishable from zero at `p = 0.31`

which is exactly the gap `docs/04` leaves open. A point estimate near zero and a
point estimate *indistinguishable* from zero are different findings, and only
the second one supports the conclusion this project wants to draw.

Both library paths run on a subsample and are reported next to the full-raster
curve. If the two diverge, the subsample is too small — a self-check that comes
free with running both.

`esda`, `libpysal` and `scikit-gstat` are declared in the **dev dependency
group**, not the runtime dependencies. Nothing in the training or inference path
imports them; they exist for this diagnostic and for its tests. This keeps
`numba` and `llvmlite` — pulled in by `esda` — out of the deployable surface.

## Validating the estimators

The estimators are validated against fields whose answer is known by
construction, per the repository's preference for known-answer tests over
snapshots:

- **Gaussian random field with a known correlation length**, generated by
  FFT-filtering white noise with a Gaussian kernel. The fitted range must
  recover the constructed length within tolerance. All three implementations —
  ours, `scikit-gstat`'s fit, and `esda`'s Moran's I — must agree on it. Three
  independent code paths agreeing on a field whose answer was chosen in advance
  is close to the strongest available evidence that the measurement is real.
- **White noise:** `rho(h)` near 0 at every lag, and `esda`'s permutation test
  fails to reject.
- **Constant field:** `gamma(h)` identically 0.
- **Linear ramp:** `rho_variogram` and `rho_covariance` must diverge. This
  asserts that the non-stationarity detector fires when it should.
- **Checkerboard labels:** the agreement curve oscillates with the known period.

## Configuration

Lag bins are **logarithmically spaced**. Spatial correlation decays fast, so
linear bins spend most of their resolution on the flat tail and almost none near
the origin where the structure is. `max_lag` is 12 800 m — half the AOI's 25.6
km half-width — beyond which the number of admissible pairs collapses and the
estimate becomes unstable.

See `[autocorrelation]` in `config/analysis.toml` for the live values.

## Results

<!-- TO FILL: populated by scripts/07_assess_data_quality.py -->

### Continuous channels

| Channel | Nugget `c0` | Sill `c1` | Spherical range | Exponential range | Better fit | `rho(2560 m)` |
| ------- | ----------- | --------- | --------------- | ----------------- | ---------- | ------------- |
| _TBD_   |             |           |                 |                   |            |               |

### Labels

| Class | Indicator range | `kappa(2560 m)` | Train pixel share |
| ----- | --------------- | --------------- | ----------------- |
| _TBD_ |                 |                 |                   |

### Cross-split leakage

| Quantity                     | Value |
| ---------------------------- | ----- |
| Minimum train-test gap       | _TBD_ |
| Median train-test separation | _TBD_ |
| `rho_eff`                    | _TBD_ |
| `kappa_eff`                  | _TBD_ |

### Verdict

<!-- TO FILL: is the 2.56 km buffer adequate? -->

## How to read these numbers

Two caveats belong next to any conclusion drawn here, and omitting them would
overstate what the measurement supports.

**Spatial CV and standard CV bracket the truth.** Koldasbayeva et al. (2024)
cite evidence that standard cross-validation *overestimates* accuracy on
clustered data while spatial cross-validation *underestimates* it. The spatially
buffered test score is therefore not "the correct number" with the naive score
being wrong — it is the conservative end of an interval. Claiming otherwise
would trade one overconfident number for a different overconfident number.

**The reference labels have their own error.** ESA WorldCover's reported
accuracy is roughly 75 %. Autocorrelation in the labels is partly
autocorrelation in *WorldCover's own errors*, which are not independent across
neighbouring pixels either. A label agreement curve therefore measures the joint
structure of the landscape and the label product, and cannot separate them.
Separating them needs an independent reference — the Tier 2 CORINE cross-check.

## References

- Kattenborn, T. et al. (2022). *Spatially autocorrelated training and
  validation samples inflate performance assessment of convolutional neural
  networks.* ISPRS Open Journal of Photogrammetry and Remote Sensing.
- Koldasbayeva, D. et al. (2024). *Challenges in data-driven geospatial modeling
  for environmental research and practice.* Nature Communications 15:10700.
  doi:10.1038/s41467-024-55240-8
- Ploton, P. et al. (2020). *Spatial validation reveals poor predictive
  performance of large-scale ecological mapping models.* Nature Communications
  11:4540.
