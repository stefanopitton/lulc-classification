1. The variogram never reaches a sill. The empirical points keep climbing past
   10 km, while both models flatten at ~0.0036 by ~800 m. So a = 603 m / 812 m
   are artefacts of a bounded model being forced onto an unbounded curve — the
   fit converged, but the parameter it converged to isn't a range. Don't put
   those numbers in the docs/05 table; they'd read as "correlation dies at 600
   m", which the middle panel flatly contradicts.

1. ρ(2.56 km) ≈ 0.37. That's the actual answer to the question the doc poses,
   and it's not "effectively none". Worse, the decay is close to linear in log h
   — roughly −0.12 per e-fold from your two readable points (0.37 at 2.56 km,
   ~0.21 at 10 km). Extrapolating that to ρ ≈ 0.05 needs a gap on the order of
   30 km, which is larger than the AOI itself. You cannot buffer your way out of
   this in a 25.6 km box. That's the honest finding, and it's more interesting
   than a clean verdict would have been: it means the held-out score is the
   conservative end of the bracket Koldasbayeva describes, not a leak-free
   measurement, and rho_eff (integrated over the real separation distribution,
   mostly ≫ 2.56 km) becomes the number that matters rather than a footnote.

1. The two ρ estimates sit on top of each other, so the stationarity check does
   not fire — no evidence of a first-order trend across the AOI. Note the check
   is weakest exactly where you need it, at long lags where both curves are far
   from zero, so treat it as "no detected trend" rather than "stationary".

Two caveats before you write any verdict. This is raw NIR: part of that
long-range structure is illumination, atmosphere and terrain gradients baked
into the composite, not land cover. And leakage that matters is leakage of the
target — so the label agreement curve κ(h) may decorrelate far faster than
reflectance does, and that curve, not this one, decides whether the split is
sound.

Minor, on panel 3: the spike at ~20 m and dip at ~40 m are pixel-rounding —
np.rint quantises offsets below ~5 px, so realised lags get re-binned into
neighbours after digitize. Below ~50 m the bin populations are discretisation,
not signal. The tail droop past ~3 km is partners falling off the raster, which
is expected.

And also: https://claude.ai/share/01b7b9a4-5b01-4776-866f-ed7a5f1a9df8
