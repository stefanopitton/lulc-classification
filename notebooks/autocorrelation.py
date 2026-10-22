# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.3
#   kernelspec:
#     display_name: lulc-classification
#     language: python
#     name: lulc-classification
# ---

# %% [markdown]
# # Autocorrelation

# %%
import time

import matplotlib
import numpy as np
import rasterio
from dotenv import load_dotenv

from lulc.config import load_config

# %%
from lulc.constants import SEASONS_ORDER, seasonal_band_names
from lulc.io import GLOBAL_CONFIG, SEASONAL_SCENES
from lulc.validation import autocorrelation
from lulc.viz.autocorrelation import plot_autocorrelation_summary

# %%
load_dotenv()
matplotlib.rc_file(matplotlib.matplotlib_fname())
cfg = load_config(GLOBAL_CONFIG)

# %%
RESOLUTION_M = cfg.msi.target_resolution
BAND_NAMES = seasonal_band_names(cfg.msi)
BAND_INDEX = BAND_NAMES.index("nir")
GAP_M = cfg.patches.size * RESOLUTION_M

autocorr = cfg.autocorrelation
LAG_EDGES = autocorr.lag_edges

rng = np.random.default_rng(seed=3)

# %%
print(f"Band names: {BAND_NAMES}")
print(f"Lag edges len {len(LAG_EDGES)} with values: {LAG_EDGES}")
print(f"Gap in meters: {GAP_M}m")

# %%
with rasterio.open(SEASONAL_SCENES[0], "r") as src:
    raster = src.read(BAND_INDEX + 1)  # rasterio counts from 1

# %%
mean, variance = autocorrelation.field_moments(raster)

# %%
print(f"Field mean: {mean}")
print(f"Field variance: {variance}")

# %%
t0 = time.time()
pairs = autocorrelation.pair_statistics(
    rng, raster, LAG_EDGES, autocorr.n_pairs_per_lag, RESOLUTION_M, mean
)
print(f"pair_statistics concluded in {time.time() - t0:.2f}s")

# %% [markdown]
# As expected, the number of counts is one less than the number of lag edges:

# %%
len(pairs.counts)

# %%
pairs.n_bins

# %%
t0 = time.time()
curves = autocorrelation.reduce_stats(pairs, variance, autocorr.lag_centers)
print(f"reduce_stats concluded in {time.time() - t0:.2f}s")

# %%
curves.lag_centers

# %% [markdown]
# Let's now fit the two models we have implemented for the variogram:

# %%
t0 = time.time()
variogram_spherical = autocorrelation.fit_variogram(
    curves.lag_centers, curves.gamma, curves.counts, "spherical"
)
print(f"fit_variogram with spherical model concluded in {time.time() - t0:.2f}s")

# %%
t0 = time.time()
variogram_exp = autocorrelation.fit_variogram(
    curves.lag_centers, curves.gamma, curves.counts, "exponential"
)
print(f"fit_variogram with exponential model concluded in {time.time() - t0:.2f}s")

# %%
print(f"Residual sum of sqaures for spherical fitting: {variogram_spherical.rss}")
print(f"Residual sum of sqaures for exponential fitting: {variogram_exp.rss}")

# %%
_ = plot_autocorrelation_summary(
    curves, [variogram_spherical, variogram_exp], GAP_M, "Autocorrelation"
)

# %%
autocorrelation.value_at_lag(curves.lag_centers, curves.rho_variogram, GAP_M)


# %% [markdown]
# We can now iterate and compute visualize the autocorrelation for all the other reflactances:

# %% [markdown]
# ## Season Reflectances Autocorrealtions


# %%
def plot_autocorrelations(
    rng, rasters, title, lag_edges, lag_centers, n_pairs_per_lag, resolution_m, gap_m
):
    mean, variance = autocorrelation.field_moments(raster)
    pairs = autocorrelation.pair_statistics(
        rng, raster, lag_edges, n_pairs_per_lag, resolution_m, mean
    )
    curves = autocorrelation.reduce_stats(pairs, variance, lag_centers)
    variograms = [
        autocorrelation.fit_variogram(
            curves.lag_centers, curves.gamma, curves.counts, "spherical"
        ),
        autocorrelation.fit_variogram(
            curves.lag_centers, curves.gamma, curves.counts, "exponential"
        ),
    ]
    _ = plot_autocorrelation_summary(curves, variograms, gap_m, title)


# %%
rng = np.random.default_rng(seed=3)

for idx in range(len(BAND_NAMES) - 3):  # we have 3 spectral indices
    band_name = BAND_NAMES[idx]
    with rasterio.open(SEASONAL_SCENES[0], "r") as src:
        raster = src.read(idx + 1)  # rasterio counts from 1
    plot_autocorrelations(
        rng,
        raster,
        f"Autocorrelation {band_name}",
        LAG_EDGES,
        autocorr.lag_centers,
        autocorr.n_pairs_per_lag,
        RESOLUTION_M,
        GAP_M,
    )

# %% [markdown]
# ## Autocorrelation seasonal NIR

# %%
nir_index = BAND_NAMES.index("nir")
rng = np.random.default_rng(seed=3)

for scene, season in zip(SEASONAL_SCENES, SEASONS_ORDER, strict=True):
    with rasterio.open(scene, "r") as src:
        raster = src.read(nir_index + 1)  # rasterio counts from 1
    plot_autocorrelations(
        rng,
        raster,
        f"Autocorrelation NIR {season}",
        LAG_EDGES,
        autocorr.lag_centers,
        autocorr.n_pairs_per_lag,
        RESOLUTION_M,
        GAP_M,
    )

# %%
