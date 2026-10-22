"""Classes and functions to compute and analyse spatial autocorrelation in the datasets.

We will use as a field a single band for the entire AOI. So, for every season, we can read a single
band obtaining a [5120, 5120] pixels raster of float32 data.

Notice that we will apply the stats to the rasters as is, without any normalization.

We could have nan in the raster where there were no cloud free points.

Every pair is defined by two pixels called, the anchor, and the partner:
    - anchor: (iy, ix)
    - partner: (iy + dy, ix + dx)

To create a pair, we randomly sample the anchor, a radius, and an angle, and then we pair the anchor
with the point indicated by the radius and angle.
"""

import itertools
from dataclasses import dataclass
from typing import Self

import numpy as np
from scipy.optimize import curve_fit


@dataclass(frozen=True, eq=False)
class PairStats:
    """Pairs statistics collects pair statistics for different lag bins.

    Remember we have a single realization of the random field, the AOI, so this will
    be used for a Monte Carlo estimation.

    Attributes
    ----------
    counts : number of pair in each bin.
    sq_diff_sum : squared sum difference.
    cov_sum : sum of the covariances.
    """

    counts: np.ndarray  # [n_bins] float64
    sq_diff_sum: np.ndarray  # [n_bins] float64
    cov_sum: np.ndarray  # [n_bins] float64

    def __post_init__(self):
        """Validate instance values after initialization."""
        if len(self.counts.shape) != 1:
            raise ValueError(
                f"expected the counts shape to be 1D, obtained {len(self.counts.shape)}"
            )

        if self.counts.shape != self.sq_diff_sum.shape:
            raise ValueError("expected sq_diff_sum to have same shape as counts")

        if self.counts.shape != self.cov_sum.shape:
            raise ValueError("expected cov_sum to haave same shape as counts")

    @property
    def n_bins(self) -> int:
        """Return the number of bins for the collected statistics."""
        return len(self.counts)

    def __add__(self, other: Self):
        """Summ the fields of the provided instance."""
        if self.n_bins != other.n_bins:
            raise ValueError(
                f"number of bins mismatch: expected {self.n_bins} but got {other.n_bins}"
            )
        return PairStats(
            counts=self.counts + other.counts,
            sq_diff_sum=self.sq_diff_sum + other.sq_diff_sum,
            cov_sum=self.cov_sum + other.cov_sum,
        )


@dataclass(frozen=True, eq=False)
class Curves:
    """Autocorrelation curves derived from `PairStats` instances."""

    lag_centers: np.ndarray
    counts: np.ndarray
    gamma: np.ndarray
    rho_variogram: np.ndarray
    rho_covariance: np.ndarray
    geary_c: np.ndarray


def first_moment(field: np.ndarray) -> float:
    """Compute the first moment of provided field."""
    mean = float(np.nanmean(field, dtype=np.float64))
    if not np.isfinite(mean):
        raise ValueError("obtained a non-finite mean")

    return mean


def second_moment(field: np.ndarray) -> float:
    """Compute the second moment of provided field."""
    variance = float(np.nanvar(field, dtype=np.float64))
    if not np.isfinite(variance):
        raise ValueError("obtained a non-finite variance")

    return variance


def field_moments(field: np.ndarray) -> tuple[float, float]:
    """Compute the first two moments of provided field."""
    return (first_moment(field), second_moment(field))


def spatial_lag_m(dy: np.ndarray, dx: np.ndarray, resolution_m: float) -> np.ndarray:
    """Compute the spatial lag in meters based on pixel positions.

    Parameters
    ----------
    dy : np.ndarray
        The position delta for two pixels along the vertical axes.
    dx : np.ndarray
        The position delta for two pixels along the horizontal axes.
    resolution_m : float
        The resolution in meters of each pixel.

    Returns
    -------
    np.ndarray
        The delta converted in meters computed as the hypotenuse created
        with dx and dy as the two minor sides.
    """
    return np.hypot(dy, dx) * resolution_m


def sample_spatial_lags(
    rng: np.random.Generator,
    n_pairs: int,
    lag_lo: float,
    lag_hi: float,
    resolution_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw pixels offsets which values is between the [lag_lo, lag_hi] boundaries.

    The function computes n_pairs of random distances, in terms of polar coordiantes,
    which pixel distance is distance is limited to be between the lag_lo and lag_hi.

    Parameters
    ----------
    rng : np.random.Generator
        A random number generator used to for reproducibility.
    n_pairs : int
        Number of distances to compute.
    lag_lo : float
        Minimum distance in meters between a pair.
    lag_hi : float
        Maximum distance in meters between a pair.
    resolution_m : float
        The normalization value to convert from spatial distances to array pixel ones.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The pixels distances along the vertical and horizontal directions.
    """
    # Compute random polar coordinates.
    theta = rng.uniform(0.0, 2.0 * np.pi, n_pairs)
    radius = rng.uniform(lag_lo, lag_hi, n_pairs)

    # Convert polar coordinates into pixel position deltas.
    dy = np.rint(radius * np.sin(theta) / resolution_m).astype(np.int64)
    dx = np.rint(radius * np.cos(theta) / resolution_m).astype(np.int64)

    # Remove deltas with zero distance. We should not have them unless the
    # lag_lo is zero but better safe than sorry.
    nonzero = (dy != 0) | (dx != 0)

    return dy[nonzero], dx[nonzero]


def accumulate_pairs(
    rng: np.random.Generator,
    field: np.ndarray,
    dy: np.ndarray,
    dx: np.ndarray,
    bin_index: np.ndarray,
    n_bins: int,
    mean: float,
) -> PairStats:
    """Compute the accumulated statistics for the provided pairs.

    Parameters
    ----------
    rng : np.random.Generator
        A random number generator used to for reproducibility.
    field : np.ndarray
        The random field (the raster of one spectral band)
    dy : np.ndarray
        The pixels distances between every two pairs along the vertical direction.
    dx : np.ndarray
        The pixels distances between every two pairs along the horizontal direction.
    bin_index : np.ndarray
        Tells in which lag bin the pair k belongs to.
    n_bins : int
        Total number of bins.
    mean : float
        The mean of the field. We provide it externally instead of computing it all the times.

    Returns
    -------
    PairStats
        The instance describing the generated pairs stats.
    """
    # Number of pixels along vertical and horizontal direction.
    height, width = field.shape

    # The number of pairs we wish to create.
    n = dy.size

    # Create random anchor points in the raster pixel space.
    iy = rng.integers(0, height, size=n)
    ix = rng.integers(0, width, size=n)

    # Compute the associatd pixel for each anchor based on the provided
    # pixel distances.
    jy = iy + dy
    jx = ix + dx

    # Filter pairs for which the tail pixel falls outside the random field domain.
    inside = (jy >= 0) & (jy < height) & (jx >= 0) & (jx < width)
    iy, ix, jy, jx = iy[inside], ix[inside], jy[inside], jx[inside]

    # Get the field realization for the anchor and tail points and exclude those pairs
    # in which one points is not associated with a finite value.
    zi = field[iy, ix].astype(np.float64)
    zj = field[jy, jx].astype(np.float64)
    finite = np.isfinite(zi) & np.isfinite(zj)
    zi, zj = zi[finite], zj[finite]

    # Clean from the bin index those that are invalid.
    bins = bin_index[inside][finite]

    # Compute the required stats.
    counts = np.bincount(bins, minlength=n_bins)
    sq_diff_sum = np.bincount(bins, weights=(zi - zj) ** 2, minlength=n_bins)
    cov_sum = np.bincount(bins, weights=(zi - mean) * (zj - mean), minlength=n_bins)

    return PairStats(counts.astype(np.int64), sq_diff_sum, cov_sum)


def pair_statistics(
    rng: np.random.Generator,
    field: np.ndarray,
    lag_edges: np.ndarray,
    n_pairs_per_lag: int,
    resolution_m: float,
    mean: float,
) -> PairStats:
    """Sample from the provided fields to create pair statistics.

    Parameters
    ----------
    rng : np.random.Generator
        A random number generator used to for reproducibility.
    field : np.ndarray
        The random field (the raster of one spectral band)
    lag_edges : np.ndarray
        The lag values defining the spatial lag bins.
    n_pairs_per_lag : int
        The number of pairs we wish to sample for each lag bin.
    resolution_m : float
        The resolution in meter for each pixel.
    mean : float
        The mean of the field. We provide it externally instead of computing it all the times.

    Returns
    -------
    PairStats
        The accumulated statistics for each lag from the sampled pairs.

    """
    # The bins are one less the edges.
    n_bins = len(lag_edges) - 1

    dys, dxs = [], []

    # Iterate over the bins defined by spatial lag edges.
    for lag_lo, lag_hi in itertools.pairwise(lag_edges):
        dy_bin, dx_bin = sample_spatial_lags(
            rng, n_pairs_per_lag, lag_lo, lag_hi, resolution_m
        )
        dys.append(dy_bin)
        dxs.append(dx_bin)

    dy = np.concatenate(dys)
    dx = np.concatenate(dxs)

    # Convert to the spatial space to associated each lag into a bin.
    # Bins are created with the lowerbound included and the upper bound excluded: [).
    lags = spatial_lag_m(dy, dx, resolution_m)
    bin_index = np.digitize(lags, lag_edges) - 1
    keep = (bin_index >= 0) & (bin_index < n_bins)

    return accumulate_pairs(
        rng, field, dy[keep], dx[keep], bin_index[keep], n_bins, mean
    )


def reduce_stats(stats: PairStats, variance: float, lag_centers: np.ndarray) -> Curves:
    """Reduce the stats to a single value for each spatial lag.

    Parameters
    ----------
    stats : PairStats
        The pair statistics for each pair in each lag.
    variance : float
        The variance of the field over the entire domain.
    lag_centers : np.ndarray
        The central point in each lag. We required this value since lag bins can be also not linear.

    Returns
    -------
    Curves
        The computed reduced stats for each lag bin.
    """
    if variance <= 0.0:
        raise ValueError(f"variance must be positive, obtained {variance}")

    if len(lag_centers) != stats.n_bins:
        raise ValueError(
            f"lag_centers has {len(lag_centers)} entries for {stats.n_bins} bins"
        )

    # Only bins with at least one pair are considered valid.
    valid = stats.counts > 0

    # The variogram.
    gamma = np.full(stats.n_bins, np.nan)
    gamma[valid] = stats.sq_diff_sum[valid] / (2.0 * stats.counts[valid])

    rho_covariance = np.full(stats.n_bins, np.nan)
    rho_covariance[valid] = stats.cov_sum[valid] / (stats.counts[valid] * variance)

    geary_c = gamma / variance
    rho_variogram = 1.0 - geary_c

    return Curves(
        lag_centers, stats.counts, gamma, rho_variogram, rho_covariance, geary_c
    )


def spherical_model(h, nugget, sill, range_m) -> np.ndarray:
    """Fit a variogram curve with a spherical model."""
    h_a = np.minimum(h / range_m, 1.0)

    return nugget + sill * (1.5 * h_a - 0.5 * (h_a**3))


def exponential_model(h, nugget, sill, phi) -> np.ndarray:
    """Fit a variogram curve with an exponential model."""
    return nugget + sill * (1 - np.exp(-h / phi))


VARIOGRAM_MODELS = {"spherical": spherical_model, "exponential": exponential_model}


@dataclass(frozen=True, eq=False)
class VariogramFit:
    """A curve fit for a variogram."""

    name: str
    nugget: float
    sill: float
    practical_range: float
    rss: float
    n_points: int


def fit_variogram(
    lags: np.ndarray, gamma: np.ndarray, counts: np.ndarray, name: str
) -> VariogramFit:
    """Fit a curve to the provided gamma to create the variogram."""
    if name not in VARIOGRAM_MODELS:
        raise ValueError(
            f"unknown variogram model {name}, expected one of {sorted(VARIOGRAM_MODELS)}"
        )

    model = VARIOGRAM_MODELS[name]

    valid = np.isfinite(gamma) & (counts > 0)
    if valid.sum() < 4:
        raise ValueError(f"need at least 4 populated bins, got {valid.sum()}")

    h, y, w = lags[valid], gamma[valid], counts[valid]

    # Starting guess.
    p0 = (0.0, float(y.max()), float(h.max()) / 3.0)

    popt, _ = curve_fit(
        model,
        h,
        y,
        p0=p0,
        # Bins holding more pairs are better measured and should pull harder.
        sigma=1.0 / np.sqrt(w),
        bounds=(0.0, np.inf),
        maxfev=10_000,
    )

    nugget, sill, scale = (float(v) for v in popt)

    # Compute the residual sum of squares.
    rss = float(np.sum((y - model(h, *popt)) ** 2))

    # For exponential 3 * phy is  the 95% of the lag.
    practical_range = scale if name == "spherical" else 3.0 * scale

    return VariogramFit(name, nugget, sill, practical_range, rss, int(valid.sum()))


def value_at_lag(lag_centers_m: np.ndarray, values: np.ndarray, lag_m: float) -> float:
    """Interpolate a reduced curve at an arbitrary lag.

    The lag bins are logarithmically spaced and are unlikely to land exactly on
    the inter-split gap. Interpolation is done in log-lag space to have a smoother curve..
    `log(h)`, not against `h`.

    Parameters
    ----------
    lag_centers : np.ndarray
        The lag centre of each bin, in metres.
    values : np.ndarray
        The curve to interpolate, one entry per bin. Empty bins hold NaN and are
        dropped before interpolating.
    lag_m : float
        The lag to evaluate at, in metres.

    Returns
    -------
    float
        The interpolated value.
    """
    valid = np.isfinite(values)
    if valid.sum() < 2:
        raise ValueError(f"need at least 2 populated bins, got {valid.sum()}")

    h, y = lag_centers_m[valid], values[valid]

    if lag_m < h[0] or lag_m > h[-1]:
        raise ValueError(
            f"lag {lag_m} lies outside the sampled range [{h[0]}, {h[-1]}]"
        )

    return float(np.interp(np.log(lag_m), np.log(h), y))
