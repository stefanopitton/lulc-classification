import numpy as np
import pytest

from lulc.validation.autocorrelation import (
    PairStats,
    accumulate_pairs,
    exponential_model,
    field_moments,
    fit_variogram,
    pair_statistics,
    reduce_stats,
    sample_spatial_lags,
    spatial_lag_m,
    spherical_model,
    value_at_lag,
)


def _pair_stats(**overrides) -> PairStats:
    kwargs = {
        "counts": np.array([2, 4, 0], dtype=np.int64),
        "sq_diff_sum": np.array([8.0, 16.0, 0.0]),
        "cov_sum": np.array([3.0, -2.0, 0.0]),
    }
    kwargs.update(overrides)

    return PairStats(**kwargs)


def _row_index_field(height: int = 7, width: int = 11) -> np.ndarray:
    """Field whose value equals its row index, so a vertical offset has a known effect."""
    return np.broadcast_to(
        np.arange(height, dtype=np.float64)[:, None], (height, width)
    ).copy()


def _gaussian_random_field(
    rng: np.random.Generator, height: int, width: int, sigma_px: float
) -> np.ndarray:
    """Gaussian random field built by circular Gaussian smoothing of white noise.

    Smoothing white noise with a Gaussian kernel of width `sigma_px` yields a field
    whose correlation function is the kernel autocorrelation, a Gaussian widened by
    sqrt(2):

        rho(h) = exp(-h**2 / (4 * sigma_px**2))

    The convolution is done in the Fourier domain, which makes it circular and so
    keeps the field stationary right up to the borders.
    """
    white = rng.standard_normal((height, width))

    ky = np.fft.fftfreq(height)[:, None]
    kx = np.fft.fftfreq(width)[None, :]
    transfer = np.exp(-2.0 * (np.pi**2) * (sigma_px**2) * (ky**2 + kx**2))

    return np.fft.ifft2(np.fft.fft2(white) * transfer).real


def _expected_rho(lags: np.ndarray, sigma_px: float) -> np.ndarray:
    return np.exp(-(lags**2) / (4.0 * sigma_px**2))


class TestPairStats:
    def test_exposes_the_number_of_bins(self):
        assert _pair_stats().n_bins == 3

    def test_raises_when_counts_is_not_one_dimensional(self):
        with pytest.raises(ValueError, match="1D"):
            _pair_stats(counts=np.zeros((2, 3), dtype=np.int64))

    def test_raises_when_sq_diff_sum_length_differs(self):
        with pytest.raises(ValueError, match="sq_diff_sum"):
            _pair_stats(sq_diff_sum=np.zeros(5))

    def test_raises_when_cov_sum_length_differs(self):
        with pytest.raises(ValueError, match="cov_sum"):
            _pair_stats(cov_sum=np.zeros(5))

    def test_add_sums_every_field_elementwise(self):
        # Deliberately distinct values per field: identical operands would hide a
        # copy-paste that adds the wrong attribute.
        left = PairStats(
            counts=np.array([1, 2], dtype=np.int64),
            sq_diff_sum=np.array([10.0, 20.0]),
            cov_sum=np.array([100.0, 200.0]),
        )
        right = PairStats(
            counts=np.array([3, 5], dtype=np.int64),
            sq_diff_sum=np.array([30.0, 70.0]),
            cov_sum=np.array([300.0, 700.0]),
        )

        merged = left + right

        np.testing.assert_array_equal(merged.counts, [4, 7])
        np.testing.assert_allclose(merged.sq_diff_sum, [40.0, 90.0])
        np.testing.assert_allclose(merged.cov_sum, [400.0, 900.0])

    def test_add_raises_on_mismatched_bins(self):
        with pytest.raises(ValueError, match="number of bins mismatch"):
            _ = _pair_stats() + _pair_stats(
                counts=np.zeros(2, dtype=np.int64),
                sq_diff_sum=np.zeros(2),
                cov_sum=np.zeros(2),
            )


class TestFieldMoments:
    def test_returns_mean_and_variance_ignoring_nan(self):
        # Finite values are 1..5: mean 3, population variance 2.
        field = np.array([[1.0, 2.0, np.nan], [3.0, 4.0, 5.0]])

        mean, variance = field_moments(field)

        assert mean == pytest.approx(3.0)
        assert variance == pytest.approx(2.0)

    def test_raises_on_an_all_nan_field(self):
        field = np.full((2, 3), np.nan)

        with pytest.raises(ValueError):
            field_moments(field)


class TestPhysicalLag:
    def test_converts_known_offsets_to_metres(self):
        dy = np.array([0, 1, 3])
        dx = np.array([1, 1, 4])

        np.testing.assert_allclose(
            spatial_lag_m(dy, dx, 10.0), [10.0, 14.142135, 50.0], rtol=1e-6
        )


class TestSampleOffset:
    def test_never_returns_a_zero_offset(self):
        rng = np.random.default_rng(0)

        dy, dx = sample_spatial_lags(rng, 5_000, 10.0, 40.0, 10.0)

        assert np.any((dy != 0) | (dx != 0))
        assert not np.any((dy == 0) & (dx == 0))

    def test_realised_lags_fall_inside_the_requested_bin(self):
        rng = np.random.default_rng(1)
        resolution_m = 10.0
        lag_lo, lag_hi = 100.0, 200.0

        dy, dx = sample_spatial_lags(rng, 5_000, lag_lo, lag_hi, resolution_m)
        lags = spatial_lag_m(dy, dx, resolution_m)

        # Rounding to whole pixels can move a lag by up to half a pixel diagonal.
        tolerance = resolution_m
        assert lags.min() >= lag_lo - tolerance
        assert lags.max() <= lag_hi + tolerance

    def test_is_reproducible_for_a_fixed_seed(self):
        first = sample_spatial_lags(np.random.default_rng(7), 100, 10.0, 40.0, 10.0)
        second = sample_spatial_lags(np.random.default_rng(7), 100, 10.0, 40.0, 10.0)

        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])


class TestAccumulatePairs:
    def test_constant_field_has_zero_squared_differences(self):
        rng = np.random.default_rng(0)
        field = np.full((7, 11), 4.0)
        n = 200
        dy = np.full(n, 1, dtype=np.int64)
        dx = np.zeros(n, dtype=np.int64)

        stats = accumulate_pairs(
            rng, field, dy, dx, np.zeros(n, dtype=np.int64), 1, 4.0
        )

        assert stats.counts[0] > 0
        np.testing.assert_allclose(stats.sq_diff_sum, [0.0])
        np.testing.assert_allclose(stats.cov_sum, [0.0])

    def test_never_wraps_around_the_raster_edges(self):
        # field[y, x] == y, so a vertical offset dy must produce (zj - zi) == dy
        # for every valid pair. A negative index wrapping to the far edge would
        # instead give dy + height, and show up as a larger squared difference.
        rng = np.random.default_rng(0)
        field = _row_index_field()
        n = 500
        offset = -3
        dy = np.full(n, offset, dtype=np.int64)
        dx = np.zeros(n, dtype=np.int64)

        stats = accumulate_pairs(
            rng, field, dy, dx, np.zeros(n, dtype=np.int64), 1, 0.0
        )

        assert 0 < stats.counts[0] < n  # some anchors were dropped as out of bounds
        np.testing.assert_allclose(stats.sq_diff_sum[0], stats.counts[0] * offset**2)

    def test_ignores_pairs_touching_a_nan(self):
        rng = np.random.default_rng(0)
        field = _row_index_field()
        field[4, :] = np.nan
        n = 400
        dy = np.zeros(n, dtype=np.int64)
        dx = np.full(n, 1, dtype=np.int64)

        stats = accumulate_pairs(
            rng, field, dy, dx, np.zeros(n, dtype=np.int64), 1, 0.0
        )

        # Row 4 is the only NaN row and a horizontal offset keeps pairs on one row,
        # so every surviving pair is finite and sits on a single row: zi == zj.
        np.testing.assert_allclose(stats.sq_diff_sum, [0.0])
        assert stats.counts[0] < n

    def test_returns_one_entry_per_bin_even_when_a_bin_is_empty(self):
        rng = np.random.default_rng(0)
        field = _row_index_field()
        n = 50
        dy = np.ones(n, dtype=np.int64)
        dx = np.zeros(n, dtype=np.int64)

        stats = accumulate_pairs(
            rng, field, dy, dx, np.zeros(n, dtype=np.int64), 4, 0.0
        )

        assert stats.n_bins == 4
        assert stats.counts[1:].sum() == 0


class TestReduceStats:
    def test_matches_hand_computed_values(self):
        stats = _pair_stats()
        lag_centers = np.array([1.0, 2.0, 3.0])

        curves = reduce_stats(stats, 2.0, lag_centers)

        # gamma = sq_diff_sum / (2 * counts) -> [8/4, 16/8, nan]
        np.testing.assert_allclose(curves.gamma, [2.0, 2.0, np.nan])
        # geary_c = gamma / variance
        np.testing.assert_allclose(curves.geary_c, [1.0, 1.0, np.nan])
        np.testing.assert_allclose(curves.rho_variogram, [0.0, 0.0, np.nan])
        # rho_covariance = cov_sum / (counts * variance)
        np.testing.assert_allclose(curves.rho_covariance, [0.75, -0.25, np.nan])
        np.testing.assert_array_equal(curves.lag_centers, lag_centers)

    def test_empty_bins_are_nan(self):
        curves = reduce_stats(_pair_stats(), 2.0, np.array([1.0, 2.0, 3.0]))

        assert np.isnan(curves.gamma[2])
        assert np.isnan(curves.rho_covariance[2])
        assert np.isnan(curves.rho_variogram[2])

    def test_geary_c_and_rho_variogram_are_complementary(self):
        curves = reduce_stats(_pair_stats(), 2.0, np.array([1.0, 2.0, 3.0]))
        finite = np.isfinite(curves.geary_c)

        np.testing.assert_allclose(
            curves.geary_c[finite] + curves.rho_variogram[finite], 1.0
        )

    def test_raises_on_non_positive_variance(self):
        with pytest.raises(ValueError, match="variance must be positive"):
            reduce_stats(_pair_stats(), 0.0, np.array([1.0, 2.0, 3.0]))

    def test_raises_when_lag_centers_length_differs(self):
        with pytest.raises(ValueError, match="lag_centers"):
            reduce_stats(_pair_stats(), 2.0, np.array([1.0, 2.0]))


class TestPairStatistics:
    def test_constant_field_has_zero_squared_differences_in_every_bin(self):
        rng = np.random.default_rng(0)
        field = np.full((64, 96), 3.0)
        lag_edges = np.array([1.0, 2.0, 4.0, 8.0, 16.0])

        stats = pair_statistics(rng, field, lag_edges, 500, 1.0, 3.0)

        assert stats.n_bins == 4
        assert stats.counts.sum() > 0
        np.testing.assert_allclose(stats.sq_diff_sum, np.zeros(4), atol=1e-12)

    def test_is_reproducible_for_a_fixed_seed(self):
        field = _row_index_field(64, 96)
        lag_edges = np.array([1.0, 2.0, 4.0, 8.0])

        first = pair_statistics(
            np.random.default_rng(3), field, lag_edges, 200, 1.0, 0.0
        )
        second = pair_statistics(
            np.random.default_rng(3), field, lag_edges, 200, 1.0, 0.0
        )

        np.testing.assert_array_equal(first.counts, second.counts)
        np.testing.assert_allclose(first.sq_diff_sum, second.sq_diff_sum)


class TestAgainstAGaussianRandomField:
    """End-to-end check against a field whose correlation function is known in closed form."""

    def test_recovers_the_constructed_correlation_function(self):
        rng = np.random.default_rng(42)
        sigma_px = 4.0
        field = _gaussian_random_field(rng, 256, 320, sigma_px)

        mean, variance = field_moments(field)
        lag_edges = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0, 15.0, 20.0])
        lag_centers = np.sqrt(lag_edges[:-1] * lag_edges[1:])

        stats = pair_statistics(rng, field, lag_edges, 40_000, 1.0, mean)
        curves = reduce_stats(stats, variance, lag_centers)

        expected = _expected_rho(curves.lag_centers, sigma_px)

        np.testing.assert_allclose(curves.rho_covariance, expected, atol=0.05)
        np.testing.assert_allclose(curves.rho_variogram, expected, atol=0.05)

    def test_white_noise_shows_no_correlation_at_any_lag(self):
        rng = np.random.default_rng(11)
        field = rng.standard_normal((256, 320))

        mean, variance = field_moments(field)
        lag_edges = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
        lag_centers = np.sqrt(lag_edges[:-1] * lag_edges[1:])

        stats = pair_statistics(rng, field, lag_edges, 40_000, 1.0, mean)
        curves = reduce_stats(stats, variance, lag_centers)

        np.testing.assert_allclose(curves.rho_covariance, np.zeros(4), atol=0.02)
        np.testing.assert_allclose(curves.rho_variogram, np.zeros(4), atol=0.02)


class TestFitVariogram:
    """Fits are checked against curves generated from the models themselves.

    No random field is involved: a Gaussian-covariance field fitted with a spherical
    model recovers neither its sigma nor anything else meaningful, so mixing the two
    concerns would make a failure unreadable.
    """

    LAGS = np.array([10.0, 50.0, 100.0, 200.0, 350.0, 500.0, 700.0, 1000.0])
    COUNTS = np.full(8, 1000, dtype=np.int64)

    def test_recovers_spherical_parameters(self):
        gamma = spherical_model(self.LAGS, 0.1, 1.0, 500.0)

        fit = fit_variogram(self.LAGS, gamma, self.COUNTS, "spherical")

        assert fit.name == "spherical"
        assert fit.nugget == pytest.approx(0.1, rel=1e-2)
        assert fit.sill == pytest.approx(1.0, rel=1e-2)
        assert fit.practical_range == pytest.approx(500.0, rel=1e-2)
        assert fit.rss == pytest.approx(0.0, abs=1e-8)
        assert fit.n_points == 8

    def test_recovers_exponential_parameters_as_three_phi(self):
        phi = 150.0
        gamma = exponential_model(self.LAGS, 0.2, 2.0, phi)

        fit = fit_variogram(self.LAGS, gamma, self.COUNTS, "exponential")

        assert fit.nugget == pytest.approx(0.2, rel=1e-2)
        assert fit.sill == pytest.approx(2.0, rel=1e-2)
        assert fit.practical_range == pytest.approx(3.0 * phi, rel=1e-2)

    def test_recovers_parameters_from_a_noisy_curve(self):
        rng = np.random.default_rng(0)
        gamma = spherical_model(self.LAGS, 0.1, 1.0, 500.0)
        noisy = gamma + rng.normal(0.0, 0.01, gamma.size)

        fit = fit_variogram(self.LAGS, noisy, self.COUNTS, "spherical")

        assert fit.practical_range == pytest.approx(500.0, rel=0.15)
        assert fit.sill == pytest.approx(1.0, rel=0.1)
        assert fit.rss > 0.0

    def test_the_wrong_model_fits_worse(self):
        gamma = spherical_model(self.LAGS, 0.1, 1.0, 500.0)

        right = fit_variogram(self.LAGS, gamma, self.COUNTS, "spherical")
        wrong = fit_variogram(self.LAGS, gamma, self.COUNTS, "exponential")

        assert wrong.rss > right.rss

    def test_rss_is_the_sum_of_squared_residuals(self):
        # Pins rss against an independent recomputation. Summing the residuals
        # before squaring lets them cancel, which leaves a plausible-looking
        # number that no ordering comparison between models would expose.
        rng = np.random.default_rng(1)
        gamma = spherical_model(self.LAGS, 0.1, 1.0, 500.0)
        noisy = gamma + rng.normal(0.0, 0.02, gamma.size)

        fit = fit_variogram(self.LAGS, noisy, self.COUNTS, "spherical")

        predicted = spherical_model(
            self.LAGS, fit.nugget, fit.sill, fit.practical_range
        )
        assert fit.rss == pytest.approx(float(np.sum((noisy - predicted) ** 2)))

    def test_ignores_empty_and_non_finite_bins(self):
        gamma = spherical_model(self.LAGS, 0.1, 1.0, 500.0)
        gamma[2] = np.nan
        counts = self.COUNTS.copy()
        counts[5] = 0

        fit = fit_variogram(self.LAGS, gamma, counts, "spherical")

        assert fit.n_points == 6
        assert fit.practical_range == pytest.approx(500.0, rel=1e-2)

    def test_raises_on_an_unknown_model(self):
        gamma = spherical_model(self.LAGS, 0.1, 1.0, 500.0)

        with pytest.raises(ValueError, match="unknown variogram model"):
            fit_variogram(self.LAGS, gamma, self.COUNTS, "gaussian")

    def test_raises_when_too_few_bins_are_populated(self):
        gamma = spherical_model(self.LAGS, 0.1, 1.0, 500.0)
        counts = self.COUNTS.copy()
        counts[3:] = 0

        with pytest.raises(ValueError, match="at least 4 populated bins"):
            fit_variogram(self.LAGS, gamma, counts, "spherical")


class TestValueAtLag:
    LAGS = np.geomspace(10.0, 10_000.0, 8)

    def test_returns_the_bin_value_on_a_lag_centre(self):
        values = np.linspace(1.0, 0.0, 8)

        assert value_at_lag(self.LAGS, values, self.LAGS[3]) == pytest.approx(values[3])

    def test_interpolates_linearly_in_log_lag(self):
        # A curve that is linear in log(h) must be recovered exactly anywhere.
        values = 2.0 * np.log(self.LAGS) + 1.0

        got = value_at_lag(self.LAGS, values, 2_560.0)

        assert got == pytest.approx(2.0 * np.log(2_560.0) + 1.0)

    def test_skips_empty_bins(self):
        values = 2.0 * np.log(self.LAGS) + 1.0
        values[4] = np.nan

        got = value_at_lag(self.LAGS, values, self.LAGS[4])

        assert got == pytest.approx(2.0 * np.log(self.LAGS[4]) + 1.0, rel=1e-2)

    def test_refuses_to_extrapolate(self):
        values = np.linspace(1.0, 0.0, 8)

        with pytest.raises(ValueError, match="outside the sampled range"):
            value_at_lag(self.LAGS, values, 20_000.0)

    def test_raises_when_too_few_bins_are_populated(self):
        values = np.full(8, np.nan)
        values[2] = 0.5

        with pytest.raises(ValueError, match="at least 2 populated bins"):
            value_at_lag(self.LAGS, values, self.LAGS[2])
