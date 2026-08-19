import pytest

from lulc.config import AutocorrelationConfig


def _autocorrelation_config(**overrides) -> AutocorrelationConfig:
    kwargs = {
        "seed": 3,
        "n_bins": 5,
        "n_pairs_per_lag": 3,
        "n_permutations": 3,
        "n_subsample_points": 10,
        "min_lag_m": 10,
        "max_lag_m": 20,
    }
    kwargs.update(overrides)

    return AutocorrelationConfig(**kwargs)


class TestAutocorrelationConfig:
    def test_builds_valid_config(self):
        cfg = _autocorrelation_config()

        assert cfg.seed == 3
        assert cfg.n_bins == 5
        assert cfg.n_pairs_per_lag == 3
        assert cfg.n_permutations == 3
        assert cfg.n_subsample_points == 10
        assert cfg.min_lag_m == 10
        assert cfg.max_lag_m == 20

    def test_raises_when_n_bins_is_lower_than_min(self):
        with pytest.raises(ValueError, match="must be higher than one"):
            _autocorrelation_config(n_bins=0)

    def test_raises_when_n_pairs_per_lag_is_lower_than_min(self):
        with pytest.raises(ValueError, match="must be higher than zero"):
            _autocorrelation_config(n_pairs_per_lag=0)

    def test_raises_when_n_permutations_is_negative(self):
        with pytest.raises(ValueError, match="must be non negative"):
            _autocorrelation_config(n_permutations=-1)

    def test_raises_when_n_subsample_points_is_lower_than_min(self):
        with pytest.raises(ValueError, match="must be higher than zero"):
            _autocorrelation_config(n_subsample_points=0)

    def test_raises_when_max_lag_m_is_lower_than_min_lag_m(self):
        with pytest.raises(ValueError, match="must be higher than min_lag_m"):
            _autocorrelation_config(min_lag_m=10, max_lag_m=5)

    def test_raises_when_min_lag_m_is_lower_than_min(self):
        with pytest.raises(ValueError, match="must be higher than zero"):
            _autocorrelation_config(min_lag_m=0)
