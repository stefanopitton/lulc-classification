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
