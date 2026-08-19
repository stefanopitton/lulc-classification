"""Configuration classes and functions for dataset and analysis validation."""

from dataclasses import dataclass
from math import log10

import numpy as np


@dataclass(frozen=True)
class AutocorrelationConfig:
    """Autocorrelation analysis configuration class."""

    seed: int
    n_bins: int
    n_pairs_per_lag: int
    n_permutations: int
    n_subsample_points: int
    min_lag_m: int
    max_lag_m: int

    def __post__init__(self) -> None:
        """Perform validation on the instance values."""
        if self.n_bins <= 1:
            raise ValueError(f"n_bins must be higher than one, obtained {self.n_bins}")

        if self.n_pairs_per_lag <= 0:
            raise ValueError(
                f"n_pairs_per_lag must be higher than zero, obtained {self.n_pairs_per_lag}"
            )

        if self.n_permutations <= 0:
            raise ValueError(
                f"n_permutations must be higher than zero, obtained {self.n_permutations}"
            )

        if self.n_subsample_points <= 0:
            raise ValueError(
                f"n_subsample_points must be higher than zero, obtained {self.n_subsample_points}"
            )

        if self.min_lag_m <= 0:
            raise ValueError(
                f"min_lag_m must be higher than zero, obtained {self.min_lag_m}"
            )

        if self.max_lag_m <= self.max_lag_m:
            raise ValueError(
                f"max_lag_m must be higher than min_lag_m: {self.max_lag_m} <= {self.min_lag_m}"
            )

    @property
    def lag_edges(self) -> np.ndarray:
        """Return logarithmically spaced points between `min_lag_m` and `max_lag_m`."""
        return np.logspace(
            log10(self.min_lag_m), log10(self.max_lag_m), self.n_bins + 1
        )

    @property
    def lag_centers(self) -> np.ndarray:
        """Return the `lag_edges` center as their geometric mean."""
        return np.sqrt(self.lag_edges[:-1] * self.lag_edges[1:])
