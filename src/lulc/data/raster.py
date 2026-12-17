"""Collection of functions and classes to work with rasters."""

import contextlib
import logging
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from lulc.config import Config
from lulc.data.sentinel2 import rescale_reflectances
from lulc.preprocessing.indices import compute_indices
from lulc.preprocessing.masking import (
    create_scl_mask,
    get_masked_bands,
)

logger = logging.getLogger(__name__)


def mask_and_compute_indices(cfg: Config, data: np.ndarray) -> np.ndarray:
    """Create a raster with SCL mask applied and stacked spectral indices.

    The SCL channel is removed from the bands.

    Parameters
    ----------
    cfg : Config
        Configuration structure.
    data : np.ndarray
        Raw scene data of size [C, H, W], including the SCL channel.

    Returns
    -------
    np.ndarray
        An array containing the masked bands and indices with size
        [C_t, H, W] where C_t is C - 1 (SCL band) + C_i (number of indices).
    """
    mask = create_scl_mask(data, cfg.msi.scl_band_index, cfg.msi.scl_mask_classes)
    masked_bands = get_masked_bands(data, cfg.msi.scl_band_index, mask)

    rescaled_bands = rescale_reflectances(masked_bands)

    # NOTE: we know that SCL was at the end of the data so indices positions are still valid
    # but it should be improved.
    indices = compute_indices(cfg.indices, rescaled_bands)

    return np.concatenate([rescaled_bands, indices], axis=0)


class SeasonalStack:
    """Class manager for raster reads with many underlying raster sources.

    This class is used to read from multiple source patches of rasters associated with the same
    window. The class can be used to genreate an all seasons composite raaster out of single seasons.
    """

    def __init__(self, files: list[Path]) -> None:
        if not files:
            raise ValueError("no seasonal files provided")

        self._files = files
        self._exit_stack = contextlib.ExitStack()
        self._sources: list[rasterio.DatasetReader] = []

    def __enter__(self) -> SeasonalStack:
        """Openthe contextes associated with underlying sources."""
        self._sources = [
            self._exit_stack.enter_context(rasterio.open(f)) for f in self._files
        ]
        self._validate_alignment()
        return self

    def __exit__(self, *exec_info) -> None:
        """Close all the contextes associated with opened sources."""
        self._exit_stack.close()

    def _validate_alignment(self) -> None:
        reference = self._sources[0]

        for source in self._sources[1:]:
            if (source.width, source.height) != (reference.width, reference.height):
                raise ValueError(
                    f"seasonal scene ({source.name}) has shape "
                    f"({source.width}, {source.height}), expected "
                    f"({reference.width}, {reference.height})."
                )

            if source.crs != reference.crs:
                raise ValueError(
                    f"seasonal scene ({source.name}) has CRS {source.crs}, "
                    f"expected ({reference.crs})."
                )

            if not source.transform.almost_equals(reference.transform):
                raise ValueError(
                    f"seasonal scene ({source.name}) is not aligned with scene({reference.name})"
                )

    @property
    def width(self) -> int:
        """Return the underlying rasters width."""
        return self._sources[0].width

    @property
    def height(self) -> int:
        """Return the underlying rasters height."""
        return self._sources[0].height

    @property
    def shape(self) -> tuple[int, int]:
        """Return the underlying rasters shape."""
        return self._sources[0].shape

    @property
    def crs(self):
        """Return the CRS used."""
        return self._sources[0].crs

    @property
    def transform(self):
        """Return the transformation used."""
        return self._sources[0].transform

    @property
    def count(self):
        """Return the number of sources used."""
        return sum(source.count for source in self._sources)

    def block_window(self, band_index: int):
        """Return the block window used for the provided band index."""
        return self._sources[0].block_windows(band_index)

    def read(self, window: Window | None = None) -> np.ndarray:
        """Read a possibly patched window seasonal composite raster.

        Read from all the sources a possibly windowed patch, and return their
        combination as a stacked array.
        """
        return np.concatenate(
            [source.read(window=window) for source in self._sources], axis=0
        )
