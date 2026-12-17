"""Lazy, Dask-backed construction of seasonal composites.

The scenes of a season are opened as a single [time, band, y, x] array whose
chunks follow the raster tiles. Nothing is read until the result is computed, and
Dask then processes the tiles in parallel.
"""

from pathlib import Path
from typing import cast

import dask.array as da
import numpy as np
import rioxarray
import xarray as xr

from lulc.config import Config
from lulc.data.raster import mask_and_compute_indices
from lulc.data.utils import compute_nan_pct
from lulc.preprocessing.composites import create_seasonal_composite


def open_scene_stack(files: list[Path], tiles_size: int) -> xr.DataArray:
    """Lazily open the scenes of a season as a single array.

    Parameters
    ----------
    files : list[Path]
        Scene rasters sharing the same grid.
    tiles_size : int
        Height and width of each chunk.

    Returns
    -------
    xr.DataArray
        Array of size [time, band, y, x].

    Raises
    ------
    ValueError
        If no file is provided, or the scenes are not on the same grid.
    """
    if not files:
        raise ValueError("no scene files provided")

    # A GeoTIFF is always opened as a DataArray, not as one of the other types
    # `open_rasterio` can return.
    scenes = [
        cast(
            "xr.DataArray",
            rioxarray.open_rasterio(
                f, chunks={"band": -1, "y": tiles_size, "x": tiles_size}, lock=False
            ),
        )
        for f in files
    ]

    reference = scenes[0]
    for file, scene in zip(files[1:], scenes[1:], strict=True):
        if scene.rio.crs != reference.rio.crs or not (
            scene.rio.transform().almost_equals(reference.rio.transform())
        ):
            raise ValueError(f"scene ({file}) is not aligned with ({files[0]})")

    # An exact join fails on mismatching coordinates instead of padding with NaN.
    return xr.concat(scenes, dim="time", join="exact")


def crop_to_full_tiles(stack: xr.DataArray, tiles_size: int) -> xr.DataArray:
    """Drop the trailing rows and columns that do not fill a whole tile.

    Only the right and bottom edges are removed, so the origin of the raster is
    unchanged.
    """
    height, width = stack.sizes["y"], stack.sizes["x"]
    return stack.isel(
        y=slice(0, height - height % tiles_size),
        x=slice(0, width - width % tiles_size),
    )


def derive_features(cfg: Config, stack: xr.DataArray) -> da.Array:
    """Mask every scene of the stack and append the spectral indices.

    Parameters
    ----------
    cfg : Config
        Configuration structure.
    stack : xr.DataArray
        Raw scenes of size [time, band, y, x], with a single chunk along `band`.

    Returns
    -------
    da.Array
        Lazy array of size [time, channel, y, x].
    """
    data = stack.data
    # SCL is consumed by the mask, the indices are appended.
    num_channels = stack.sizes["band"] - 1 + len(cfg.indices.bands_to_channels)

    return data.map_blocks(
        lambda block: np.stack([mask_and_compute_indices(cfg, s) for s in block]),
        chunks=(data.chunks[0], (num_channels,), *data.chunks[2:]),
        meta=np.empty((0, 0, 0, 0), dtype=np.float32),
    )


def median_composite(features: da.Array) -> da.Array:
    """Compute the NaN-aware median of the features over the time axis.

    Parameters
    ----------
    features : da.Array
        Array of size [time, channel, y, x].

    Returns
    -------
    da.Array
        Lazy array of size [channel, y, x].
    """
    # An exact median needs every scene of a tile in memory at once.
    single_time_chunk = features.rechunk({0: -1})  # pyright: ignore[reportArgumentType]
    return single_time_chunk.map_blocks(
        _median_by_channel,
        drop_axis=0,
        meta=np.empty((0, 0, 0), dtype=np.float32),
    )


def _median_by_channel(block: np.ndarray) -> np.ndarray:
    """Compute the median of a [time, channel, y, x] block one channel at a time.

    `np.nanmedian` allocates temporaries several times the size of its input, so
    handling all the channels at once would multiply the memory of every worker.
    """
    return np.stack(
        [create_seasonal_composite(list(block[:, i])) for i in range(block.shape[1])]
    )


def scene_nan_pct(features: da.Array) -> da.Array:
    """Compute the NaN percentage of every scene tile.

    Returns a lazy array of size [time, 1, tile_row, tile_col].
    """
    return features.map_blocks(
        lambda block: np.reshape([compute_nan_pct(s) for s in block], (-1, 1, 1, 1)),
        chunks=tuple(
            c if axis == 0 else (1,) * len(c) for axis, c in enumerate(features.chunks)
        ),
        meta=np.empty((0, 0, 0, 0), dtype=np.float64),
    )


def composite_nan_pct(composite: da.Array) -> da.Array:
    """Compute the NaN percentage of every composite tile.

    Returns a lazy array of size [1, tile_row, tile_col].
    """
    return composite.map_blocks(
        lambda block: np.reshape(compute_nan_pct(block), (1, 1, 1)),
        chunks=tuple((1,) * len(c) for c in composite.chunks),
        meta=np.empty((0, 0, 0), dtype=np.float64),
    )


def to_georeferenced(composite: da.Array, stack: xr.DataArray) -> xr.DataArray:
    """Wrap a [channel, y, x] composite with the georeferencing of its stack."""
    result = xr.DataArray(
        composite,
        dims=("band", "y", "x"),
        coords={
            "band": np.arange(1, composite.shape[0] + 1),
            "y": stack.y,
            "x": stack.x,
        },
    )
    result = result.rio.write_crs(stack.rio.crs)
    result = result.rio.write_transform(stack.rio.transform(recalc=True))
    return result.rio.write_nodata(np.nan)
