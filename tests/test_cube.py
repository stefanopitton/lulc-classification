from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from lulc.config import load_config
from lulc.data.cube import (
    composite_nan_pct,
    crop_to_full_tiles,
    derive_features,
    median_composite,
    open_scene_stack,
    scene_nan_pct,
    to_georeferenced,
)
from lulc.data.raster import mask_and_compute_indices
from lulc.data.utils import compute_nan_pct
from lulc.io import GLOBAL_CONFIG

TILES_SIZE = 16
HEIGHT, WIDTH = 40, 36


@pytest.fixture
def cfg():
    return load_config(GLOBAL_CONFIG)


def write_scene(path: Path, data: np.ndarray, west: float = 500_000) -> Path:
    count, height, width = data.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=count,
        height=height,
        width=width,
        dtype="uint16",
        crs="EPSG:32630",
        transform=from_origin(west, 4_100_000, 10, 10),
    ) as dst:
        dst.write(data)
    return path


@pytest.fixture
def scenes(tmp_path, cfg):
    rng = np.random.default_rng(0)
    arrays, files = [], []
    for i in range(3):
        data = rng.integers(0, 8000, (cfg.msi.num_bands, HEIGHT, WIDTH), np.uint16)
        data[cfg.msi.scl_band_index] = rng.integers(0, 12, (HEIGHT, WIDTH))
        arrays.append(data)
        files.append(write_scene(tmp_path / f"scene_{i}.tif", data))
    return arrays, files


def test_composite_matches_in_memory_median(cfg, scenes):
    arrays, files = scenes
    stack = open_scene_stack(files, TILES_SIZE)

    composite = median_composite(derive_features(cfg, stack)).compute()

    expected = np.nanmedian(
        np.stack([mask_and_compute_indices(cfg, a) for a in arrays]), axis=0
    )
    np.testing.assert_array_equal(composite, expected)


def test_nan_percentages_are_computed_per_tile(cfg, scenes):
    arrays, files = scenes
    stack = crop_to_full_tiles(open_scene_stack(files, TILES_SIZE), TILES_SIZE)
    features = derive_features(cfg, stack)

    per_scene = scene_nan_pct(features).compute()
    per_composite = composite_nan_pct(median_composite(features)).compute()

    assert per_scene.shape == (3, 1, 2, 2)
    assert per_composite.shape == (1, 2, 2)
    tile = mask_and_compute_indices(cfg, arrays[1][:, 16:32, 0:16])
    assert per_scene[1, 0, 1, 0] == compute_nan_pct(tile)


def test_crop_keeps_the_origin(scenes):
    _, files = scenes
    stack = open_scene_stack(files, TILES_SIZE)

    cropped = crop_to_full_tiles(stack, TILES_SIZE)

    assert (cropped.sizes["y"], cropped.sizes["x"]) == (32, 32)
    assert cropped.rio.transform(recalc=True) == stack.rio.transform()


def test_georeferencing_follows_the_stack(cfg, scenes):
    _, files = scenes
    stack = open_scene_stack(files, TILES_SIZE)

    result = to_georeferenced(median_composite(derive_features(cfg, stack)), stack)

    assert result.rio.crs == stack.rio.crs
    assert result.rio.transform() == stack.rio.transform()
    assert np.isnan(result.rio.nodata)


def test_misaligned_scenes_are_rejected(tmp_path, cfg):
    data = np.ones((cfg.msi.num_bands, 8, 8), np.uint16)
    files = [
        write_scene(tmp_path / "a.tif", data),
        write_scene(tmp_path / "b.tif", data, west=500_010),
    ]

    with pytest.raises(ValueError, match="not aligned"):
        open_scene_stack(files, TILES_SIZE)
