"""Create a seasonal composite rasters.

A seasonal composite raster is created for each season by combining each season
images into a median aggregate, and then by stacking together all the bands for
each seasons and spectral indexes into a single raster.
"""

# TODO: rescale properly reflectances

import logging
import threading
from pathlib import Path

import numpy as np
import rasterio
from dask.base import compute
from dask.config import set as set_dask_config
from dotenv import load_dotenv

from lulc.config import Config, load_config, load_reporter_config
from lulc.constants import seasonal_band_names
from lulc.data.cube import (
    composite_nan_pct,
    crop_to_full_tiles,
    derive_features,
    median_composite,
    open_scene_stack,
    scene_nan_pct,
    to_georeferenced,
)
from lulc.io import (
    GLOBAL_CONFIG,
    RAW_DATA_DIR,
    REPORTER_CONFIG,
    REPORTS_DIR,
    SEASONAL_SCENE_DIR,
    SEASONAL_SCENE_SUFFIX,
)
from lulc.logger import setup_logging
from lulc.provenance import stamp
from lulc.reporter.reporter import Reporter

logger = logging.getLogger(__name__ if __name__ != "__main__" else Path(__file__).stem)


def create_composite(
    cfg: Config, season: str, files: list[Path], out_file: Path, reporter: Reporter
) -> None:
    """Build the composite of a season and store it on disk."""
    tiles_size = cfg.composites.tiles_size

    stack = open_scene_stack(files, tiles_size)
    if cfg.composites.skip_partial_blocks:
        full_size = (stack.sizes["x"], stack.sizes["y"])
        stack = crop_to_full_tiles(stack, tiles_size)
        if (stack.sizes["x"], stack.sizes["y"]) != full_size:
            logger.warning(
                f"AOI extent is not a multiple of tiles_size ({tiles_size}), dropping "
                f"the trailing {full_size[0] - stack.sizes['x']}x"
                f"{full_size[1] - stack.sizes['y']} px (right/bottom edge)"
            )

    features = derive_features(cfg, stack)

    with set_dask_config(scheduler="threads", num_workers=cfg.composites.num_workers):
        # The raster is written to a temporary file so that an interrupted run does
        # not leave a partial composite behind, which the next run would skip.
        tmp_file = out_file.with_suffix(".tmp.tif")
        to_georeferenced(median_composite(features), stack).rio.to_raster(
            tmp_file,
            driver="GTiff",
            tiled=True,
            blockxsize=tiles_size,
            blockysize=tiles_size,
            compress="lzw",
            interleave="band",
            lock=threading.Lock(),
        )

        # The statistics are a second pass on purpose: computing them in the same
        # graph as the composite keeps the features of every tile in memory until the
        # end. The composite one is read back from the file that was just written.
        written = open_scene_stack([tmp_file], tiles_size).isel(time=0)
        scene_pct, composite_pct = compute(
            scene_nan_pct(features),
            composite_nan_pct(written.data),
        )

    # Add band names and provenance into the file.
    with rasterio.open(tmp_file, "r+") as dst:
        stamp(
            dst,
            cfg,
            seasonal_band_names(cfg.msi),
            stage="seasonal_composite",
            season=season,
            n_scenes=str(len(files)),
        )
    tmp_file.rename(out_file)

    for block_idx in np.ndindex(composite_pct.shape[1:]):
        row, col = block_idx
        reporter.add(
            "scene_block_nan_pct",
            [
                {"file": file.name, "nan_pct": float(scene_pct[i, 0, row, col])}
                for i, file in enumerate(files)
            ],
            season=season,
            block=block_idx,
        )

        nan_pct = float(composite_pct[0, row, col])
        logger.info(f"percentage of NaN in block {block_idx} is: {nan_pct:.2f}%")
        reporter.add(
            "seasonal_composite_block_nan_pct",
            {"nan_pct": nan_pct},
            season=season,
            block=block_idx,
        )


def main():  # noqa: D103
    # We access the Copernicus DB so we need the env variable for the S3-like access.
    load_dotenv()

    setup_logging()
    cfg = load_config(GLOBAL_CONFIG)

    reporter = Reporter(REPORTS_DIR, load_reporter_config(REPORTER_CONFIG))

    # Here we store all the composite scenes for each season.
    SEASONAL_SCENE_DIR.mkdir(parents=True, exist_ok=True)

    season_ids = cfg.composites.seasons.keys()

    # Iterate over each season folder to preprocess season's scenes.
    for season_dir in sorted(RAW_DATA_DIR.iterdir()):
        # Ensure we only process data inside the season dirs.
        if not season_dir.is_dir() or season_dir.name not in list(season_ids):
            continue

        out_file = SEASONAL_SCENE_DIR / f"{season_dir.name}{SEASONAL_SCENE_SUFFIX}"

        if out_file.exists():
            logger.info(f"skip: output file ({out_file}) already exists")
            continue

        logger.info(f"processing scenes for season ({season_dir.name})")
        create_composite(
            cfg,
            season_dir.name,
            sorted(season_dir.glob("*.tif")),
            out_file,
            reporter,
        )

    reporter.save("create_seasonal_composite.json")


if __name__ == "__main__":
    main()
