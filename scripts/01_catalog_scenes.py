"""Search the Sentinel-2 scenes of the AOI and store them in a catalogue.

The catalogue pins the input of the download step: it only changes when this
script runs again, which DVC does when the search parameters change.
"""

import logging
from pathlib import Path

from lulc.config import load_config
from lulc.data.catalog import write_scene_catalog
from lulc.data.sentinel2 import StacClient
from lulc.io import GLOBAL_CONFIG, SCENE_CATALOG
from lulc.logger import setup_logging

logger = logging.getLogger(__name__ if __name__ != "__main__" else Path(__file__).stem)


def main():  # noqa: D103
    setup_logging()
    cfg = load_config(GLOBAL_CONFIG)

    bbox = cfg.aoi.selected.bounding_box
    if bbox is None:
        raise ValueError("the bounding box for the AOI is not specified in the config")

    client = StacClient(cfg)

    items_by_season = {}
    for season, (start, end) in cfg.composites.seasons.items():
        items = client.search_items(bbox, f"{start}/{end}", cfg.aoi.selected.tile)
        logger.info(f"retrieved ({len(items)}) items for season ({season})")
        items_by_season[season] = items

    write_scene_catalog(items_by_season, SCENE_CATALOG)
    logger.info(f"scene catalogue saved to {SCENE_CATALOG}")


if __name__ == "__main__":
    main()
