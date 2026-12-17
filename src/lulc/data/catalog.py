"""Versionable catalogue of the Sentinel-2 scenes used by the pipeline.

The result of the STAC search is stored as stac-geoparquet, so that the scenes to
download are fixed by a file instead of by whatever the live catalogue returns at
the time of the run. The file is queried with DuckDB.
"""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pystac
import stac_geoparquet.arrow

# Columns added to the STAC properties of every item.
SEASON_COLUMN = "lulc:season"
# Position of the item in the search results, which the scene selection relies on.
RANK_COLUMN = "lulc:search_rank"


@dataclass(frozen=True)
class Scene:
    """A catalogued scene.

    Attributes
    ----------
    id : STAC item id.
    hrefs : map from the provider asset name to its location.
    """

    id: str
    hrefs: dict[str, str]


def write_scene_catalog(
    items_by_season: dict[str, list[pystac.Item]], path: Path
) -> None:
    """Write the STAC items of every season to a stac-geoparquet file.

    Parameters
    ----------
    items_by_season : dict[str, list[pystac.Item]]
        Search results of each season, in the order returned by the search.
    path : Path
        Destination file.

    Raises
    ------
    ValueError
        If there is no item to write.
    """
    records = []
    for season, items in items_by_season.items():
        for rank, item in enumerate(items):
            record = item.to_dict(transform_hrefs=False)
            record["properties"] = {
                **record["properties"],
                SEASON_COLUMN: season,
                RANK_COLUMN: rank,
            }
            records.append(record)

    if not records:
        raise ValueError("no items to write in the scene catalogue")

    path.parent.mkdir(parents=True, exist_ok=True)
    table = stac_geoparquet.arrow.parse_stac_items_to_arrow(records)
    stac_geoparquet.arrow.to_parquet(table, path)


def read_scenes(path: Path, season: str) -> list[Scene]:
    """Return the catalogued scenes of a season, in search order.

    Parameters
    ----------
    path : Path
        The stac-geoparquet catalogue.
    season : str
        Season identifier.

    Returns
    -------
    list[Scene]
        The scenes of the season, empty if there is none.
    """
    query = f"""
        SELECT id, assets
        FROM read_parquet($path)
        WHERE "{SEASON_COLUMN}" = $season
        ORDER BY "{RANK_COLUMN}"
    """
    with duckdb.connect() as connection:
        rows = connection.execute(
            query, {"path": str(path), "season": season}
        ).fetchall()

    # The asset struct is shared by all rows, so an item that misses an asset
    # has a null there.
    return [
        Scene(
            id=item_id,
            hrefs={name: asset["href"] for name, asset in assets.items() if asset},
        )
        for item_id, assets in rows
    ]
