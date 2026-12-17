from datetime import UTC, datetime

import pystac
import pytest

from lulc.data.catalog import Scene, read_scenes, write_scene_catalog


def make_item(item_id: str, assets: list[str]) -> pystac.Item:
    item = pystac.Item(
        id=item_id,
        geometry={
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
        },
        bbox=[0, 0, 1, 1],
        datetime=datetime(2022, 1, 1, tzinfo=UTC),
        properties={},
    )
    for name in assets:
        item.add_asset(name, pystac.Asset(href=f"s3://bucket/{item_id}/{name}.jp2"))
    return item


def test_scenes_keep_the_search_order_of_their_season(tmp_path):
    path = tmp_path / "catalog" / "scenes.parquet"
    write_scene_catalog(
        {
            "DJF": [make_item("b", ["B02_10m"]), make_item("a", ["B02_10m"])],
            "MAM": [make_item("c", ["B02_10m"])],
        },
        path,
    )

    assert read_scenes(path, "DJF") == [
        Scene("b", {"B02_10m": "s3://bucket/b/B02_10m.jp2"}),
        Scene("a", {"B02_10m": "s3://bucket/a/B02_10m.jp2"}),
    ]
    assert [scene.id for scene in read_scenes(path, "MAM")] == ["c"]
    assert read_scenes(path, "JJA") == []


def test_missing_assets_are_left_out(tmp_path):
    path = tmp_path / "scenes.parquet"
    write_scene_catalog(
        {"DJF": [make_item("a", ["B02_10m", "SCL_20m"]), make_item("b", ["B02_10m"])]},
        path,
    )

    assert list(read_scenes(path, "DJF")[1].hrefs) == ["B02_10m"]


def test_writing_does_not_change_the_items(tmp_path):
    item = make_item("a", ["B02_10m"])

    write_scene_catalog({"DJF": [item]}, tmp_path / "scenes.parquet")

    assert "lulc:season" not in item.properties


def test_empty_catalogue_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no items"):
        write_scene_catalog({"DJF": []}, tmp_path / "scenes.parquet")
