import numpy as np
import pytest
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window

from lulc.data.sentinel2 import ResamplingStrategy, get_scene


@pytest.mark.parametrize("factor", [1, 2])
def test_window_is_read_on_the_target_grid(tmp_path, factor):
    """A band coarser than the target must cover the same ground as the window."""
    data = np.arange(64, dtype=np.uint16).reshape(8, 8)
    path = tmp_path / "band.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        count=1,
        height=8,
        width=8,
        dtype="uint16",
        crs="EPSG:32630",
        transform=from_origin(500_000, 4_100_000, 10 * factor, 10 * factor),
    ) as dst:
        dst.write(data, 1)

    # Window of 4 rows and 6 columns, starting at row 4 and column 2.
    result = get_scene(
        str(path),
        Window(2, 4, 6, 4),  # pyright: ignore[reportCallIssue]
        ResamplingStrategy(factor, Resampling.nearest),
    )

    full = data.repeat(factor, axis=0).repeat(factor, axis=1)
    np.testing.assert_array_equal(result, full[4:8, 2:8])
