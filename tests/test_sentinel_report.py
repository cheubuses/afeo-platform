import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

from eo.reporting.sentinel_report import (
    create_observation_chart,
    generate_report,
    raster_statistics,
)


def write_raster(path, data, nodata=-9999, transform=None):
    path.parent.mkdir(parents=True, exist_ok=True)

    if data.ndim == 2:
        data = data[np.newaxis, :, :]

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype=data.dtype,
        crs="EPSG:32636",
        transform=transform or from_origin(500000, 1000000, 10, 10),
        nodata=nodata,
    ) as dst:
        dst.write(data)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def create_request(tmp_path):
    request_dir = tmp_path / "request"
    request_dir.mkdir()

        # AOI covers the top-left 2 x 2 pixels of the synthetic raster.
    aoi_utm = {
        "type": "Polygon",
        "coordinates": [[
            [500000, 1000000],
            [500020, 1000000],
            [500020, 999980],
            [500000, 999980],
            [500000, 1000000],
        ]],
    }

    aoi = transform_geom(
        "EPSG:32636",
        "EPSG:4326",
        aoi_utm,
    )

    footprint = {
        "type": "Polygon",
        "coordinates": [[
            [35.99, 1.99],
            [36.11, 1.99],
            [36.11, 2.11],
            [35.99, 2.11],
            [35.99, 1.99],
        ]],
    }

    request = {
        "request_id": "test-request-001",
        "status": "completed",
        "start_date": "2026-02-01",
        "end_date": "2026-02-28",
        "products": {},
    }

    product_metadata = {
        "input": {
            "aoi_geometry_wgs84": aoi,
            "cloud_cover_threshold": 20,
        },
        "source": {
            "scenes": [
                {
                    "scene_id": "TEST_SCENE_001",
                    "platform": "Sentinel-2A",
                    "acquisition_datetime": "2026-02-04T08:09:00Z",
                    "cloud_cover_percent": 1.5,
                }
            ]
        },
        "spatial": {
            "raster_footprint_wgs84": footprint,
            "crs": "EPSG:32636",
            "width": 4,
            "height": 4,
        },
        "masking": {},
        "temporal_composite": {"method": "median"},
        "processing": {"tile_count": 1},
    }

    values = {
        "NDVI": np.array([
            [0.1, 0.2, 0.3, 0.4],
            [0.2, 0.3, 0.4, 0.5],
            [0.3, 0.4, 0.5, 0.6],
            [0.4, 0.5, 0.6, -9999],
        ], dtype="float32"),
        "NDWI": np.array([
            [-0.1, -0.2, -0.3, -0.4],
            [-0.2, -0.3, -0.4, -0.5],
            [-0.3, -0.4, -0.5, -0.6],
            [-0.4, -0.5, -0.6, -9999],
        ], dtype="float32"),
        "RGB": np.stack([
            np.full((4, 4), 0.15, dtype="float32"),
            np.full((4, 4), 0.12, dtype="float32"),
            np.full((4, 4), 0.09, dtype="float32"),
        ]),
    }

    for name, data in values.items():
        folder = request_dir / name
        folder.mkdir()

        raster_name = {
            "NDVI": "ndvi.tif",
            "NDWI": "ndwi.tif",
            "RGB": "rgb.tif",
        }[name]

        preview_name = {
            "NDVI": "ndvi_preview.png",
            "NDWI": "ndwi_preview.png",
            "RGB": "rgb_preview.png",
        }[name]

        raster_path = folder / raster_name
        metadata_path = folder / "metadata.json"
        preview_path = folder / preview_name

        write_raster(raster_path, data)

        # Small valid PNG preview.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(2, 2))
        ax.imshow(np.zeros((4, 4)))
        ax.axis("off")
        fig.savefig(preview_path)
        plt.close(fig)

        write_json(metadata_path, product_metadata)

        request["products"][name] = {
            "status": "completed",
            "product_path": str(raster_path.relative_to(request_dir)),
            "metadata_path": str(metadata_path.relative_to(request_dir)),
            "preview_path": str(preview_path.relative_to(request_dir)),
        }

    count_path = request_dir / "NDVI" / "valid_observation_count.tif"
    counts = np.array([
        [1, 2, 3, 1],
        [2, 2, 3, 1],
        [1, 2, 3, 2],
        [1, 2, 3, 0],
    ], dtype="uint8")
    write_raster(count_path, counts, nodata=0)

    request["products"]["NDVI"]["valid_count_path"] = str(
        count_path.relative_to(request_dir)
    )

    write_json(request_dir / "request_metadata.json", request)
    return request_dir


def test_raster_statistics_excludes_nodata(tmp_path):
    path = tmp_path / "test.tif"
    data = np.array([
        [1, 2],
        [3, -9999],
    ], dtype="float32")
    write_raster(path, data)

    stats = raster_statistics(path)[0]

    assert stats["valid_pixels"] == 3
    assert stats["minimum"] == 1
    assert stats["maximum"] == 3
    assert stats["mean"] == 2


def test_generate_report_creates_pdf_and_metadata(tmp_path):
    request_dir = create_request(tmp_path)

    pdf_path = generate_report(request_dir)

    metadata_path = request_dir / "report" / "report_metadata.json"
    metadata = json.loads(metadata_path.read_text())

    assert pdf_path.is_file()
    assert pdf_path.stat().st_size > 0
    assert metadata["status"] == "completed"
    assert metadata["products_included"] == ["NDVI", "NDWI", "RGB"]
    assert metadata["statistics"]["NDVI"][0]["valid_pixels"] == 4


def test_missing_request_metadata_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing request metadata"):
        generate_report(tmp_path)


def test_incomplete_request_is_rejected(tmp_path):
    request_dir = create_request(tmp_path)
    request_path = request_dir / "request_metadata.json"
    request = json.loads(request_path.read_text())
    request["status"] = "failed"
    write_json(request_path, request)

    with pytest.raises(ValueError, match="completed request"):
        generate_report(request_dir)


def test_generate_report_supports_ndvi_only(tmp_path):
    request_dir = create_request(tmp_path)
    request_path = request_dir / "request_metadata.json"

    request = json.loads(request_path.read_text())
    del request["products"]["NDWI"]
    del request["products"]["RGB"]
    write_json(request_path, request)

    pdf_path = generate_report(request_dir)

    metadata = json.loads(
        (request_dir / "report" / "report_metadata.json").read_text()
    )

    assert pdf_path.is_file()
    assert metadata["products_included"] == ["NDVI"]
    assert metadata["observation_count_product"] == "NDVI"


def test_missing_product_file_is_rejected(tmp_path):
    request_dir = create_request(tmp_path)
    raster = request_dir / "NDVI" / "ndvi.tif"
    raster.unlink()

    with pytest.raises(FileNotFoundError, match="Missing report input"):
        generate_report(request_dir)


def test_report_succeeds_without_observation_count_raster(tmp_path):
    request_dir = create_request(tmp_path)

    count_path = request_dir / "NDVI" / "valid_observation_count.tif"
    count_path.unlink()

    pdf_path = generate_report(request_dir)

    metadata = json.loads(
        (request_dir / "report" / "report_metadata.json").read_text()
    )

    assert pdf_path.is_file()
    assert metadata["observation_count_summary"] is None


def test_observation_count_distribution(tmp_path):
    product_path = tmp_path / "product.tif"
    count_path = tmp_path / "counts.tif"

    product = np.array([
        [1, 1],
        [1, -9999],
    ], dtype="float32")
    counts = np.array([
        [1, 2],
        [3, 1],
    ], dtype="uint8")

    write_raster(product_path, product)
    write_raster(count_path, counts, nodata=0)

    summary = create_observation_chart(
        count_path,
        product_path,
        tmp_path / "chart.png",
    )

    assert summary["product_valid_pixels"] == 3
    assert summary["distribution_pixels"] == {
        "1": 1,
        "2": 1,
        "3": 1,
    }
    assert summary["count_valid_outside_product"] == 1
