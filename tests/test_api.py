"""Tests for the EO processing API."""

import json
from pathlib import Path
from types import SimpleNamespace
from eo.registry import get_source_config
import pytest

import eo.api as api
from eo.api import run_processing


VALID_AOI = {
    "type": "Polygon",
    "coordinates": [[
        [36.0, 2.0],
        [36.1, 2.0],
        [36.1, 2.1],
        [36.0, 2.1],
        [36.0, 2.0],
    ]],
}


@pytest.fixture
def valid_request():
    """A valid request for API tests."""
    return {
        "aoi": VALID_AOI,
        "start_date": "2026-02-01",
        "end_date": "2026-02-28",
        "products": ["NDVI"],
    }


@pytest.fixture(autouse=True)
def mock_shared_stac_search(monkeypatch):
    """Prevent tests from accessing the real Sentinel-2 catalog."""

    fake_item = SimpleNamespace(
        id="fake-sentinel-scene",
        properties={"eo:cloud_cover": 5},
    )
    fake_items = [fake_item]

    monkeypatch.setattr(
        api,
        "configure_s3_access",
        lambda **kwargs: None,
    )
    monkeypatch.setattr(
        api,
        "connect_to_catalog",
        lambda: object(),
    )
    monkeypatch.setattr(
        api,
        "search_sentinel2",
        lambda *args, **kwargs: fake_items,
    )
    monkeypatch.setattr(
        api,
        "select_best_scene",
        lambda items: items[0],
    )



def fake_pipeline_result(kwargs):
    """Create predictable files and return a JSON-friendly pipeline result."""
    product = kwargs["process"]
    product_dir = Path(kwargs["output_dir"])
    product_dir.mkdir(parents=True, exist_ok=True)

    product_path = product_dir / f"{product.lower()}.tif"
    metadata_path = product_dir / "metadata.json"
    manifest_path = product_dir / "tile_manifest.json"

    for path in (product_path, metadata_path, manifest_path):
        path.write_text("test", encoding="utf-8")

    return {
        "status": "completed",
        "run_id": f"run-{product.lower()}",
        "process": product,
        "scene_count": 1,
        "product_path": str(product_path),
        "metadata_path": str(metadata_path),
        "manifest_path": str(manifest_path),
    }

def test_invalid_date_is_rejected(valid_request):
    """An invalid date should return a validation error."""
    request = {
        **valid_request,
        "start_date": "not-a-date",
    }

    result = run_processing(**request)

    assert result["status"] == "failed"
    assert result["errors"]
    assert result["errors"][0]["code"] == "INVALID_REQUEST"


def test_invalid_cloud_cover_is_rejected(valid_request):
    """Cloud cover must be within 0 to 100."""
    request = {
        **valid_request,
        "max_cloud_cover": 150,
    }

    result = run_processing(**request)

    assert result["status"] == "failed"
    assert result["errors"]
    assert result["errors"][0]["code"] == "INVALID_REQUEST"


def test_multiple_products_each_call_pipeline(
    valid_request, monkeypatch
):
    """Each requested product gets its own pipeline execution."""
    calls = []

    def fake_pipeline(**kwargs):
        calls.append(kwargs["process"])
        return fake_pipeline_result(kwargs)

    monkeypatch.setattr(api, "run_eo_pipeline", fake_pipeline)

    request = {
        **valid_request,
        "products": ["NDVI", "NDWI", "RGB"],
    }

    result = run_processing(**request)

    assert result["status"] == "completed"
    assert calls == ["NDVI", "NDWI", "RGB"]


def test_multiple_products_search_stac_once(
    valid_request, monkeypatch
):
    """Three products should share one Sentinel-2 search."""
    search_calls = []
    pipeline_calls = []

    fake_items = [object()]
    fake_reference_item = fake_items[0]

    def fake_search(*args, **kwargs):
        search_calls.append((args, kwargs))
        return fake_items

    def fake_select_best_scene(items):
        assert items is fake_items
        return fake_reference_item

    def fake_pipeline(**kwargs):
        pipeline_calls.append(kwargs)
        return fake_pipeline_result(kwargs)

    monkeypatch.setattr(api, "search_sentinel2", fake_search)
    monkeypatch.setattr(
        api, "select_best_scene", fake_select_best_scene
    )
    monkeypatch.setattr(api, "run_eo_pipeline", fake_pipeline)

    request = {
        **valid_request,
        "products": ["NDVI", "NDWI", "RGB"],
    }

    result = run_processing(**request)

    assert result["status"] == "completed"

    # One search supplies scenes for all three products.
    assert len(search_calls) == 1
    assert len(pipeline_calls) == 3

    for call in pipeline_calls:
        assert call["shared_items"] is fake_items
        assert call["shared_reference_item"] is fake_reference_item


def test_pipeline_failure_is_reported(valid_request, monkeypatch):
    """A product failure should be returned as an API error."""

    def failing_pipeline(**kwargs):
        raise RuntimeError("Test processing failure")

    monkeypatch.setattr(
        api, "run_eo_pipeline", failing_pipeline
    )

    result = run_processing(**valid_request)

    assert result["status"] == "failed"
    assert result["errors"]
    assert result["errors"][0]["code"] == "PROCESSING_FAILED"


def test_multiple_products_allow_partial_success(
    valid_request, monkeypatch
):
    """One failed product should not prevent another from completing."""

    def partly_failing_pipeline(**kwargs):
        if kwargs["process"] == "NDWI":
            raise RuntimeError("Test NDWI failure")
        return fake_pipeline_result(kwargs)

    monkeypatch.setattr(
        api, "run_eo_pipeline", partly_failing_pipeline
    )

    request = {
        **valid_request,
        "products": ["NDVI", "NDWI"],
    }

    result = run_processing(**request)

    assert result["status"] == "partial_success"
    assert result["errors"]


def test_result_is_json_serializable(valid_request, monkeypatch):
    """The API result must be suitable for a JSON response."""

    monkeypatch.setattr(
        api,
        "run_eo_pipeline",
        lambda **kwargs: fake_pipeline_result(kwargs),
    )

    result = run_processing(**valid_request)

    encoded = json.dumps(result)
    decoded = json.loads(encoded)

    assert decoded["status"] == "completed"


def test_sentinel_gcs_export_runs_when_bucket_is_configured(
    valid_request, monkeypatch, tmp_path
):
    """A configured bucket triggers automatic Sentinel GCS export."""
    monkeypatch.setenv("AFROSAT_GCS_BUCKET", "test-afrosat-bucket")
    monkeypatch.setenv("AFROSAT_GCS_PREFIX", "imagery/sentinel-test")

    monkeypatch.setattr(
        api,
        "run_eo_pipeline",
        lambda **kwargs: fake_pipeline_result(kwargs),
    )

    export_calls = []

    def fake_export(**kwargs):
        export_calls.append(kwargs)
        return {
            "status": "completed",
            "verified": True,
            "manifest_uri": "gs://test-afrosat-bucket/test/manifest.json",
        }

    monkeypatch.setattr(
        api, "export_sentinel_request_to_gcs", fake_export
    )

    result = run_processing(
        **valid_request,
        output_dir=tmp_path,
    )

    assert result["status"] == "completed"
    assert result["gcs_export"]["status"] == "completed"
    assert result["gcs_export"]["verified"] is True

    assert len(export_calls) == 1
    assert export_calls[0]["bucket_name"] == "test-afrosat-bucket"
    assert export_calls[0]["prefix"] == "imagery/sentinel-test"
    assert export_calls[0]["request_dir"].is_dir()


def test_sentinel_gcs_export_not_configured(
    valid_request, monkeypatch, tmp_path
):
    """Without a configured bucket, no GCS export is attempted."""
    monkeypatch.delenv("AFROSAT_GCS_BUCKET", raising=False)

    monkeypatch.setattr(
        api,
        "run_eo_pipeline",
        lambda **kwargs: fake_pipeline_result(kwargs),
    )

    def unexpected_export(**kwargs):
        raise AssertionError("GCS exporter must not be called")

    monkeypatch.setattr(
        api, "export_sentinel_request_to_gcs", unexpected_export
    )

    result = run_processing(
        **valid_request,
        output_dir=tmp_path,
    )

    assert result["status"] == "completed"
    assert result["gcs_export"]["status"] == "not_configured"


def test_sentinel_gcs_export_failure_preserves_local_success(
    valid_request, monkeypatch, tmp_path
):
    """A GCS failure must not turn successful local processing into failure."""
    monkeypatch.setenv("AFROSAT_GCS_BUCKET", "test-afrosat-bucket")

    monkeypatch.setattr(
        api,
        "run_eo_pipeline",
        lambda **kwargs: fake_pipeline_result(kwargs),
    )

    def failing_export(**kwargs):
        raise RuntimeError("Simulated GCS connection failure")

    monkeypatch.setattr(
        api, "export_sentinel_request_to_gcs", failing_export
    )

    result = run_processing(
        **valid_request,
        output_dir=tmp_path,
    )

    assert result["status"] == "completed"
    assert result["completed_products"] == 1
    assert result["gcs_export"]["status"] == "failed"
    assert result["gcs_export"]["verified"] is False
    assert "Simulated GCS connection failure" in (
        result["gcs_export"]["error"]
    )

@pytest.mark.parametrize(
    ("message", "expected_code"),
    [
        (
            "No Sentinel-2 scenes were found.",
            "NO_SCENES_FOUND",
        ),
        (
            "1 tile(s) failed. Completed tiles are kept in /tmp/test-run",
            "TILE_PROCESSING_FAILED",
        ),
        (
            "gdalbuildvrt and gdal_translate are required",
            "GDAL_TOOLS_MISSING",
        ),
        (
            "Unexpected test failure",
            "PROCESSING_FAILED",
        ),
    ],
)
def test_processing_errors_are_classified(
    valid_request, monkeypatch, message, expected_code, tmp_path
):
    """Known processing failures should receive the correct error code."""

    expected_run_dir = None
    expected_manifest = None

    if expected_code == "TILE_PROCESSING_FAILED":
        expected_run_dir = tmp_path / "test-run"
        expected_manifest = expected_run_dir / "tile_manifest.json"
        message = (
            "1 tile(s) failed. Completed tiles are kept in "
            f"{expected_run_dir}"
        )

    def failing_pipeline(**kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr(
        api, "run_eo_pipeline", failing_pipeline
    )

    result = run_processing(**valid_request)

    assert result["status"] == "failed"
    assert result["errors"]
    assert result["errors"][0]["code"] == expected_code

    if expected_code == "TILE_PROCESSING_FAILED":
        assert result["errors"][0]["resumable"] is True
        assert Path(result["errors"][0]["run_dir"]) == expected_run_dir
        assert (
            Path(result["errors"][0]["manifest_path"])
            == expected_manifest
        )


def test_multi_product_request_creates_labelled_folders_and_metadata(
    valid_request, monkeypatch, tmp_path
):
    """A request groups products under one dated request folder."""
    pipeline_calls = []


    def fake_pipeline(**kwargs):
        product_dir = kwargs["output_dir"]
        product_dir.mkdir(parents=True, exist_ok=True)
        pipeline_calls.append(kwargs)

        product = kwargs["process"].lower()
        product_path = product_dir / f"{product}.tif"
        metadata_path = product_dir / "metadata.json"
        manifest_path = product_dir / "tile_manifest.json"

        for path in (product_path, metadata_path, manifest_path):
            path.write_text("test", encoding="utf-8")

        return {
            "status": "completed",
            "run_id": f"run-{product}",
            "process": kwargs["process"],
            "scene_count": 1,
            "product_path": str(product_path),
            "metadata_path": str(metadata_path),
            "manifest_path": str(manifest_path),
        }

    monkeypatch.setattr(api, "run_eo_pipeline", fake_pipeline)

    request = {
        **valid_request,
        "products": ["NDVI", "RGB"],
        "output_dir": tmp_path,
    }

    result = run_processing(**request)

    assert result["status"] == "completed"

    request_dir = tmp_path / result["request_output_dir"].split("/")[-1]

    assert request_dir.is_dir()
    assert request_dir.name.startswith("20260201_20260228_request-")
    assert len(request_dir.name.rsplit("request-", 1)[1]) == 8

    # Both products use the same request folder, with their own subfolders.
    assert (request_dir / "NDVI").is_dir()
    assert (request_dir / "RGB").is_dir()
    assert len(pipeline_calls) == 2

    for call in pipeline_calls:
        assert call["create_run_directory"] is False
        assert call["output_dir"] == request_dir / call["process"]

    # Request metadata exists and records the product results.
    metadata_path = request_dir / "request_metadata.json"
    assert metadata_path.is_file()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["request_id"] == result["request_id"]
    assert metadata["requested_products"] == ["NDVI", "RGB"]
    assert metadata["status"] == "completed"
    assert set(metadata["products"]) == {"NDVI", "RGB"}

    # The API response exposes the request folder and metadata path.
    assert result["request_output_dir"] == str(request_dir)
    assert result["request_metadata_path"] == str(metadata_path)



def test_request_metadata_uses_relative_product_paths(
    valid_request, monkeypatch, tmp_path
):
    def fake_pipeline(**call_kwargs):
        product_dir = call_kwargs["output_dir"]
        product_dir.mkdir(parents=True, exist_ok=True)

        for filename in (
            "ndwi.tif",
            "metadata.json",
            "tile_manifest.json",
            "valid_observation_count.tif",
            "ndwi_preview.png",
        ):
            (product_dir / filename).write_text("test", encoding="utf-8")

        return {
            "status": "completed",
            "run_id": "run-ndwi",
            "process": "NDWI",
            "scene_count": 1,
            "product_path": str(product_dir / "ndwi.tif"),
            "metadata_path": str(product_dir / "metadata.json"),
            "manifest_path": str(product_dir / "tile_manifest.json"),
            "valid_count_path": str(product_dir / "valid_observation_count.tif"),
            "preview_path": str(product_dir / "ndwi_preview.png"),
        }

    monkeypatch.setattr(api, "run_eo_pipeline", fake_pipeline)
    result = run_processing(
        **{
            **valid_request,
            "products": ["NDWI"],
            "output_dir": tmp_path,
        }
    )

    request_dir = Path(result["request_output_dir"])
    saved = json.loads(
        (request_dir / "request_metadata.json").read_text(encoding="utf-8")
    )
    product = saved["products"]["NDWI"]
    assert product["product_path"] == "NDWI/ndwi.tif"
    assert product["metadata_path"] == "NDWI/metadata.json"
    assert product["manifest_path"] == "NDWI/tile_manifest.json"
    assert product["valid_count_path"] == "NDWI/valid_observation_count.tif"
    assert product["preview_path"] == "NDWI/ndwi_preview.png"
    assert str(request_dir) not in json.dumps(saved)
    

def test_dedicated_source_does_not_enter_generic_pipeline(
    valid_request, monkeypatch
):
    def fail_search(*args, **kwargs):
        raise AssertionError(
            "Sentinel-2 search must not run for a dedicated SAR source."
        )

    monkeypatch.setattr(api, "search_sentinel2", fail_search)

    request = {
        **valid_request,
        "source": "airsat",
    }

    result = run_processing(**request)

    assert result["status"] == "failed"
    assert (
        result["errors"][0]["code"]
        == "SOURCE_NOT_SUPPORTED_BY_GENERIC_PIPELINE"
    )