"""Tests for the dedicated AIRSAT processing API endpoint."""

from fastapi.testclient import TestClient

import api.app as app_module


client = TestClient(app_module.app)

BASE_REQUEST = {
    "input_file": "data/airsat05_sample.tiff",
    "metadata_file": "data/airsat05_sample.xml",
    "operation": "process",
}


def fake_processing_result():
    return {
        "status": "completed",
        "product_id": "AS05_006596",
        "acquisition_date": "2026-10-28",
        "output_directory": "/tmp/airsat-product",
        "assets": {"manifest": "/tmp/airsat-product/manifest.json"},
    }


def test_airsat_processing_defaults_to_local_only(monkeypatch):
    monkeypatch.setattr(
        app_module,
        "process_airsat05",
        lambda *args: fake_processing_result(),
    )

    def unexpected_export(*args, **kwargs):
        raise AssertionError("GCS export should be disabled by default")

    monkeypatch.setattr(app_module, "export_product_to_gcs", unexpected_export)

    response = client.post("/process/airsat", json=BASE_REQUEST)

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert "cloud_export" not in response.json()


def test_airsat_gcs_export_requires_bucket():
    response = client.post(
        "/process/airsat",
        json={**BASE_REQUEST, "export_to_gcs": True},
    )

    assert response.status_code == 422
    assert "gcs_bucket is required" in response.json()["detail"]


def test_airsat_gcs_export_is_returned_in_response(monkeypatch):
    monkeypatch.setattr(
        app_module,
        "process_airsat05",
        lambda *args: fake_processing_result(),
    )
    calls = []

    def fake_export(product_dir, bucket_name, prefix, *, project=None):
        calls.append((product_dir, bucket_name, prefix, project))
        return {
            "status": "completed",
            "provider": "gcs",
            "bucket": bucket_name,
            "manifest_uri": "gs://afrosat-dev/test/manifest.json",
            "manifest_verified": True,
            "assets_uploaded": 8,
        }

    monkeypatch.setattr(app_module, "export_product_to_gcs", fake_export)

    response = client.post(
        "/process/airsat",
        json={
            **BASE_REQUEST,
            "export_to_gcs": True,
            "gcs_bucket": "afrosat-dev",
            "gcs_prefix": "test/imagery/airsat",
            "gcs_project": "afrosat-dev-project",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["cloud_export"]["manifest_verified"] is True
    assert body["cloud_export"]["assets_uploaded"] == 8
    assert calls == [
        (
            "/tmp/airsat-product",
            "afrosat-dev",
            "test/imagery/airsat",
            "afrosat-dev-project",
        )
    ]


def test_airsat_gcs_failure_returns_structured_partial_success(
    monkeypatch,
):
    processed = []

    def fake_process(*args):
        processed.append(True)
        return fake_processing_result()

    def failed_export(*args, **kwargs):
        raise RuntimeError("simulated cloud permission failure")

    monkeypatch.setattr(app_module, "process_airsat05", fake_process)
    monkeypatch.setattr(app_module, "export_product_to_gcs", failed_export)

    response = client.post(
        "/process/airsat",
        json={
            **BASE_REQUEST,
            "export_to_gcs": True,
            "gcs_bucket": "afrosat-dev",
        },
    )

    assert processed == [True]
    assert response.status_code == 502

    detail = response.json()["detail"]

    assert detail["code"] == "GCS_EXPORT_FAILED"
    assert detail["status"] == "partial_success"
    assert detail["local_processing"] == {
        "status": "completed",
        "product_id": "AS05_006596",
        "acquisition_date": "2026-10-28",
        "output_directory": "/tmp/airsat-product",
        "manifest": "/tmp/airsat-product/manifest.json",
    }
    assert detail["cloud_export"]["status"] == "failed"
    assert (
        detail["cloud_export"]["error"]
        == "simulated cloud permission failure"
    )
