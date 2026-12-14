
import hashlib
import json
import base64
import google_crc32c
import pytest
from google.api_core.exceptions import PreconditionFailed

from eo.storage.sentinel_gcs import (
    SentinelGCSExportError,
    export_sentinel_request_to_gcs,
)


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket = bucket
        self.name = name
        self.metadata = {}
        self.data = None
        self.size = None


    def upload_from_filename(
        self, filename, if_generation_match=None, checksum=None
    ):
        if self.name in self.bucket.objects:
            raise PreconditionFailed("Object already exists")

        with open(filename, "rb") as file:
            self.data = file.read()

        self.bucket.objects[self.name] = self
        self.size = len(self.data)
        self._update_crc32c()

    def upload_from_string(
        self,
        data,
        content_type=None,
        if_generation_match=None,
        checksum=None,
    ):
        if self.name in self.bucket.objects:
            raise PreconditionFailed("Object already exists")

        self.data = data
        self.size = len(data)
        self._update_crc32c()
        self.bucket.objects[self.name] = self

    def reload(self):
        existing = self.bucket.objects.get(self.name)
        if existing is None:
            raise FileNotFoundError(self.name)

        self.data = existing.data
        self.size = existing.size
        self.crc32c = existing.crc32c
        self.metadata = existing.metadata

    def download_as_bytes(self):
        return self.data

    def _update_crc32c(self):
        checksum = google_crc32c.value(self.data)
        self.crc32c = base64.b64encode(
            checksum.to_bytes(4, "big")
        ).decode("ascii")


class FakeBucket:
    def __init__(self):
        self.objects = {}

    def blob(self, name):
        return FakeBlob(self, name)


class FakeClient:
    def __init__(self):
        self.fake_bucket = FakeBucket()

    def bucket(self, name):
        return self.fake_bucket


def create_request(tmp_path):
    request_dir = tmp_path / "20260201_20260228_request-test1234"
    product_dir = request_dir / "NDVI"
    tile_dir = product_dir / "tiles" / "ndvi_run123"

    tile_dir.mkdir(parents=True)

    files = {
        product_dir / "ndvi.tif": b"fake COG content",
        product_dir / "metadata.json": b'{"product": "NDVI"}',
        tile_dir / "tile_manifest.json": b'{"status": "completed"}',
        product_dir / "valid_observation_count.tif": b"fake count raster",
        product_dir / "ndvi_preview.png": b"fake preview",
    }

    for path, content in files.items():
        path.write_bytes(content)

    metadata = {
        "request_id": "test1234",
        "status": "completed",
        "requested_products": ["NDVI"],
        "products": {
            "NDVI": {
                "status": "completed",
                "product_path": "NDVI/ndvi.tif",
                "metadata_path": "NDVI/metadata.json",
                "manifest_path": (
                    "NDVI/tiles/ndvi_run123/tile_manifest.json"
                ),
                "valid_count_path": (
                    "NDVI/valid_observation_count.tif"
                ),
                "preview_path": "NDVI/ndvi_preview.png",
            }
        },
    }

    (request_dir / "request_metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    return request_dir


def test_successful_export_uploads_and_verifies_assets(tmp_path):
    request_dir = create_request(tmp_path)
    client = FakeClient()

    result = export_sentinel_request_to_gcs(
        request_dir=request_dir,
        bucket_name="test-bucket",
        client=client,
    )

    assert result["status"] == "completed"
    assert result["verified"] is True
    assert result["asset_count"] == 6
    assert result["completed_products"] == ["NDVI"]

    objects = client.fake_bucket.objects

    assert (
        "imagery/sentinel/"
        f"{request_dir.name}/manifest.json"
    ) in objects

    assert (
        "imagery/sentinel/"
        f"{request_dir.name}/NDVI/ndvi.tif"
    ) in objects

    manifest = json.loads(
        objects[
            "imagery/sentinel/"
            f"{request_dir.name}/manifest.json"
        ].data
    )

    assert manifest["request_id"] == "test1234"
    assert len(manifest["assets"]) == 6


def test_repeated_export_accepts_identical_objects(tmp_path):
    request_dir = create_request(tmp_path)
    client = FakeClient()

    first = export_sentinel_request_to_gcs(
        request_dir, "test-bucket", client=client
    )

    second = export_sentinel_request_to_gcs(
        request_dir, "test-bucket", client=client
    )

    assert first["verified"] is True
    assert second["verified"] is True
    assert first["asset_count"] == second["asset_count"]


def test_existing_object_with_different_content_is_rejected(tmp_path):
    request_dir = create_request(tmp_path)
    client = FakeClient()

    export_sentinel_request_to_gcs(
        request_dir, "test-bucket", client=client
    )

    product_object = next(
        name
        for name in client.fake_bucket.objects
        if name.endswith("/NDVI/ndvi.tif")
    )

    client.fake_bucket.objects[product_object].data = b"different content"
    client.fake_bucket.objects[product_object].size = len(
        b"different content"
    )

    with pytest.raises(SentinelGCSExportError):
        export_sentinel_request_to_gcs(
            request_dir, "test-bucket", client=client
        )


def test_missing_required_asset_is_rejected(tmp_path):
    request_dir = create_request(tmp_path)
    (request_dir / "NDVI/metadata.json").unlink()

    with pytest.raises(SentinelGCSExportError):
        export_sentinel_request_to_gcs(
            request_dir,
            "test-bucket",
            client=FakeClient(),
        )


def test_asset_outside_request_directory_is_rejected(tmp_path):
    request_dir = create_request(tmp_path)
    outside_file = tmp_path / "outside.tif"
    outside_file.write_bytes(b"outside")

    metadata_path = request_dir / "request_metadata.json"
    metadata = json.loads(metadata_path.read_text())

    metadata["products"]["NDVI"]["product_path"] = str(outside_file)

    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(SentinelGCSExportError):
        export_sentinel_request_to_gcs(
            request_dir,
            "test-bucket",
            client=FakeClient(),
        )
@pytest.mark.parametrize(
    "prefix",
    [
        "imagery/../other",
        "imagery//sentinel",
        "imagery/./sentinel",
        "imagery\\sentinel",
    ],
)
def test_unsafe_gcs_prefix_is_rejected(tmp_path, prefix):
    request_dir = create_request(tmp_path)

    with pytest.raises(SentinelGCSExportError):
        export_sentinel_request_to_gcs(
            request_dir,
            "test-bucket",
            prefix=prefix,
            client=FakeClient(),
        )
def test_failed_products_are_excluded_from_export(tmp_path):
    request_dir = create_request(tmp_path)
    client = FakeClient()

    metadata_path = request_dir / "request_metadata.json"
    metadata = json.loads(metadata_path.read_text())

    metadata["products"]["NDWI"] = {
        "status": "failed",
        "error": "Test processing failure",
    }

    metadata_path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    result = export_sentinel_request_to_gcs(
        request_dir,
        "test-bucket",
        client=client,
    )

    assert result["completed_products"] == ["NDVI"]
    assert result["status"] == "completed"

    uploaded_names = list(client.fake_bucket.objects)

    assert not any("/NDWI/" in name for name in uploaded_names)


def test_manifest_is_not_published_when_asset_upload_fails(tmp_path):
    request_dir = create_request(tmp_path)
    client = FakeClient()

    original_upload = FakeBlob.upload_from_filename

    def failing_upload(self, *args, **kwargs):
        if self.name.endswith("/NDVI/ndvi.tif"):
            raise RuntimeError("Simulated upload failure")
        return original_upload(self, *args, **kwargs)

    FakeBlob.upload_from_filename = failing_upload

    try:
        with pytest.raises(RuntimeError, match="Simulated upload failure"):
            export_sentinel_request_to_gcs(
                request_dir,
                "test-bucket",
                client=client,
            )
    finally:
        FakeBlob.upload_from_filename = original_upload

    manifest_name = (
        "imagery/sentinel/"
        f"{request_dir.name}/manifest.json"
    )

    assert manifest_name not in client.fake_bucket.objects