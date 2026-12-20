import base64
import hashlib
import json
from pathlib import Path

import google_crc32c
import pytest
from google.api_core.exceptions import PreconditionFailed

from eo.storage.gcs import (
    GCSExportError,
    REQUIRED_ASSETS,
    export_product_to_gcs,
)


def crc32c_base64(data: bytes) -> str:
    return base64.b64encode(
        google_crc32c.Checksum(data).digest()
    ).decode("ascii")


class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket = bucket
        self.name = name
        self.size = None
        self.crc32c = None
        self.generation = None

    def upload_from_filename(self, filename, **kwargs):
        self.bucket.upload_kwargs[self.name] = kwargs.copy()
        self.bucket.chunk_sizes[self.name] = getattr(
            self, "chunk_size", None
        )
        if self.name in self.bucket.objects:
            raise PreconditionFailed("Object already exists")

        data = Path(filename).read_bytes()
        self.bucket.objects[self.name] = data
        self.bucket.generations[self.name] = 1
        self.bucket.upload_order.append(self.name)

    def upload_from_string(self, data, **kwargs):
        if self.name in self.bucket.objects:
            raise PreconditionFailed("Object already exists")

        self.bucket.objects[self.name] = bytes(data)
        self.bucket.generations[self.name] = 1
        self.bucket.upload_order.append(self.name)

    def reload(self, **kwargs):
        data = self.bucket.objects[self.name]
        self.size = len(data)
        self.crc32c = crc32c_base64(data)
        self.generation = self.bucket.generations[self.name]

    def download_as_bytes(self, **kwargs):
        return self.bucket.objects[self.name]


class FakeBucket:
    name = "afrosat-test-bucket"

    def __init__(self):
        self.objects = {}
        self.generations = {}
        self.upload_order = []
        self.upload_kwargs = {}
        self.chunk_sizes = {}

    def blob(self, name):
        return FakeBlob(self, name)


class FakeClient:
    def __init__(self):
        self.fake_bucket = FakeBucket()

    def bucket(self, name):
        assert name == self.fake_bucket.name
        return self.fake_bucket


@pytest.fixture
def product_directory(tmp_path):
    root = tmp_path / "AS05_006596" / "2026-10-28"
    root.mkdir(parents=True)

    asset_paths = {
        "source_original": "source/original.tiff",
        "source_metadata_xml": "source/original.meta.xml",
        "sar_hh_cog": "cog/sar_hh_cog.tif",
        "sar_hh_map_cog": "cog/sar_hh_map_cog.tif",
        "sar_hh_preview": "previews/sar_hh_preview.jpg",
        "sar_hh_thumbnail": "previews/sar_hh_thumbnail.jpg",
        "metadata": "metadata/metadata.json",
        "footprint": "metadata/footprint.geojson",
    }

    sizes = {}
    checksums = {}

    for name in REQUIRED_ASSETS:
        relative_path = asset_paths[name]
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)

        content = f"test asset content: {name}".encode("utf-8")
        path.write_bytes(content)

        sizes[name] = len(content)
        checksums[name] = hashlib.sha256(content).hexdigest()

    manifest = {
        "manifest_version": "1.0",
        "product_id": "AS05_006596",
        "acquisition_date": "2026-10-28",
        "assets": asset_paths,
        "asset_sizes_bytes": sizes,
        "checksums_sha256": checksums,
    }

    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    return root


def test_gcs_export_verifies_assets_and_publishes_manifest_last(
    product_directory,
):
    client = FakeClient()

    result = export_product_to_gcs(
        product_directory,
        bucket_name="afrosat-test-bucket",
        client=client,
    )

    bucket = client.fake_bucket

    assert result["status"] == "completed"
    assert result["manifest_verified"] is True
    assert result["assets_uploaded"] == len(REQUIRED_ASSETS)

    manifest_object = (
        "imagery/airsat/AS05_006596/2026-10-28/manifest.json"
    )

    assert bucket.upload_order[-1] == manifest_object
    assert len(bucket.objects) == len(REQUIRED_ASSETS) + 1

    cloud_manifest = json.loads(bucket.objects[manifest_object])
    assert cloud_manifest["cloud_export"]["status"] == "verified"
    assert len(cloud_manifest["cloud_export"]["assets"]) == len(
        REQUIRED_ASSETS
    )


def test_gcs_export_does_not_publish_manifest_if_asset_conflicts(
    product_directory,
):
    client = FakeClient()

    conflicting_object = (
        "imagery/airsat/AS05_006596/2026-10-28/source/original.tiff"
    )

    client.fake_bucket.objects[conflicting_object] = b"incorrect content"
    client.fake_bucket.generations[conflicting_object] = 1

    with pytest.raises(GCSExportError):
        export_product_to_gcs(
            product_directory,
            bucket_name="afrosat-test-bucket",
            client=client,
        )

    manifest_object = (
        "imagery/airsat/AS05_006596/2026-10-28/manifest.json"
    )

    assert manifest_object not in client.fake_bucket.objects
    assert manifest_object not in client.fake_bucket.upload_order


def test_gcs_export_accepts_identical_existing_assets(product_directory):
    client = FakeClient()

    first = export_product_to_gcs(
        product_directory,
        bucket_name="afrosat-test-bucket",
        client=client,
    )

    original_object_count = len(client.fake_bucket.objects)

    second = export_product_to_gcs(
        product_directory,
        bucket_name="afrosat-test-bucket",
        client=client,
    )

    assert first["manifest_uri"] == second["manifest_uri"]
    assert second["manifest_verified"] is True
    assert len(client.fake_bucket.objects) == original_object_count


def test_gcs_export_rejects_modified_local_asset(product_directory):
    client = FakeClient()

    asset = product_directory / "source" / "original.tiff"
    asset.write_bytes(b"modified source content")

    with pytest.raises(
        GCSExportError,
        match="size differs from manifest|SHA-256",
    ):
        export_product_to_gcs(
            product_directory,
            bucket_name="afrosat-test-bucket",
            client=client,
        )

    assert client.fake_bucket.objects == {}
    assert client.fake_bucket.upload_order == []


def test_gcs_export_rejects_remote_checksum_mismatch(
    product_directory,
    monkeypatch,
):
    client = FakeClient()
    original_reload = FakeBlob.reload

    def reload_with_bad_checksum(blob, **kwargs):
        original_reload(blob, **kwargs)

        if blob.name.endswith("source/original.tiff"):
            blob.crc32c = "incorrect-checksum"

    monkeypatch.setattr(FakeBlob, "reload", reload_with_bad_checksum)

    with pytest.raises(GCSExportError, match="CRC32C"):
        export_product_to_gcs(
            product_directory,
            bucket_name="afrosat-test-bucket",
            client=client,
        )

    manifest_object = (
        "imagery/airsat/AS05_006596/2026-10-28/manifest.json"
    )

    assert manifest_object not in client.fake_bucket.objects


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "   ",
        "../escape",
        "foo/../bar",
        "foo//bar",
        "foo\\bar",
        "///",
    ],
)
def test_gcs_export_rejects_unsafe_prefix(product_directory, prefix):
    client = FakeClient()

    with pytest.raises(GCSExportError):
        export_product_to_gcs(
            product_directory,
            bucket_name="afrosat-test-bucket",
            prefix=prefix,
            client=client,
        )

    assert client.fake_bucket.objects == {}
    assert client.fake_bucket.upload_order == []


def test_gcs_export_rejects_unsafe_manifest_asset_path(product_directory):
    client = FakeClient()
    manifest_path = product_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["assets"]["source_original"] = "../../outside.tiff"
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(GCSExportError, match="asset path|relative asset path"):
        export_product_to_gcs(
            product_directory,
            bucket_name="afrosat-test-bucket",
            client=client,
        )

    assert client.fake_bucket.objects == {}
    assert client.fake_bucket.upload_order == []


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("product_id", "../escape"),
        ("acquisition_date", "2026-13-99"),
        ("acquisition_date", "../2026-10-28"),
    ],
)
def test_gcs_export_rejects_unsafe_product_identity(
    product_directory,
    field,
    value,
):
    client = FakeClient()
    manifest_path = product_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest[field] = value
    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    with pytest.raises(GCSExportError):
        export_product_to_gcs(
            product_directory,
            bucket_name="afrosat-test-bucket",
            client=client,
        )

    assert client.fake_bucket.objects == {}
    assert client.fake_bucket.upload_order == []


def test_gcs_export_rejects_conflicting_existing_manifest(product_directory):
    client = FakeClient()

    manifest_object = (
        "imagery/airsat/AS05_006596/2026-10-28/manifest.json"
    )
    conflicting_manifest = b'{"product_id": "different-product"}'

    client.fake_bucket.objects[manifest_object] = conflicting_manifest
    client.fake_bucket.generations[manifest_object] = 1

    with pytest.raises(GCSExportError):
        export_product_to_gcs(
            product_directory,
            bucket_name="afrosat-test-bucket",
            client=client,
        )

    # The conflicting manifest must never be overwritten.
    assert client.fake_bucket.objects[manifest_object] == conflicting_manifest

    # All required assets may have uploaded, but no manifest replacement
    # or publication should have occurred.
    assert manifest_object not in client.fake_bucket.upload_order


def test_gcs_export_recovers_after_partial_upload_failure(
    product_directory,
    monkeypatch,
):
    client = FakeClient()
    original_upload = FakeBlob.upload_from_filename
    failure = {"triggered": False}

    failed_object = (
        "imagery/airsat/AS05_006596/2026-10-28/"
        "previews/sar_hh_preview.jpg"
    )

    def fail_once(blob, filename, **kwargs):
        if blob.name == failed_object and not failure["triggered"]:
            failure["triggered"] = True
            raise GCSExportError("Simulated temporary upload failure")

        return original_upload(blob, filename, **kwargs)

    monkeypatch.setattr(FakeBlob, "upload_from_filename", fail_once)

    with pytest.raises(GCSExportError, match="temporary upload failure"):
        export_product_to_gcs(
            product_directory,
            bucket_name="afrosat-test-bucket",
            client=client,
        )

    bucket = client.fake_bucket
    manifest_object = (
        "imagery/airsat/AS05_006596/2026-10-28/manifest.json"
    )

    # The failed attempt must not publish the manifest.
    assert manifest_object not in bucket.objects

    # At least one earlier asset should have been uploaded successfully.
    assert bucket.objects
    assert failed_object not in bucket.objects

    # Retry: previously uploaded identical assets should be reused.
    result = export_product_to_gcs(
        product_directory,
        bucket_name="afrosat-test-bucket",
        client=client,
    )

    assert result["status"] == "completed"
    assert result["manifest_verified"] is True
    assert len(bucket.objects) == len(REQUIRED_ASSETS) + 1
    assert bucket.upload_order[-1] == manifest_object

    # Every required asset should now exist.
    for asset_path in (
        "source/original.tiff",
        "source/original.meta.xml",
        "cog/sar_hh_cog.tif",
        "cog/sar_hh_map_cog.tif",
        "previews/sar_hh_preview.jpg",
        "previews/sar_hh_thumbnail.jpg",
        "metadata/metadata.json",
        "metadata/footprint.geojson",
    ):
        assert (
            f"imagery/airsat/AS05_006596/2026-10-28/{asset_path}"
            in bucket.objects
        )


def test_gcs_export_uses_resumable_chunks_and_extended_retry(
    product_directory,
):
    client = FakeClient()
    timeout = 600

    export_product_to_gcs(
        product_directory,
        bucket_name="afrosat-test-bucket",
        client=client,
        timeout=timeout,
    )

    bucket = client.fake_bucket
    expected_chunk_size = 8 * 1024 * 1024

    assert len(bucket.upload_kwargs) == len(REQUIRED_ASSETS)

    for object_name, kwargs in bucket.upload_kwargs.items():
        assert kwargs["timeout"] == timeout
        assert kwargs["retry"].deadline == timeout
        assert kwargs["if_generation_match"] == 0
        assert kwargs["checksum"] == "crc32c"
        assert bucket.chunk_sizes[object_name] == expected_chunk_size
