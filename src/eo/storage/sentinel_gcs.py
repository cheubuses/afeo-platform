
"""Verified Google Cloud Storage export for Sentinel-2 processing requests."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import google_crc32c
from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage


class SentinelGCSExportError(RuntimeError):
    """Raised when Sentinel-2 GCS export or verification fails."""


REQUIRED_PRODUCT_ASSETS = (
    "product_path",
    "metadata_path",
    "manifest_path",
)

OPTIONAL_PRODUCT_ASSETS = (
    "valid_count_path",
    "preview_path",
)


def _file_checksums(path: Path) -> dict[str, str]:
    """Calculate SHA-256 and CRC32C in one streaming pass."""
    sha256 = hashlib.sha256()
    crc32c = google_crc32c.Checksum()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            sha256.update(chunk)
            crc32c.update(chunk)

    return {
        "sha256": sha256.hexdigest(),
        "crc32c": base64.b64encode(crc32c.digest()).decode("ascii"),
    }


def _prepare_asset(
    request_dir: Path,
    file_path: str | Path,
    product: str | None,
    asset_type: str,
) -> dict[str, Any]:
    """Validate an asset and prepare its request-relative inventory record."""
    root = request_dir.resolve()
    path = Path(file_path)

    if not path.is_absolute():
        path = root / path

    path = path.resolve()

    try:
        relative_path = path.relative_to(root)
    except ValueError as exc:
        raise SentinelGCSExportError(
            f"Asset is outside the request directory: {path}"
        ) from exc

    if not path.is_file():
        raise SentinelGCSExportError(
            f"Required export asset does not exist: {path}"
        )

    size = path.stat().st_size
    if size <= 0:
        raise SentinelGCSExportError(
            f"Export asset is empty: {path}"
        )

    checksums = _file_checksums(path)

    return {
        "product": product,
        "asset_type": asset_type,
        "path": relative_path.as_posix(),
        "size_bytes": size,
        **checksums,
    }


def _verify_existing_object(blob: Any, asset: dict[str, Any]) -> None:
    """Verify an existing object using remote size and CRC32C metadata."""
    blob.reload()

    if blob.size != asset["size_bytes"]:
        raise SentinelGCSExportError(
            f"Existing GCS object has a different size: {blob.name}"
        )

    if blob.crc32c != asset["crc32c"]:
        raise SentinelGCSExportError(
            f"Existing GCS object has different content: {blob.name}"
        )

    remote_sha256 = (blob.metadata or {}).get("sha256")

    if remote_sha256 != asset["sha256"]:
        raise SentinelGCSExportError(
            f"Existing GCS object has different SHA-256 metadata: {blob.name}"
        )


def _upload_verified(
    bucket: Any,
    request_dir: Path,
    asset: dict[str, Any],
    object_name: str,
) -> None:
    """Upload without overwriting and verify the resulting object."""
    local_path = request_dir / asset["path"]
    blob = bucket.blob(object_name)

    blob.metadata = {"sha256": asset["sha256"]}

    try:
        blob.upload_from_filename(
            str(local_path),
            if_generation_match=0,
            checksum="crc32c",
        )
    except PreconditionFailed:
        _verify_existing_object(blob, asset)
        return

    _verify_existing_object(blob, asset)

def export_sentinel_request_to_gcs(
    request_dir: str | Path,
    bucket_name: str,
    prefix: str = "imagery/sentinel",
    client: Any | None = None,
) -> dict[str, Any]:
    """
    Export explicitly approved Sentinel-2 request deliverables to GCS.

    Uploads request metadata and completed product assets only.
    Publishes the request-level manifest last.

    Existing objects are never overwritten. Identical existing objects
    are accepted, making repeated exports safe.
    """
    request_dir = Path(request_dir).resolve()

    if not request_dir.is_dir():
        raise SentinelGCSExportError(
            f"Request directory does not exist: {request_dir}"
        )

    request_metadata_path = request_dir / "request_metadata.json"

    if not request_metadata_path.is_file():
        raise SentinelGCSExportError(
            "Request metadata file is missing."
        )

    try:
        request_metadata = json.loads(
            request_metadata_path.read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise SentinelGCSExportError(
            f"Cannot read request metadata: {exc}"
        ) from exc

    if not isinstance(request_metadata, dict):
        raise SentinelGCSExportError(
            "Request metadata must contain a JSON object."
        )


    request_id = request_metadata.get("request_id")
    if not request_id:
        raise SentinelGCSExportError(
            "Request metadata does not contain request_id."
        )

    if not bucket_name or not bucket_name.strip():
        raise SentinelGCSExportError("A GCS bucket name is required.")

    clean_prefix = prefix.strip("/")
    if not clean_prefix:
        raise SentinelGCSExportError("A GCS prefix is required.")
    prefix_parts = clean_prefix.split("/")

    if (
    any(part in {".", "..", ""} for part in prefix_parts)
    or "\\" in clean_prefix
):
        raise SentinelGCSExportError(
        f"Unsafe GCS prefix: {prefix!r}"
    )

    if client is None:
        client = storage.Client()

    bucket = client.bucket(bucket_name)

    # The request folder name keeps separate processing requests isolated.
    request_prefix = f"{clean_prefix}/{request_dir.name}"

    assets: list[dict[str, Any]] = []

    # Request-level metadata is always included.
    assets.append(
        _prepare_asset(
            request_dir,
            request_metadata_path,
            product=None,
            asset_type="request_metadata",
        )
    )

    products = request_metadata.get("products", {})

    if not isinstance(products, dict):
        raise SentinelGCSExportError(
            "Request metadata contains an invalid products section."
        )

    # Inventory only completed products and explicitly approved assets.
    for product_name, product_result in sorted(products.items()):
        if not isinstance(product_result, dict):
            continue

        if product_result.get("status") != "completed":
            continue

        for key in REQUIRED_PRODUCT_ASSETS:
            file_path = product_result.get(key)

            if not file_path:
                raise SentinelGCSExportError(
                    f"{product_name} is missing required asset reference: {key}"
                )

            assets.append(
                _prepare_asset(
                    request_dir,
                    file_path,
                    product=product_name,
                    asset_type=key,
                )
            )

        for key in OPTIONAL_PRODUCT_ASSETS:
            file_path = product_result.get(key)

            if file_path:
                assets.append(
                    _prepare_asset(
                        request_dir,
                        file_path,
                        product=product_name,
                        asset_type=key,
                    )
                )

    completed_products = sorted(
        name
        for name, result in products.items()
        if isinstance(result, dict)
        and result.get("status") == "completed"
    )

    if not completed_products:
        raise SentinelGCSExportError(
            "There are no completed products to export."
        )

    manifest = {
        "manifest_version": "1.0",
        "source": "Sentinel-2",
        "request_id": request_id,
        "request_folder": request_dir.name,
        "processing_status": request_metadata.get("status"),
        "requested_products": request_metadata.get(
            "requested_products", []
        ),
        "completed_products": completed_products,
        "assets": assets,
    }

    # Upload every asset first. The manifest is the final publication marker.
    for asset in assets:
        object_name = f"{request_prefix}/{asset['path']}"
        _upload_verified(
            bucket,
            request_dir,
            asset,
            object_name,
        )

    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")

    manifest_checksums = {
        "sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "crc32c": base64.b64encode(
            google_crc32c.Checksum(manifest_bytes).digest()
        ).decode("ascii"),
    }

    manifest_asset = {
        "path": "manifest.json",
        "size_bytes": len(manifest_bytes),
        **manifest_checksums,
    }

    manifest_blob = bucket.blob(
        f"{request_prefix}/manifest.json"
    )
    manifest_blob.metadata = {
        "sha256": manifest_asset["sha256"]
    }

    try:
        manifest_blob.upload_from_string(
            manifest_bytes,
            content_type="application/json",
            if_generation_match=0,
            checksum="crc32c",
        )
    except PreconditionFailed:
        _verify_existing_object(manifest_blob, manifest_asset)
    else:
        _verify_existing_object(manifest_blob, manifest_asset)

    return {
        "status": "completed",
        "bucket": bucket_name,
        "prefix": request_prefix,
        "manifest": f"gs://{bucket_name}/{request_prefix}/manifest.json",
        "asset_count": len(assets),
        "completed_products": completed_products,
        "verified": True,
    }
