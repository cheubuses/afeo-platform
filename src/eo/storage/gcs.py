"""Reusable, verified Google Cloud Storage export utilities."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
from pathlib import Path, PurePosixPath
from datetime import date
from typing import Any


REQUIRED_ASSETS = (
    "source_original",
    "source_metadata_xml",
    "sar_hh_cog",
    "sar_hh_map_cog",
    "sar_hh_preview",
    "sar_hh_thumbnail",
    "metadata",
    "footprint",
)


class GCSExportError(RuntimeError):
    """Raised when a GCS export cannot be completed and verified."""


def _validate_path_segment(value: Any, label: str) -> str:
    """Validate one safe GCS object-name segment."""
    segment = str(value)

    if (
        not segment
        or segment in {".", ".."}
        or "/" in segment
        or "\\" in segment
        or any(ord(char) < 32 for char in segment)
    ):
        raise GCSExportError(f"Invalid {label}: {segment!r}")

    return segment


def _validate_prefix(prefix: str) -> str:
    """Validate a relative GCS prefix."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise GCSExportError("A non-empty relative GCS prefix is required.")

    if "\\" in prefix:
        raise GCSExportError("GCS prefix must use forward slashes.")

    clean = prefix.strip("/")

    if not clean:
        raise GCSExportError("GCS prefix cannot be only slashes.")

    parts = clean.split("/")

    if any(
        not part or part in {".", ".."} or any(ord(c) < 32 for c in part)
        for part in parts
    ):
        raise GCSExportError(f"Invalid GCS prefix: {prefix!r}")

    return "/".join(parts)


def _validate_asset_path(value: str, label: str) -> str:
    """Validate a relative POSIX asset path from the local manifest."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise GCSExportError(f"Invalid asset path for {label}.")

    path = PurePosixPath(value)

    if path.is_absolute() or any(
        part in {"", ".", ".."} for part in value.split("/")
    ):
        raise GCSExportError(
            f"Unsafe relative asset path for {label}: {value!r}"
        )

    return path.as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def _crc32c(path: Path) -> str:
    try:
        import google_crc32c
    except ImportError as exc:
        raise GCSExportError(
            "google-crc32c is required for upload verification."
        ) from exc

    checksum = google_crc32c.Checksum()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)

    return base64.b64encode(checksum.digest()).decode("ascii")


def _verify_local_assets(
    root: Path,
    manifest: dict[str, Any],
) -> dict[str, Path]:
    assets = manifest.get("assets")
    sizes = manifest.get("asset_sizes_bytes")
    checksums = manifest.get("checksums_sha256")

    if not isinstance(assets, dict):
        raise GCSExportError("Manifest has no valid assets registry.")

    if not isinstance(sizes, dict) or not isinstance(checksums, dict):
        raise GCSExportError(
            "Manifest is missing asset sizes or SHA-256 checksums."
        )

    paths = {}

    for name in REQUIRED_ASSETS:
        relative_path = assets.get(name)

        if not relative_path:
            raise GCSExportError(
                f"Required asset is missing from manifest: {name}"
            )

        relative_path = _validate_asset_path(relative_path, name)
        path = (root / relative_path).resolve()

        if not path.is_relative_to(root.resolve()):
            raise GCSExportError(
                f"Asset path escapes product directory: {name}"
            )

        if not path.is_file():
            raise GCSExportError(
                f"Required local asset does not exist: {path}"
            )

        if path.stat().st_size != sizes.get(name):
            raise GCSExportError(
                f"Local asset size differs from manifest: {name}"
            )

        if _sha256(path) != checksums.get(name):
            raise GCSExportError(
                f"Local asset SHA-256 differs from manifest: {name}"
            )

        paths[name] = path

    return paths


def _upload_and_verify(
    bucket: Any,
    local_path: Path,
    object_name: str,
    timeout: int,
) -> dict[str, Any]:
    from google.api_core.exceptions import PreconditionFailed
    from google.cloud.storage.retry import DEFAULT_RETRY

    local_size = local_path.stat().st_size
    local_crc32c = _crc32c(local_path)

    blob = bucket.blob(object_name)
    # Use manageable resumable-upload chunks for large SAR assets.
    blob.chunk_size = 8 * 1024 * 1024

    content_type = (
        mimetypes.guess_type(local_path.name)[0]
        or "application/octet-stream"
    )

    try:
        blob.upload_from_filename(
            str(local_path),
            content_type=content_type,
            checksum="crc32c",
            if_generation_match=0,
            timeout=timeout,
            retry=DEFAULT_RETRY.with_deadline(timeout),
        )
    except PreconditionFailed:
        # Safe retry: accept an existing object only if its
        # size and checksum match the intended local asset.
        blob.reload(timeout=timeout)

    else:
        blob.reload(timeout=timeout)

    if blob.size != local_size:
        raise GCSExportError(
            f"Remote size verification failed: {object_name}"
        )

    if blob.crc32c != local_crc32c:
        raise GCSExportError(
            f"Remote CRC32C verification failed: {object_name}"
        )

    return {
        "object": object_name,
        "uri": f"gs://{bucket.name}/{object_name}",
        "size_bytes": local_size,
        "crc32c": local_crc32c,
        "verified": True,
        "generation": str(blob.generation) if blob.generation else None,
    }


def export_product_to_gcs(
    product_dir: str | Path,
    bucket_name: str,
    prefix: str = "imagery/airsat",
    *,
    client: Any = None,
    project: str | None = None,
    timeout: int = 600,
) -> dict[str, Any]:
    """Upload and verify a product, publishing its manifest last.

    Uses Application Default Credentials when no client is supplied.
    Existing objects are accepted only when their size and CRC32C
    match the local files. Existing mismatched objects are never
    overwritten automatically.
    """

    import google_crc32c
    from google.api_core.exceptions import PreconditionFailed
    from google.cloud import storage

    root = Path(product_dir).expanduser().resolve()
    manifest_path = root / "manifest.json"

    if not root.is_dir() or not manifest_path.is_file():
        raise GCSExportError(
            f"Product directory or manifest not found: {root}"
        )

    if not bucket_name or not bucket_name.strip():
        raise GCSExportError("A GCS bucket name is required.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    product_id = manifest.get("product_id")
    acquisition_date = manifest.get("acquisition_date")

    if not product_id or not acquisition_date:
        raise GCSExportError(
            "Manifest must contain product_id and acquisition_date."
        )

    product_id = _validate_path_segment(product_id, "product_id")
    acquisition_date = _validate_path_segment(
        acquisition_date, "acquisition_date"
    )

    try:
        if date.fromisoformat(acquisition_date).isoformat() != acquisition_date:
            raise ValueError
    except ValueError as exc:
        raise GCSExportError(
            f"Invalid acquisition_date: {acquisition_date!r}"
        ) from exc

    clean_prefix = _validate_prefix(prefix)
    asset_paths = _verify_local_assets(root, manifest)

    object_prefix = "/".join(
        (clean_prefix, product_id, acquisition_date)
    )

    if client is None:
        client = storage.Client(project=project)

    bucket = client.bucket(bucket_name)
    uploaded = {}

    # Upload and verify every required asset before manifest publication.
    for name, local_path in asset_paths.items():
        relative_path = manifest["assets"][name]
        object_name = f"{object_prefix}/{relative_path}"

        uploaded[name] = _upload_and_verify(
            bucket,
            local_path,
            object_name,
            timeout,
        )

    # Publish a cloud-specific manifest without changing the local one.
    cloud_manifest = dict(manifest)
    cloud_manifest["cloud_export"] = {
        "provider": "google_cloud_storage",
        "bucket": bucket_name,
        "prefix": object_prefix,
        "status": "verified",
        "assets": uploaded,
        "manifest_published_after_asset_verification": True,
    }

    manifest_bytes = (
        json.dumps(cloud_manifest, indent=2) + "\n"
    ).encode("utf-8")

    manifest_object = f"{object_prefix}/manifest.json"
    manifest_blob = bucket.blob(manifest_object)

    manifest_crc32c = base64.b64encode(
        google_crc32c.Checksum(manifest_bytes).digest()
    ).decode("ascii")

    try:
        manifest_blob.upload_from_string(
            manifest_bytes,
            content_type="application/json",
            checksum="crc32c",
            if_generation_match=0,
            timeout=timeout,
        )
        manifest_blob.reload(timeout=timeout)

    except PreconditionFailed:
        manifest_blob.reload(timeout=timeout)

        # A previously published manifest is accepted only if identical.
        existing = manifest_blob.download_as_bytes(timeout=timeout)

        if existing != manifest_bytes:
            raise GCSExportError(
                "An existing GCS manifest differs from this export. "
                "Refusing to overwrite it."
            )

    if manifest_blob.size != len(manifest_bytes):
        raise GCSExportError(
            "Remote manifest size verification failed."
        )

    if manifest_blob.crc32c != manifest_crc32c:
        raise GCSExportError(
            "Remote manifest CRC32C verification failed."
        )

    return {
        "status": "completed",
        "provider": "google_cloud_storage",
        "bucket": bucket_name,
        "prefix": object_prefix,
        "manifest_uri": f"gs://{bucket_name}/{manifest_object}",
        "manifest_verified": True,
        "assets_uploaded": len(uploaded),
        "assets": uploaded,
    }
