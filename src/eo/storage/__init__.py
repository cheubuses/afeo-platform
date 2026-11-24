"""Storage backends for AFROSAT EO products."""

from eo.storage.gcs import (
    GCSExportError,
    export_product_to_gcs,
)

__all__ = [
    "GCSExportError",
    "export_product_to_gcs",
]
