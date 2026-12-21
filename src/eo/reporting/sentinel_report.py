"""Generate a standalone Sentinel-2 analysis PDF from a completed request."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.warp import transform_geom
from shapely.geometry import shape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table,
    TableStyle, PageBreak, KeepTogether,
)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)
def create_aoi_pixel_mask(src, aoi_geometry_wgs84: dict) -> np.ndarray:
    """Return pixels whose centres fall inside the submitted WGS84 AOI."""
    if src.crs is None:
        raise ValueError("Raster has no CRS; cannot apply AOI masking.")

    if not aoi_geometry_wgs84:
        raise ValueError("AOI geometry is missing from product metadata.")

    aoi_in_raster_crs = transform_geom(
        "EPSG:4326",
        src.crs,
        aoi_geometry_wgs84,
    )

    return geometry_mask(
        [aoi_in_raster_crs],
        out_shape=(src.height, src.width),
        transform=src.transform,
        invert=True,
        all_touched=False,
    )


def raster_statistics(
    path: Path,
    aoi_geometry_wgs84: dict | None = None,
) -> list[dict]:
    """Calculate statistics from valid pixels, optionally restricted to AOI."""
    results = []

    with rasterio.open(path) as src:
        inside_aoi = (
            create_aoi_pixel_mask(src, aoi_geometry_wgs84)
            if aoi_geometry_wgs84 is not None
            else np.ones((src.height, src.width), dtype=bool)
        )

        for band in range(1, src.count + 1):
            data = src.read(band, masked=True)

            values = np.ma.array(
                data,
                mask=np.ma.getmaskarray(data) | ~inside_aoi,
            ).compressed()

            if values.size == 0:
                raise ValueError(
                    f"No valid pixels inside AOI in {path}, band {band}"
                )

            results.append({
                "band": band,
                "valid_pixels": int(values.size),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "std": float(values.std()),
            })

    return results


def create_histogram(
    raster_path: Path,
    output_path: Path,
    title: str,
    aoi_geometry_wgs84: dict | None = None,
):
    """Create a histogram using valid pixels inside the AOI."""
    with rasterio.open(raster_path) as src:
        data = src.read(1, masked=True)

        if aoi_geometry_wgs84 is not None:
            inside_aoi = create_aoi_pixel_mask(
                src,
                aoi_geometry_wgs84,
            )
            values = np.ma.array(
                data,
                mask=np.ma.getmaskarray(data) | ~inside_aoi,
            ).compressed()
        else:
            values = data.compressed()

    if values.size == 0:
        raise ValueError(
            f"No valid pixels available for histogram: {raster_path}"
        )

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(values, bins=60, edgecolor="white", linewidth=0.25)
    ax.set_title(title)
    ax.set_xlabel("Index value")
    ax.set_ylabel("Pixel frequency")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def create_aoi_map(metadata: dict, output_path: Path):
    """Plot the request AOI against the output raster footprint."""
    input_data = metadata["input"]
    spatial = metadata["spatial"]

    aoi = shape(input_data["aoi_geometry_wgs84"])
    footprint = shape(spatial["raster_footprint_wgs84"])

    fig, ax = plt.subplots(figsize=(7, 6))

    def draw_polygons(geometry, facecolor, edgecolor, label):
        polygons = (
            list(geometry.geoms)
            if geometry.geom_type == "MultiPolygon"
            else [geometry]
        )

        for index, polygon in enumerate(polygons):
            x, y = polygon.exterior.xy
            ax.fill(
                x,
                y,
                facecolor=facecolor,
                edgecolor=edgecolor,
                alpha=0.8 if label == "Raster footprint" else 1,
                linewidth=2 if label == "Requested AOI" else 1,
                label=label if index == 0 else None,
            )

    draw_polygons(
        footprint, "#dce8f2", "#4477aa", "Raster footprint"
    )
    draw_polygons(
        aoi, "none", "red", "Requested AOI"
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Study area and raster footprint")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    ax.set_aspect("equal", adjustable="datalim")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

def create_observation_chart(
    count_path: Path,
    product_path: Path,
    output_path: Path,
    aoi_geometry_wgs84: dict | None = None,
) -> dict:
    """Summarise observation counts where the product is valid."""
    count_path = Path(count_path)
    product_path = Path(product_path)

    if not product_path.is_file():
        raise FileNotFoundError(
            f"Product raster not found: {product_path}"
        )

    if not count_path.is_file():
        raise FileNotFoundError(
            f"Observation-count raster not found: {count_path}"
        )

    with rasterio.open(product_path) as product:
        product_valid = product.dataset_mask() > 0

        if aoi_geometry_wgs84 is not None:
            inside_aoi = create_aoi_pixel_mask(
                product,
                aoi_geometry_wgs84,
            )
            product_valid &= inside_aoi

        product_crs = product.crs
        product_transform = product.transform

    with rasterio.open(count_path) as count_ds:
        counts = count_ds.read(1)
        count_valid = count_ds.dataset_mask() > 0

        if counts.shape != product_valid.shape:
            raise ValueError(
                "Observation-count raster dimensions do not match product."
            )

        if count_ds.crs != product_crs:
            raise ValueError(
                "Observation-count raster CRS does not match product."
            )

        if count_ds.transform != product_transform:
            raise ValueError(
                "Observation-count raster transform does not match product."
            )

    valid_counts = counts[product_valid & count_valid]

    unique_counts = sorted(
        int(value)
        for value in np.unique(valid_counts)
        if value > 0
    )

    distribution = {
        str(value): int(np.count_nonzero(valid_counts == value))
        for value in unique_counts
    }

    outside_product = int(
        np.count_nonzero(
            count_valid
            & ~product_valid
            & (
                inside_aoi
                if aoi_geometry_wgs84 is not None
                else np.ones(product_valid.shape, dtype=bool)
            )
        )
    )

    fig, ax = plt.subplots(figsize=(7, 3.4))

    if distribution:
        labels = [f"{value} scenes" for value in unique_counts]
        values = [distribution[str(value)] for value in unique_counts]
        ax.bar(labels, values)

    ax.set_ylabel("Valid product pixels")
    ax.set_title("Valid observations contributing to product area")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    return {
        "distribution_pixels": distribution,
        "product_valid_pixels": int(product_valid.sum()),
        "count_valid_outside_product": outside_product,
    }


def count_ds_mask(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.dataset_mask() > 0


def make_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontSize=23,
        leading=29,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=12,
    ))
    styles.add(ParagraphStyle(
        name="Section",
        parent=styles["Heading1"],
        fontSize=16,
        leading=20,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=8,
        spaceAfter=9,
    ))
    styles.add(ParagraphStyle(
        name="Subsection",
        parent=styles["Heading2"],
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#365F91"),
        spaceBefore=7,
        spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="SmallNote",
        parent=styles["BodyText"],
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#555555"),
    ))
    return styles


def make_table(rows, widths=None):
    table = Table(rows, colWidths=widths, repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F1F5F9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table



def generate_report(request_dir: Path) -> Path:
    """Generate a report using only products completed for this request."""
    request_dir = request_dir.resolve()
    request_path = request_dir / "request_metadata.json"

    if not request_path.is_file():
        raise FileNotFoundError(f"Missing request metadata: {request_path}")

    request = read_json(request_path)

    if request.get("status") != "completed":
        raise ValueError("A report can only be generated for a completed request.")

    report_dir = request_dir / "report"
    figures_dir = report_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Only include products that actually completed.
    products = {}

    for name in ("NDVI", "NDWI", "RGB"):
        record = request.get("products", {}).get(name)

        if not record or record.get("status") != "completed":
            continue

        for field in ("product_path", "metadata_path"):
            if not record.get(field):
                raise ValueError(
                    f"Completed {name} product is missing {field}."
                )

        product_path = request_dir / record["product_path"]
        metadata_path = request_dir / record["metadata_path"]

        for required in (product_path, metadata_path):
            if not required.is_file():
                raise FileNotFoundError(
                    f"Missing report input: {required}"
                )

        metadata = read_json(metadata_path)
        aoi = metadata.get("input", {}).get("aoi_geometry_wgs84")

        if not aoi:
            raise ValueError(
                f"AOI geometry is missing from {name} metadata."
            )

        preview_path = (
            request_dir / record["preview_path"]
            if record.get("preview_path")
            else None
        )

        if preview_path is not None and not preview_path.is_file():
            preview_path = None

        products[name] = {
            "record": record,
            "path": product_path,
            "metadata": metadata,
            "preview": preview_path,
            "statistics": raster_statistics(product_path, aoi),
        }

    if not products:
        raise ValueError(
            "No completed NDVI, NDWI or RGB products are available for reporting."
        )

    # Use the first completed product for shared request information.
    reference = next(iter(products.values()))["metadata"]
    input_data = reference["input"]
    source = reference.get("source", {})
    spatial = reference.get("spatial", {})
    masking = reference.get("masking", {})
    temporal = reference.get("temporal_composite", {})
    processing = reference.get("processing", {})

    scenes = source.get("scenes", [])
    request_id = request.get("request_id", "Unknown")
    start = request.get("start_date", input_data.get("start_date", "Unknown"))
    end = request.get("end_date", input_data.get("end_date", "Unknown"))

    product_names = list(products)
    product_label = ", ".join(product_names)

    # Calculate geographic AOI area using an equal-area projection.
    aoi_geometry = input_data["aoi_geometry_wgs84"]

    aoi_equal_area = shape(
        transform_geom(
            "EPSG:4326",
            "EPSG:6933",
            aoi_geometry,
        )
    )

    aoi_area_km2 = aoi_equal_area.area / 1_000_000
    aoi_bounds = shape(aoi_geometry).bounds

    bounds_text = (
        f"West {aoi_bounds[0]:.5f}, South {aoi_bounds[1]:.5f}, "
        f"East {aoi_bounds[2]:.5f}, North {aoi_bounds[3]:.5f}"
    )

    # Calculate coverage independently for each completed product.
    for name, item in products.items():
        with rasterio.open(item["path"]) as raster:
            inside_aoi = create_aoi_pixel_mask(
                raster,
                aoi_geometry,
            )

            aoi_pixels = int(inside_aoi.sum())

            pixel_area_m2 = abs(
                raster.transform.a * raster.transform.e
                - raster.transform.b * raster.transform.d
            )

        valid_pixels = item["statistics"][0]["valid_pixels"]

        item["aoi_pixels"] = aoi_pixels
        item["coverage_percent"] = (
            100 * valid_pixels / aoi_pixels
            if aoi_pixels else 0
        )
        item["valid_area_km2"] = (
            valid_pixels * pixel_area_m2 / 1_000_000
        )

    # Study area map.
    aoi_map = figures_dir / "study_area.png"
    create_aoi_map(reference, aoi_map)

    # Generate AOI-specific histograms for index products.
    for name in ("NDVI", "NDWI"):
        if name not in products:
            continue

        chart_path = figures_dir / f"{name.lower()}_histogram.png"

        create_histogram(
            products[name]["path"],
            chart_path,
            f"{name} pixel-value distribution inside AOI",
            input_data["aoi_geometry_wgs84"],
        )

        products[name]["histogram"] = chart_path

    # Observation availability is optional.
    observation_summary = None
    observation_chart = None
    observation_product = None

    # Prefer NDVI, otherwise use another completed product with a count raster.
    for name in ("NDVI", "NDWI", "RGB"):
        if name not in products:
            continue

        count_path_value = products[name]["record"].get("valid_count_path")

        if count_path_value:
            count_path = request_dir / count_path_value

            if count_path.is_file():
                observation_product = name
                observation_chart = figures_dir / "observation_counts.png"

                observation_summary = create_observation_chart(
                    count_path,
                    products[name]["path"],
                    observation_chart,
                    input_data["aoi_geometry_wgs84"],
                )
                break

    styles = make_styles()
    story = []

    # Cover page.
    story += [
        Spacer(1, 28 * mm),
        Paragraph("SENTINEL-2", styles["ReportTitle"]),
        Paragraph("Earth Observation Analysis Report", styles["Title"]),
        Spacer(1, 8 * mm),
        Paragraph(
            f"<b>Reporting period:</b> {start} to {end}",
            styles["BodyText"],
        ),
        Paragraph(
            f"<b>Request ID:</b> {request_id}",
            styles["BodyText"],
        ),
        Paragraph(
            f"<b>Completed products:</b> {product_label}",
            styles["BodyText"],
        ),
        Spacer(1, 12 * mm),
        Image(str(aoi_map), width=155 * mm, height=112 * mm),
        Spacer(1, 5 * mm),
        Paragraph(
            "This report summarises the Sentinel-2 products successfully "
            "generated for the submitted area of interest. Statistics "
            "are calculated using valid raster pixels within that AOI.",
            styles["BodyText"],
        ),
        PageBreak(),
    ]

    # Executive summary, including actual AOI-specific index findings.
    index_findings = []

    for name in ("NDVI", "NDWI"):
        if name not in products:
            continue

        stats = products[name]["statistics"][0]

        index_findings.append(
            f"{name}: mean {stats['mean']:.3f}, "
            f"range {stats['minimum']:.3f} to {stats['maximum']:.3f}"
        )

    summary_text = (
        f"The request processed {len(scenes)} Sentinel-2 scenes "
        f"for an AOI of {aoi_area_km2:.2f} km². "
        f"The following products completed successfully: {product_label}. "
        f"The recorded temporal composite method is "
        f"{temporal.get('method', processing.get('composite_method', 'Not recorded'))}."
    )

    if index_findings:
        summary_text += (
            " AOI-specific index results: "
            + "; ".join(index_findings)
            + "."
        )

    story += [
        Paragraph("1. Executive summary", styles["Section"]),
        Paragraph(summary_text, styles["BodyText"]),
        Paragraph(
            "Index statistics describe the selected temporal composite "
            "within the submitted AOI; they are not land-cover or "
            "crop-condition classifications.",
            styles["SmallNote"],
        ),
        Spacer(1, 4 * mm),
    ]

    resolution = spatial.get("resolution", {})
    if isinstance(resolution, dict):
        pixel_size = (
            f"{resolution.get('x', 'Unknown')} m × "
            f"{resolution.get('y', 'Unknown')} m"
        )
    else:
        pixel_size = str(resolution or "Not recorded")

    dimensions = (
        f"{spatial.get('width', 'Unknown')} × "
        f"{spatial.get('height', 'Unknown')}"
    )

    processing_mode = (
        processing.get("mode")
        or next(
            (
                item["record"].get("processing_mode")
                for item in products.values()
                if item["record"].get("processing_mode")
            ),
            "Not recorded",
        )
    )

    tile_counts = sorted({
        str(
            item["metadata"].get("processing", {}).get(
                "tile_count",
                item["record"].get("tile_count", "Not recorded"),
            )
        )
        for item in products.values()
    })

    story += [
        make_table([
            ["Parameter", "Recorded value"],
            ["Acquisition period", f"{start} to {end}"],
            ["Scenes selected", str(len(scenes))],
            [
                "Cloud-cover filter",
                f"{input_data.get('cloud_cover_threshold', 'Not recorded')}%",
            ],
            [
                "Composite method",
                temporal.get(
                    "method",
                    processing.get("composite_method", "Not recorded"),
                ),
            ],
            ["Coordinate reference system", spatial.get("crs", "Not recorded")],
            ["Pixel size", pixel_size],
            ["Raster dimensions", dimensions],
            ["Processing mode", str(processing_mode)],
            ["Tiles per product", ", ".join(tile_counts)],
        ], widths=[65 * mm, 105 * mm]),
        Spacer(1, 5 * mm),
        Paragraph("2. Study area", styles["Section"]),
        Image(str(aoi_map), width=145 * mm, height=112 * mm),
        make_table([
            ["AOI measurement", "Recorded value"],
            ["Geographic area", f"{aoi_area_km2:.3f} km²"],
            ["Geographic bounds (WGS84)", bounds_text],
        ], widths=[65 * mm, 105 * mm]),
        Spacer(1, 3 * mm),
        Paragraph(
            "The red outline represents the submitted AOI. The shaded "
            "polygon represents the raster footprint. Raster coverage "
            "outside the AOI is excluded from the AOI-specific statistics. "
            "AOI area is calculated using the EPSG:6933 equal-area projection.",
            styles["SmallNote"],
        ),
        PageBreak(),
    ]

    # Satellite acquisitions.
    story.append(
        Paragraph("3. Satellite acquisitions", styles["Section"])
    )

    scene_rows = [
        ["Scene ID", "Platform", "Acquisition date", "Cloud cover"]
    ]

    for scene in scenes:
        acquisition = scene.get("acquisition_datetime", "Not recorded")

        scene_rows.append([
            scene.get("scene_id", "Not recorded"),
            scene.get("platform", "Not recorded"),
            acquisition[:10] if acquisition != "Not recorded" else acquisition,
            (
                f"{scene['cloud_cover_percent']:.3f}%"
                if scene.get("cloud_cover_percent") is not None
                else "Not recorded"
            ),
        ])

    if len(scene_rows) == 1:
        scene_rows.append(["No scene details recorded", "-", "-", "-"])

    story += [
        make_table(
            scene_rows,
            widths=[77 * mm, 25 * mm, 34 * mm, 25 * mm],
        ),
        Spacer(1, 5 * mm),
    ]

    # Product-specific sections.
    section_number = 4

    descriptions = {
        "RGB": "True-colour composite",
        "NDVI": "Normalized Difference Vegetation Index",
        "NDWI": "McFeeters Normalized Difference Water Index",
    }

    interpretations = {
        "RGB": (
            "The true-colour composite provides visual context for the "
            "study area. Visual appearance alone is not a quantitative "
            "land-cover classification."
        ),
        "NDVI": (
            "NDVI represents the contrast between near-infrared and red "
            "surface reflectance. Higher positive values commonly indicate "
            "stronger vegetation signal. Lower or negative values may "
            "occur over bare surfaces, water or other non-vegetated features. "
            "The index alone does not establish crop type, yield or plant health."
        ),
        "NDWI": (
            "This product uses the McFeeters formulation "
            "(Green - NIR) / (Green + NIR). Positive values can indicate "
            "water-related spectral responses, but interpretation depends "
            "on local surface conditions."
        ),
    }

    for name in ("RGB", "NDVI", "NDWI"):
        if name not in products:
            continue

        item = products[name]
        stats_list = item["statistics"]

        story.append(
            Paragraph(
                f"{section_number}. {descriptions[name]} ({name})",
                styles["Section"],
            )
        )

        if item["preview"] is not None:
            story.append(
                Image(
                    str(item["preview"]),
                    width=150 * mm,
                    height=105 * mm,
                )
            )
        else:
            story.append(
                Paragraph(
                    "A preview image was not available for this product.",
                    styles["SmallNote"],
                )
            )

        if name in ("NDVI", "NDWI"):
            story.append(
                Paragraph("Pixel-value distribution", styles["Subsection"])
            )
            story.append(
                Image(
                    str(item["histogram"]),
                    width=150 * mm,
                    height=70 * mm,
                )
            )

        # Use the AOI coverage calculated once for this product.
        valid_pixels = stats_list[0]["valid_pixels"]
        coverage = item["coverage_percent"]
        valid_area = item["valid_area_km2"]

        table_rows = [
            ["Statistic", "Value"],
        ]

        for stats in stats_list:
            band = stats["band"]
            prefix = f"Band {band} " if len(stats_list) > 1 else ""

            table_rows.extend([
                [f"{prefix}Minimum", f"{stats['minimum']:.6f}"],
                [f"{prefix}Maximum", f"{stats['maximum']:.6f}"],
                [f"{prefix}Mean", f"{stats['mean']:.6f}"],
                [f"{prefix}Median", f"{stats['median']:.6f}"],
                [f"{prefix}Standard deviation", f"{stats['std']:.6f}"],
            ])

        table_rows.extend([
            ["Valid pixels inside AOI", f"{valid_pixels:,}"],
            ["AOI pixel coverage", f"{coverage:.2f}%"],
            ["Mapped valid pixel area", f"{valid_area:.2f} km²"],
        ])

        story += [
            make_table(
                table_rows,
                widths=[75 * mm, 65 * mm],
            ),
            Spacer(1, 3 * mm),
            Paragraph("Interpretation", styles["Subsection"]),
            Paragraph(interpretations[name], styles["BodyText"]),
            Paragraph(
                "Mapped valid pixel area is calculated from valid raster "
                "pixels inside the AOI. It is not a measurement of the "
                "AOI's total geographic area.",
                styles["SmallNote"],
            ),
            PageBreak(),
        ]

        section_number += 1

    # Observation availability, when available.
    if observation_summary is not None:
        story += [
            Paragraph(
                f"{section_number}. Observation availability and data quality",
                styles["Section"],
            ),
            Paragraph(
                f"The observation-count raster for {observation_product} "
                "records the number of valid observations contributing "
                "at each pixel. The distribution below is restricted to "
                "the submitted AOI and pixels valid in the final product.",
                styles["BodyText"],
            ),
            Image(
                str(observation_chart),
                width=145 * mm,
                height=75 * mm,
            ),
        ]

        observation_rows = [
            ["Valid observations", "Pixels"],
        ]

        for count, pixels in observation_summary["distribution_pixels"].items():
            observation_rows.append([f"{count} scenes", f"{pixels:,}"])

        observation_rows.extend([
            [
                "Product-valid pixels inside AOI",
                f"{observation_summary['product_valid_pixels']:,}",
            ],
            [
                "Count-valid cells outside product mask",
                f"{observation_summary['count_valid_outside_product']:,}",
            ],
        ])

        story += [
            make_table(observation_rows, widths=[90 * mm, 60 * mm]),
            Spacer(1, 4 * mm),
            Paragraph(
                "Observation availability and final product validity are "
                "different measures. Count-valid cells outside the final "
                "product mask are excluded from the distribution.",
                styles["SmallNote"],
            ),
            PageBreak(),
        ]

        section_number += 1

    # Processing methodology, using recorded metadata.
    story.append(
        Paragraph(
            f"{section_number}. Processing methodology",
            styles["Section"],
        )
    )

    retained = masking.get("retained_scl_classes")
    excluded = masking.get("excluded_scl_classes")
    masking_method = masking.get(
        "method",
        processing.get("masking_method", "Not recorded"),
    )

    methodology = (
        f"Products were generated from the recorded Sentinel-2 scenes "
        f"using a {masking_method} masking method. "
    )

    if retained is not None:
        methodology += (
            f"The recorded retained SCL classes were {retained}. "
        )

    if excluded is not None:
        methodology += (
            f"The recorded excluded SCL classes were {excluded}. "
        )

    methodology += (
        f"The recorded temporal composite method was "
        f"{temporal.get('method', processing.get('composite_method', 'Not recorded'))}. "
        f"The completed products included in this report are {product_label}."
    )

    story += [
        Paragraph(methodology, styles["BodyText"]),
        Spacer(1, 4 * mm),
        Paragraph(
            "Index calculations, where applicable, use NDVI = "
            "(NIR - Red) / (NIR + Red) and NDWI = "
            "(Green - NIR) / (Green + NIR).",
            styles["BodyText"],
        ),
        Spacer(1, 5 * mm),
    ]

    section_number += 1

    # Limitations.
    story += [
        Paragraph(
            f"{section_number}. Limitations and interpretation",
            styles["Section"],
        ),
        Paragraph(
            "This report describes the generated raster products and "
            "their pixel statistics. It does not perform land-cover "
            "classification, crop-yield estimation, field-level validation "
            "or hydrological modelling. Index thresholds are not applied "
            "as universal vegetation or water classes. Cloud-cover values "
            "are scene-level metadata and do not represent the exact "
            "cloud-free percentage of the AOI.",
            styles["BodyText"],
        ),
        Spacer(1, 5 * mm),
        Paragraph(
            "End of report. Results should be interpreted alongside "
            "local field observations and other relevant datasets.",
            styles["SmallNote"],
        ),
    ]

    pdf_path = report_dir / "analysis_report.pdf"

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(
            18 * mm,
            12 * mm,
            f"AFROSAT | Request {request_id}",
        )
        canvas.drawRightString(
            192 * mm,
            12 * mm,
            f"Page {doc.page}",
        )
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=20 * mm,
        title="Sentinel-2 Analysis Report",
        author="AFROSAT Earth Observation Platform",
    )

    document.build(
        story,
        onFirstPage=footer,
        onLaterPages=footer,
    )

    report_metadata = {
        "schema_version": "1.0",
        "report_type": "sentinel2_analysis",
        "status": "completed",
        "request_id": request_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "report_path": str(pdf_path.relative_to(request_dir)),
        "report_size_bytes": pdf_path.stat().st_size,
        "products_included": product_names,
        "aoi": {
            "geometry_type": shape(aoi_geometry).geom_type,
            "area_km2_epsg6933": aoi_area_km2,
            "bounds_wgs84": {
                "west": aoi_bounds[0],
                "south": aoi_bounds[1],
                "east": aoi_bounds[2],
                "north": aoi_bounds[3],
            },
        },
        "product_coverage": {
            name: {
                "aoi_pixels": item["aoi_pixels"],
                "valid_pixels": item["statistics"][0]["valid_pixels"],
                "coverage_percent": item["coverage_percent"],
                "valid_area_km2": item["valid_area_km2"],
            }
            for name, item in products.items()
        },
        "observation_count_product": observation_product,
        "observation_count_summary": observation_summary,
        "statistics": {
            name: item["statistics"]
            for name, item in products.items()
        },
    }

    metadata_path = report_dir / "report_metadata.json"
    metadata_path.write_text(
        json.dumps(report_metadata, indent=2),
        encoding="utf-8",
    )

    return pdf_path

if __name__ == "__main__":
    main()