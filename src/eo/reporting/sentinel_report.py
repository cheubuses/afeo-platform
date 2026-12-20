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


def raster_statistics(path: Path) -> list[dict]:
    """Calculate statistics from actual valid COG pixels."""
    results = []

    with rasterio.open(path) as src:
        for band in range(1, src.count + 1):
            values = src.read(band, masked=True).compressed()

            if values.size == 0:
                raise ValueError(f"No valid pixels in {path}, band {band}")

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


def create_histogram(raster_path: Path, output_path: Path, title: str):
    with rasterio.open(raster_path) as src:
        values = src.read(1, masked=True).compressed()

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

    fx, fy = footprint.exterior.xy
    ax.fill(fx, fy, color="#dce8f2", alpha=0.8, label="Raster footprint")
    ax.plot(fx, fy, color="#4477aa", linewidth=1)

    axx, ayy = aoi.exterior.xy
    ax.fill(axx, ayy, facecolor="none", edgecolor="red",
            linewidth=2, label="Requested AOI")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Study area and raster footprint")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    ax.set_aspect("equal", adjustable="datalim")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def create_observation_chart(count_path: Path, product_path: Path,
                             output_path: Path) -> dict:
    """Summarise observation counts only where the product is valid."""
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

    with rasterio.open(count_path) as count_ds:
        counts = count_ds.read(1)

    if counts.shape != product_valid.shape:
        raise ValueError("Observation-count raster dimensions do not match product.")

    valid_counts = counts[product_valid]
    distribution = {
        str(n): int(np.count_nonzero(valid_counts == n))
        for n in (1, 2, 3)
    }

    outside_product = int(
        np.count_nonzero((count_ds_mask(count_path)) & ~product_valid)
    )

    fig, ax = plt.subplots(figsize=(7, 3.4))
    labels = ["1 scene", "2 scenes", "3 scenes"]
    values = [distribution["1"], distribution["2"], distribution["3"]]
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

    products = {}
    for name in ("NDVI", "NDWI", "RGB"):
        record = request.get("products", {}).get(name)
        if not record or record.get("status") != "completed":
            continue

        product_path = request_dir / record["product_path"]
        metadata_path = request_dir / record["metadata_path"]
        preview_path = request_dir / record["preview_path"]

        for required in (product_path, metadata_path, preview_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing report input: {required}")

        products[name] = {
            "record": record,
            "path": product_path,
            "metadata": read_json(metadata_path),
            "preview": preview_path,
            "statistics": raster_statistics(product_path),
        }

    if not {"NDVI", "NDWI", "RGB"}.issubset(products):
        raise ValueError("This first report version requires NDVI, NDWI and RGB.")

    reference = products["NDVI"]["metadata"]
    input_data = reference["input"]
    source = reference["source"]
    spatial = reference["spatial"]
    masking = reference["masking"]
    temporal = reference["temporal_composite"]

    aoi_map = figures_dir / "study_area.png"
    create_aoi_map(reference, aoi_map)

    for name in ("NDVI", "NDWI"):
        chart_path = figures_dir / f"{name.lower()}_histogram.png"
        create_histogram(
            products[name]["path"], chart_path,
            f"{name} pixel-value distribution",
        )
        products[name]["histogram"] = chart_path

    count_path = request_dir / products["NDVI"]["record"]["valid_count_path"]
    observation_chart = figures_dir / "observation_counts.png"
    observation_summary = create_observation_chart(
        count_path,
        products["NDVI"]["path"],
        observation_chart,
    )

    styles = make_styles()
    story = []

    request_id = request.get("request_id", "Unknown")
    start = request.get("start_date", "Unknown")
    end = request.get("end_date", "Unknown")

    story += [
        Spacer(1, 28 * mm),
        Paragraph("SENTINEL-2", styles["ReportTitle"]),
        Paragraph("Earth Observation Analysis Report", styles["Title"]),
        Spacer(1, 8 * mm),
        Paragraph(f"<b>Reporting period:</b> {start} to {end}",
                  styles["BodyText"]),
        Paragraph(f"<b>Request ID:</b> {request_id}", styles["BodyText"]),
        Paragraph("<b>Products:</b> RGB, NDVI and NDWI", styles["BodyText"]),
        Spacer(1, 12 * mm),
        Image(str(aoi_map), width=155 * mm, height=112 * mm),
        Spacer(1, 5 * mm),
        Paragraph(
            "This report summarises the completed Sentinel-2 processing "
            "request using the generated cloud-optimised GeoTIFF products "
            "and their associated metadata.",
            styles["BodyText"],
        ),
        PageBreak(),
    ]

    story += [
        Paragraph("1. Executive summary", styles["Section"]),
        Paragraph(
            f"The request processed {len(source['scenes'])} Sentinel-2 "
            f"scenes using a {temporal['method']} temporal composite. "
            f"The three requested products completed successfully.",
            styles["BodyText"],
        ),
        Spacer(1, 4 * mm),
        make_table([
            ["Parameter", "Recorded value"],
            ["Acquisition period", f"{start} to {end}"],
            ["Scenes selected", str(len(source["scenes"]))],
            ["Cloud-cover filter", f"{input_data['cloud_cover_threshold']}%"],
            ["Composite method", temporal["method"]],
            ["Coordinate reference system", spatial["crs"]],
            ["Pixel size", "10 m"],
            ["Raster dimensions", f"{spatial['width']} × {spatial['height']}"],
            ["Processing mode", "Spatially tiled"],
            ["Tiles per product", str(products["NDVI"]["metadata"]["processing"]["tile_count"])],
        ], widths=[65 * mm, 105 * mm]),
        Spacer(1, 5 * mm),
        Paragraph("2. Study area", styles["Section"]),
        Image(str(aoi_map), width=145 * mm, height=112 * mm),
        Paragraph(
            "The red outline represents the requested AOI. The shaded "
            "polygon represents the raster footprint. The raster footprint "
            "is larger than the requested AOI; raster-grid coverage should "
            "not be interpreted as AOI coverage.",
            styles["SmallNote"],
        ),
        PageBreak(),
    ]

    story.append(Paragraph("3. Satellite acquisitions", styles["Section"]))
    scene_rows = [["Scene ID", "Platform", "Acquisition date", "Cloud cover"]]

    for scene in source["scenes"]:
        scene_rows.append([
            scene["scene_id"],
            scene.get("platform", "Not recorded"),
            scene["acquisition_datetime"][:10],
            f"{scene['cloud_cover_percent']:.3f}%",
        ])

    story += [
        make_table(scene_rows, widths=[77 * mm, 25 * mm, 34 * mm, 25 * mm]),
        Spacer(1, 5 * mm),
        Paragraph("4. RGB true-colour composite", styles["Section"]),
        Image(str(products["RGB"]["preview"]), width=150 * mm, height=105 * mm),
        Paragraph(
            "The true-colour composite displays Sentinel-2 red, green and "
            "blue channels. It provides visual context for the study area. "
            "Visual appearance alone is not a quantitative land-cover "
            "classification.",
            styles["BodyText"],
        ),
        PageBreak(),
    ]

    for number, name, description in (
        (5, "NDVI", "Normalized Difference Vegetation Index"),
        (6, "NDWI", "McFeeters Normalized Difference Water Index"),
    ):
        item = products[name]
        stats = item["statistics"][0]
        valid = stats["valid_pixels"]
        total = spatial["width"] * spatial["height"]
        with rasterio.open(item["path"]) as raster:
            pixel_area_m2 = abs(
        raster.transform.a * raster.transform.e
        - raster.transform.b * raster.transform.d
    )
            valid_area = valid * pixel_area_m2 / 1_000_000
        coverage = 100 * valid / total

        story += [
            Paragraph(f"{number}. {description} ({name})", styles["Section"]),
            Image(str(item["preview"]), width=150 * mm, height=105 * mm),
            Paragraph("Pixel-value distribution", styles["Subsection"]),
            Image(str(item["histogram"]), width=150 * mm, height=70 * mm),
            make_table([
                ["Statistic", "Value"],
                ["Minimum", f"{stats['minimum']:.6f}"],
                ["Maximum", f"{stats['maximum']:.6f}"],
                ["Mean", f"{stats['mean']:.6f}"],
                ["Median", f"{stats['median']:.6f}"],
                ["Standard deviation", f"{stats['std']:.6f}"],
                ["Valid pixels", f"{valid:,}"],
                ["Valid share of raster grid", f"{coverage:.2f}%"],
                ["Mapped valid pixel area", f"{valid_area:.2f} km²"],
            ], widths=[75 * mm, 65 * mm]),
        ]

        if name == "NDVI":
            interpretation = (
                "NDVI represents the contrast between near-infrared and red "
                "surface reflectance. Positive and higher values commonly "
                "indicate stronger vegetation signal, while lower or "
                "negative values can occur over bare surfaces, water, "
                "cloud/shadow residuals or other non-vegetated features. "
                "The index alone does not establish crop type, yield or "
                "plant health."
            )
        else:
            interpretation = (
                "This product uses the McFeeters formulation "
                "(Green - NIR) / (Green + NIR). Positive values can indicate "
                "water-related spectral responses, but interpretation "
                "depends on local surface conditions. A negative mean does "
                "not establish that the area contains no water."
            )

        story += [
            Spacer(1, 3 * mm),
            Paragraph("Interpretation", styles["Subsection"]),
            Paragraph(interpretation, styles["BodyText"]),
            Paragraph(
                "Area is calculated from valid 10 m × 10 m raster pixels. "
                "It is mapped valid raster area, not a measurement of the "
                "AOI's total area.",
                styles["SmallNote"],
            ),
            PageBreak(),
        ]

    story += [
        Paragraph("7. Observation availability and data quality",
                  styles["Section"]),
        Paragraph(
            "The observation-count raster records the number of SCL-valid "
            "spectral observations contributing at each pixel. The "
            "distribution below is restricted to pixels valid in the "
            "final NDVI product.",
            styles["BodyText"],
        ),
        Image(str(observation_chart), width=145 * mm, height=75 * mm),
        make_table([
            ["Valid observations", "Pixels"],
            ["1 scene", f"{observation_summary['distribution_pixels']['1']:,}"],
            ["2 scenes", f"{observation_summary['distribution_pixels']['2']:,}"],
            ["3 scenes", f"{observation_summary['distribution_pixels']['3']:,}"],
            ["Product-valid pixels",
             f"{observation_summary['product_valid_pixels']:,}"],
            ["Count-valid cells outside product mask",
             f"{observation_summary['count_valid_outside_product']:,}"],
        ], widths=[90 * mm, 60 * mm]),
        Spacer(1, 4 * mm),
        Paragraph(
            "The count raster contains some valid cells outside the final "
            "product mask. These cells are excluded from the distribution "
            "above. Observation availability and final index validity are "
            "different measures.",
            styles["SmallNote"],
        ),
        Paragraph("8. Processing methodology", styles["Section"]),
        Paragraph(
            "Sentinel-2 Level-2A surface-reflectance scenes were selected "
            "from the recorded STAC collection using the requested date "
            "range and cloud-cover filter. Scene observations were masked "
            "using the Scene Classification Layer before temporal "
            "compositing. SCL classes 4, 5 and 6 were retained; classes "
            "0, 1, 2, 3, 7, 8, 9, 10 and 11 were excluded.",
            styles["BodyText"],
        ),
        Spacer(1, 3 * mm),
        Paragraph(
            "The NDVI calculation is (NIR - Red) / (NIR + Red). "
            "The NDWI calculation is (Green - NIR) / (Green + NIR). "
            "The temporal composite method was median.",
            styles["BodyText"],
        ),
        Paragraph("9. Limitations and interpretation", styles["Section"]),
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
        canvas.drawString(18 * mm, 12 * mm, f"AFROSAT | Request {request_id}")
        canvas.drawRightString(192 * mm, 12 * mm, f"Page {doc.page}")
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
    document.build(story, onFirstPage=footer, onLaterPages=footer)

    report_metadata = {
        "schema_version": "1.0",
        "report_type": "sentinel2_analysis",
        "status": "completed",
        "request_id": request_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "report_path": str(pdf_path.relative_to(request_dir)),
        "report_size_bytes": pdf_path.stat().st_size,
        "products_included": list(products),
        "observation_count_summary": observation_summary,
        "statistics": {
            name: item["statistics"] for name, item in products.items()
        },
    }

    metadata_path = report_dir / "report_metadata.json"
    metadata_path.write_text(
        json.dumps(report_metadata, indent=2),
        encoding="utf-8",
    )

    return pdf_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate a Sentinel-2 analysis PDF."
    )
    parser.add_argument("request_dir", type=Path)
    args = parser.parse_args()

    output = generate_report(args.request_dir)
    print(f"REPORT CREATED: {output}")
    print(f"SIZE: {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
