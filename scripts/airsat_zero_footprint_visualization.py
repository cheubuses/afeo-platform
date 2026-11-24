import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry import mapping, shape


SOURCE = Path("data/airsat05_sample.tiff")

FOOTPRINT_FILE = Path(
    "outputs/imagery/airsat/AS05_006596/2026-10-28/"
    "metadata/footprint.geojson"
)

OUTPUT_IMAGE = Path(
    "reports/airsat_zero_pixels_vendor_footprint_visualization.png"
)

OUTPUT_COUNTS = Path(
    "reports/airsat_zero_pixels_vendor_footprint_counts.json"
)

DISPLAY_MAX_DIMENSION = 2500
COUNT_WINDOW_ROWS = 512


def load_vendor_footprint(path):
    data = json.loads(path.read_text())

    if data["type"] == "FeatureCollection":
        features = data["features"]
    elif data["type"] == "Feature":
        features = [data]
    else:
        raise ValueError("Expected a GeoJSON FeatureCollection or Feature.")

    for feature in features:
        properties = feature.get("properties", {})

        if properties.get("geometry_role") == "vendor_scene_footprint":
            geom = shape(feature["geometry"])

            if not geom.is_valid:
                raise ValueError("Vendor footprint geometry is invalid.")

            return geom, properties

    raise ValueError(
        "Could not find geometry_role='vendor_scene_footprint'."
    )


def calculate_exact_counts(dataset, footprint):
    counts = {
        "total_pixels": 0,
        "zero_pixels": 0,
        "nonzero_pixels": 0,
        "zero_inside_vendor_footprint": 0,
        "zero_outside_vendor_footprint": 0,
        "nonzero_inside_vendor_footprint": 0,
        "nonzero_outside_vendor_footprint": 0,
    }

    height = dataset.height
    width = dataset.width
    nodata = dataset.nodata

    for row in range(0, height, COUNT_WINDOW_ROWS):
        rows = min(COUNT_WINDOW_ROWS, height - row)
        window = Window(0, row, width, rows)

        values = dataset.read(1, window=window)

        inside = geometry_mask(
            [mapping(footprint)],
            out_shape=values.shape,
            transform=dataset.window_transform(window),
            invert=True,
            all_touched=False,
        )

        valid = np.ones(values.shape, dtype=bool)

        if nodata is not None:
            if np.isnan(nodata):
                valid &= ~np.isnan(values)
            else:
                valid &= values != nodata

        zero = (values == 0) & valid
        nonzero = (values != 0) & valid

        counts["total_pixels"] += int(valid.sum())
        counts["zero_pixels"] += int(zero.sum())
        counts["nonzero_pixels"] += int(nonzero.sum())

        counts["zero_inside_vendor_footprint"] += int(
            (zero & inside).sum()
        )
        counts["zero_outside_vendor_footprint"] += int(
            (zero & ~inside).sum()
        )
        counts["nonzero_inside_vendor_footprint"] += int(
            (nonzero & inside).sum()
        )
        counts["nonzero_outside_vendor_footprint"] += int(
            (nonzero & ~inside).sum()
        )

    return counts


def draw_footprint_boundary(ax, footprint):
    polygons = (
        [footprint]
        if footprint.geom_type == "Polygon"
        else list(footprint.geoms)
    )

    for polygon in polygons:
        x, y = polygon.exterior.xy
        ax.plot(x, y, color="yellow", linewidth=1.1)


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    if not FOOTPRINT_FILE.exists():
        raise FileNotFoundError(FOOTPRINT_FILE)

    footprint, footprint_properties = load_vendor_footprint(
        FOOTPRINT_FILE
    )

    print("===== VENDOR FOOTPRINT =====")
    print("Source:", FOOTPRINT_FILE)
    print("Properties:", footprint_properties)
    print("Bounds:", footprint.bounds)

    with rasterio.open(SOURCE) as dataset:
        print("\n===== SOURCE RASTER =====")
        print("Dimensions:", dataset.width, "x", dataset.height)
        print("CRS:", dataset.crs)
        print("NoData:", dataset.nodata)

        if dataset.crs is None:
            raise ValueError("Source raster has no CRS.")

        if dataset.crs.to_epsg() != 4326:
            raise ValueError(
                "This diagnostic expects the source raster and "
                "vendor footprint to use EPSG:4326."
            )

        print("\nCalculating exact full-resolution pixel counts...")
        counts = calculate_exact_counts(dataset, footprint)

        total = counts["total_pixels"]

        counts["raster_width"] = dataset.width
        counts["raster_height"] = dataset.height
        counts["raster_crs"] = str(dataset.crs)
        counts["raster_nodata"] = dataset.nodata
        counts["vendor_footprint_file"] = str(FOOTPRINT_FILE)
        counts["vendor_footprint_pixel_rule"] = (
            "Pixel centre inside vendor polygon; all_touched=False"
        )

        if total:
            for key in (
                "zero_pixels",
                "nonzero_pixels",
                "zero_inside_vendor_footprint",
                "zero_outside_vendor_footprint",
                "nonzero_inside_vendor_footprint",
                "nonzero_outside_vendor_footprint",
            ):
                counts[f"{key}_percent_of_total"] = round(
                    counts[key] / total * 100, 5
                )

        OUTPUT_COUNTS.write_text(
            json.dumps(counts, indent=2)
        )

        print("\n===== EXACT PIXEL COUNTS =====")
        for key, value in counts.items():
            print(f"{key}: {value}")

        # Read a reduced-resolution copy for visualization only.
        scale = min(
            1.0,
            DISPLAY_MAX_DIMENSION / max(
                dataset.width, dataset.height
            ),
        )

        display_width = max(1, round(dataset.width * scale))
        display_height = max(1, round(dataset.height * scale))

        display = dataset.read(
            1,
            out_shape=(display_height, display_width),
            resampling=rasterio.enums.Resampling.nearest,
        )

        display_transform = dataset.transform * Affine.scale(
            dataset.width / display_width,
            dataset.height / display_height,
        )

        footprint_mask = rasterize(
            [(mapping(footprint), 1)],
            out_shape=(display_height, display_width),
            transform=display_transform,
            fill=0,
            all_touched=False,
            dtype="uint8",
        ).astype(bool)

        display_zero = display == 0
        zero_inside = display_zero & footprint_mask
        zero_outside = display_zero & ~footprint_mask
        nonzero_inside = ~display_zero & footprint_mask
        nonzero_outside = ~display_zero & ~footprint_mask

        # Four categories:
        # 0 = nonzero outside
        # 1 = nonzero inside
        # 2 = zero outside
        # 3 = zero inside
        classes = np.zeros(display.shape, dtype=np.uint8)
        classes[nonzero_inside] = 1
        classes[zero_outside] = 2
        classes[zero_inside] = 3

        bounds = dataset.bounds
        extent = (
            bounds.left,
            bounds.right,
            bounds.bottom,
            bounds.top,
        )

        positive_values = display[display > 0]

        if positive_values.size:
            vmin, vmax = np.percentile(
                positive_values, [2, 98]
            )
        else:
            vmin, vmax = 0, 1

        if vmin == vmax:
            vmax = vmin + 1

        # Two-panel visualization.
        fig, axes = plt.subplots(
            1, 2, figsize=(17, 10), constrained_layout=True
        )

        # Panel 1: grayscale SAR with separate zero overlays.
        ax = axes[0]

        ax.imshow(
            display,
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
            extent=extent,
            origin="upper",
            interpolation="nearest",
        )

        overlay = np.zeros(
            (display_height, display_width, 4),
            dtype=np.float32,
        )

        # Red: zero pixels inside vendor footprint.
        overlay[zero_inside] = [0.9, 0.05, 0.05, 0.85]

        # Orange: zero pixels outside vendor footprint.
        overlay[zero_outside] = [1.0, 0.55, 0.0, 0.75]

        ax.imshow(
            overlay,
            extent=extent,
            origin="upper",
            interpolation="nearest",
        )

        draw_footprint_boundary(ax, footprint)

        ax.set_title(
            "Zero-valued pixels over SAR image\n"
            "Red: inside footprint | Orange: outside footprint"
        )

        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        ax.legend(
            handles=[
                Patch(
                    facecolor="#e60d0d",
                    label="Zero inside vendor footprint",
                ),
                Patch(
                    facecolor="#ff8c00",
                    label="Zero outside vendor footprint",
                ),
                Patch(
                    facecolor="yellow",
                    label="Vendor footprint boundary",
                ),
            ],
            loc="lower right",
            fontsize=8,
        )

        # Panel 2: four-class spatial distribution.
        ax = axes[1]

        colors = [
            "#d9d9d9",
            "#238b45",
            "#ff9900",
            "#d7191c",
        ]

        labels = [
            "Nonzero outside footprint",
            "Nonzero inside footprint",
            "Zero outside footprint",
            "Zero inside footprint",
        ]

        cmap = ListedColormap(colors)
        norm = BoundaryNorm(
            np.arange(-0.5, 4.5, 1),
            cmap.N,
        )

        ax.imshow(
            classes,
            cmap=cmap,
            norm=norm,
            extent=extent,
            origin="upper",
            interpolation="nearest",
        )

        draw_footprint_boundary(ax, footprint)

        ax.set_title(
            "Four-class zero/nonzero pixel distribution"
        )
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

        ax.legend(
            handles=[
                Patch(facecolor=colors[i], label=labels[i])
                for i in range(4)
            ] + [
                Patch(
                    facecolor="yellow",
                    label="Vendor footprint boundary",
                )
            ],
            loc="lower right",
            fontsize=8,
        )

        fig.suptitle(
            "AIRSAT-05: Zero Pixels vs Vendor Scene Footprint\n"
            "Display is downsampled; counts are calculated "
            "at original raster resolution",
            fontsize=14,
        )

        OUTPUT_IMAGE.parent.mkdir(
            parents=True, exist_ok=True
        )

        fig.savefig(
            OUTPUT_IMAGE,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(fig)

    print("\n===== OUTPUT FILES =====")
    print("Visualization:", OUTPUT_IMAGE)
    print("Exact counts:", OUTPUT_COUNTS)


if __name__ == "__main__":
    main()
