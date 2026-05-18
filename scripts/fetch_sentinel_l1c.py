#!/usr/bin/env python
"""Submit Google Earth Engine exports for Sentinel-2 L1C daily mosaics."""

from __future__ import annotations

import argparse
import sys
import time
from typing import Iterable, List, Sequence, Tuple

import ee

DEFAULT_PROJECT = "rs-ucl"
HV_URL = "https://earthengine-highvolume.googleapis.com"
DEFAULT_BANDS = [
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B9",
    "B11",
    "B12",
    "QA60",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export Sentinel-2 L1C daily mosaics from Google Earth Engine.",
    )
    parser.add_argument("--center-lat", type=float, default=-19.18, help="AOI latitude (default: -19.18)")
    parser.add_argument("--center-lon", type=float, default=-174.87, help="AOI longitude (default: -174.87)")
    parser.add_argument(
        "--width-km",
        type=float,
        default=50.0,
        help="Width/height of the square AOI in km (default: 50 km).",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default="2018-12-01",
        help="Start date (YYYY-MM-DD). Default: 2018-12-01",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default="2024-12-31",
        help="End date (YYYY-MM-DD). Default: 2024-12-31",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="COPERNICUS/S2_HARMONIZED",
        help="Earth Engine ImageCollection ID (default: COPERNICUS/S2_HARMONIZED).",
    )
    parser.add_argument(
        "--gdrive-folder",
        type=str,
        default="GEE_Epi-B_Exports",
        help="Google Drive folder for exports (default: GEE_Epi-B_Exports).",
    )
    parser.add_argument("--resolution-m", type=float, default=10.0, help="Export scale in meters (default: 10).")
    parser.add_argument(
        "--max-pixels",
        type=float,
        default=1e13,
        help="Max pixels allowed per export (default: 1e13).",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=DEFAULT_PROJECT,
        help=f"GEE project ID (default: {DEFAULT_PROJECT}).",
    )
    parser.add_argument(
        "--no-high-volume",
        action="store_true",
        help="Disable the high-volume API endpoint (default: enabled).",
    )
    parser.add_argument(
        "--task-delay",
        type=float,
        default=2.0,
        help="Seconds to sleep between task submissions (default: 2s).",
    )
    parser.add_argument(
        "--bands",
        type=str,
        nargs="+",
        default=DEFAULT_BANDS,
        help="Spectral bands to export (default: Sentinel-2 Level-1C set).",
    )
    parser.add_argument(
        "--cloud-cover",
        type=float,
        default=None,
        help="Optional CLOUDY_PIXEL_PERCENTAGE upper bound.",
    )
    parser.add_argument(
        "--limit-dates",
        type=int,
        default=None,
        help="Debug helper: limit the number of dates exported.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List candidate dates without submitting exports.",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Optional single date (YYYY-MM-DD). Overrides the range/limit logic.",
    )
    return parser.parse_args()


def initialize_earth_engine(project: str | None, use_high_volume: bool) -> None:
    kwargs = {}
    if project:
        kwargs["project"] = project
    if use_high_volume:
        kwargs["opt_url"] = HV_URL

    ee.Initialize(**kwargs)
    print("Google Earth Engine initialized.")


def compute_epsg(lat: float, lon: float) -> str:
    zone = int((lon + 180.0) / 6.0) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return f"EPSG:{epsg}"


def build_aoi(lat: float, lon: float, width_km: float, epsg: str) -> ee.Geometry:
    center = ee.Geometry.Point([lon, lat])
    half_side_m = (width_km * 1000.0) / 2.0
    projected = center.transform(epsg, 1)
    buffered = projected.buffer(half_side_m)
    return buffered.bounds(1, epsg)


def annotate_collection(
    collection: ee.ImageCollection,
    bands: Sequence[str],
    aoi: ee.Geometry,
    start_date: str,
    end_date: str,
    cloud_cover: float | None,
) -> ee.ImageCollection:
    filtered = (
        collection.filterBounds(aoi)
        .filterDate(start_date, end_date)
        .select(bands)
        .sort("system:time_start")
    )
    if cloud_cover is not None:
        filtered = filtered.filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", cloud_cover))

    def _set_date(img):
        date = ee.Date(img.get("system:time_start")).format("YYYY-MM-dd")
        return img.set("date", date)

    return filtered.map(_set_date)


def get_unique_dates(collection: ee.ImageCollection) -> List[str]:
    return collection.aggregate_array("date").distinct().getInfo()


def format_coordinate(value: float, positive_suffix: str, negative_suffix: str) -> str:
    suffix = positive_suffix if value >= 0 else negative_suffix
    return f"{abs(value):.4f}{suffix}"


def enqueue_exports(
    collection: ee.ImageCollection,
    dates: Iterable[str],
    *,
    center_lat: float,
    center_lon: float,
    aoi: ee.Geometry,
    target_crs: str,
    folder: str,
    resolution_m: float,
    max_pixels: float,
    rgb_min: float = 0.0,
    rgb_max: float = 4000.0,
    task_delay: float = 2.0,
    dry_run: bool = False,
) -> None:
    lat_str = format_coordinate(center_lat, "N", "S")
    lon_str = format_coordinate(center_lon, "E", "W")

    for idx, date_str in enumerate(dates, start=1):
        header = f"[{idx}/{len(dates)}] {date_str}"
        print(f"\n{header}")

        if dry_run:
            continue

        try:
            daily = collection.filter(ee.Filter.eq("date", date_str))
            mosaic = daily.mosaic()
            all_bands = mosaic.toUint16().unmask(0)
            rgb_image = mosaic.visualize(bands=["B4", "B3", "B2"], min=rgb_min, max=rgb_max, gamma=1.4)

            prefix = f"s2_l1c_{date_str}_{lat_str}_{lon_str}"

            task_all = ee.batch.Export.image.toDrive(
                image=all_bands,
                description=f"{prefix}_all_bands",
                folder=folder,
                fileNamePrefix=f"{prefix}_all_bands",
                region=aoi,
                scale=resolution_m,
                crs=target_crs,
                maxPixels=max_pixels,
            )
            task_all.start()

            task_rgb = ee.batch.Export.image.toDrive(
                image=rgb_image,
                description=f"{prefix}_RGB",
                folder=folder,
                fileNamePrefix=f"{prefix}_RGB",
                region=aoi,
                scale=resolution_m,
                crs=target_crs,
                maxPixels=max_pixels,
            )
            task_rgb.start()

            print("  ✅ Export tasks submitted.")
            time.sleep(task_delay)
        except Exception as exc:  # noqa: BLE001
            print(f"  ❌ Failed to export {date_str}: {exc}")


def main() -> None:
    args = parse_args()

    try:
        initialize_earth_engine(project=args.project, use_high_volume=not args.no_high_volume)
    except ee.EEException as exc:
        print(f"Failed to initialize Earth Engine: {exc}")
        sys.exit(1)

    epsg = compute_epsg(args.center_lat, args.center_lon)
    print(f"AOI projection: {epsg}")
    aoi = build_aoi(args.center_lat, args.center_lon, args.width_km, epsg)

    collection = annotate_collection(
        ee.ImageCollection(args.collection),
        args.bands,
        aoi,
        args.start_date,
        args.end_date,
        args.cloud_cover,
    )

    dates = get_unique_dates(collection)

    if args.date:
        if args.date in dates:
            dates = [args.date]
        else:
            print(
                f"Requested date {args.date} is outside the available imagery range.",
            )
            return
    if not dates:
        print("No imagery found for the requested parameters.")
        return

    if args.limit_dates is not None:
        dates = dates[: args.limit_dates]

    print(f"Found {len(dates)} unique day(s) with Sentinel-2 coverage.")
    if args.dry_run:
        for date in dates:
            print(f"  - {date}")
        return

    enqueue_exports(
        collection,
        dates,
        center_lat=args.center_lat,
        center_lon=args.center_lon,
        aoi=aoi,
        target_crs=epsg,
        folder=args.gdrive_folder,
        resolution_m=args.resolution_m,
        max_pixels=args.max_pixels,
        task_delay=args.task_delay,
    )

    print("\nAll export tasks have been submitted.")
    print("Monitor progress at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
