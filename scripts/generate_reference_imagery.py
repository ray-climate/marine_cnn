#!/usr/bin/env python
"""Generate reference RGB and false-colour GeoTIFFs for training scenes."""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from marine_cnn.preprocessing import (
    flatten_composites,
    generate_directory_composites,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export RGB and false-colour composites for training GeoTIFFs.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing *_all_bands.tif files (default: data/raw)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to store the generated composites "
        "(default: <raw-dir>/reference_imagery)",
    )
    parser.add_argument(
        "--glob",
        type=str,
        default="*_all_bands.tif",
        help="Glob used to find source GeoTIFFs (default: *_all_bands.tif)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate composites even if outputs already exist.",
    )
    parser.add_argument(
        "--flatten-dir",
        type=Path,
        default=None,
        help="Copy all RGB/false-colour GeoTIFFs into this folder "
        "(default: <output-dir>/flat).",
    )
    parser.add_argument(
        "--flatten-overwrite",
        action="store_true",
        help="Overwrite existing flattened files (default: skip existing).",
    )
    parser.add_argument(
        "--sync-remote",
        type=str,
        help="Optional rclone destination (e.g. google:marine_cnn/reference_rgb).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print actions for rclone sync without uploading.",
    )
    parser.add_argument(
        "--rgb-bands",
        type=int,
        nargs=3,
        default=(4, 3, 2),
        metavar=("R", "G", "B"),
        help="1-indexed band numbers for the RGB composite (default: 4 3 2).",
    )
    parser.add_argument(
        "--rgb-scale",
        type=float,
        nargs=2,
        default=(0.0, 4000.0),
        metavar=("MIN", "MAX"),
        help="Reflectance range to map to 0-255 for RGB rendering (default: 0 4000).",
    )
    parser.add_argument(
        "--nir-band",
        type=int,
        default=8,
        help="Band number to use as NIR (default: 8).",
    )
    parser.add_argument(
        "--red-band",
        type=int,
        default=4,
        help="Band number to use as red (default: 4).",
    )
    parser.add_argument(
        "--green-band",
        type=int,
        default=3,
        help="Band number to use as green (default: 3).",
    )
    parser.add_argument(
        "--blue-band",
        type=int,
        default=2,
        help="Band number to use as blue (default: 2).",
    )
    parser.add_argument(
        "--false-scale",
        type=float,
        nargs=2,
        default=None,
        metavar=("MIN", "MAX"),
        help="Ratio range to map into 0-255 for false RGB export. "
        "If omitted, automatically stretch each band to its min/max.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    output_dir = args.output_dir or args.raw_dir / "reference_imagery"

    created = generate_directory_composites(
        raw_dir=args.raw_dir,
        output_dir=output_dir,
        glob_pattern=args.glob,
        overwrite=args.overwrite,
        rgb_bands=tuple(args.rgb_bands),
        nir_band=args.nir_band,
        red_band=args.red_band,
        green_band=args.green_band,
        blue_band=args.blue_band,
        false_scale=tuple(args.false_scale) if args.false_scale is not None else None,
        rgb_scale=tuple(args.rgb_scale),
    )

    logging.info("Processed %d scenes", len(created))
    for source, rgb_path, false_path in created:
        logging.info(
            "%s -> RGB: %s | False RGB: %s",
            source.name,
            rgb_path,
            false_path,
        )

    flatten_dir = args.flatten_dir or output_dir / "flat"
    flattened = flatten_composites(
        created,
        target_dir=flatten_dir,
        overwrite=args.flatten_overwrite,
    )
    logging.info("Flattened %d scene outputs into %s", len(flattened), flatten_dir)

    if args.sync_remote:
        sync_to_remote(flatten_dir, args.sync_remote, dry_run=args.dry_run)


def sync_to_remote(local_dir: Path, remote_path: str, dry_run: bool = False) -> None:
    """Upload flattened outputs to a remote using rclone."""
    cmd = ["rclone", "sync", str(local_dir), remote_path, "--progress"]
    if dry_run:
        cmd.append("--dry-run")

    logging.info("Syncing %s -> %s", local_dir, remote_path)
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError("rclone is not installed or not found in PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"rclone sync failed: {exc}") from exc


if __name__ == "__main__":
    main()
