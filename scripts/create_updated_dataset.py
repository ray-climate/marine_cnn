#!/usr/bin/env python
"""Utility to assemble updated image/mask pairs into a dedicated folder."""

import argparse
import csv
import logging
import os
import shutil
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

MaskPair = Tuple[Path, Path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect Sentinel-2 *_all_bands.tif scenes and their PNG masks into "
            "a single folder for downstream processing."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory containing *_all_bands.tif scenes (default: data/raw)",
    )
    parser.add_argument(
        "--mask-dir",
        type=Path,
        default=None,
        help="Directory containing updated mask .png files (default: same as --raw-dir)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/updated_annotations"),
        help="Destination folder for the reorganized dataset.",
    )
    parser.add_argument(
        "--copy-method",
        choices=("hardlink", "copy", "symlink"),
        default="hardlink",
        help="How to materialize files in the output folder (default: hardlink).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing files in the output directory.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args()


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def find_mask_for_image(
    image_path: Path,
    raw_root: Path,
    mask_root: Path,
) -> Path:
    """Locate the corresponding PNG mask for a *_all_bands.tif image."""
    try:
        relative_dir = image_path.relative_to(raw_root).parent
    except ValueError:
        relative_dir = Path()

    mask_search_dir = (mask_root / relative_dir).resolve()
    if not mask_search_dir.exists():
        mask_search_dir = mask_root

    scene_name = image_path.name
    if not scene_name.endswith("_all_bands.tif"):
        raise ValueError(f"Unexpected image name: {scene_name}")
    base_name = scene_name[: -len("_all_bands.tif")]

    candidate_suffixes = [
        "_RGB_mask.png",
        "_mask.png",
        "_RGB.png",
        ".png",
    ]
    for suffix in candidate_suffixes:
        candidate = mask_search_dir / f"{base_name}{suffix}"
        if candidate.exists():
            return candidate

    pattern_matches = sorted(mask_search_dir.glob(f"{base_name}*.png"))
    if not pattern_matches:
        raise FileNotFoundError(f"No PNG mask found for {image_path}")

    mask_like = [p for p in pattern_matches if "mask" in p.stem.lower()]
    if mask_like:
        return mask_like[0]

    if len(pattern_matches) == 1:
        return pattern_matches[0]

    raise FileNotFoundError(
        f"Multiple PNG files match {image_path.name} but none look like a mask: "
        f"{[p.name for p in pattern_matches]}"
    )


def gather_pairs(raw_dir: Path, mask_dir: Path) -> List[MaskPair]:
    """Create a list of (image, mask) pairs."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory {raw_dir} does not exist")
    if not mask_dir.exists():
        raise FileNotFoundError(f"Mask directory {mask_dir} does not exist")

    images = sorted(raw_dir.rglob("*_all_bands.tif"))
    if not images:
        raise FileNotFoundError(f"No *_all_bands.tif files found in {raw_dir}")

    pairs: List[MaskPair] = []
    for image_path in images:
        mask_path = find_mask_for_image(image_path, raw_dir, mask_dir)
        pairs.append((image_path, mask_path))
        logger.debug("Paired %s -> %s", image_path.name, mask_path.name)

    logger.info("Discovered %d image/mask pairs", len(pairs))
    return pairs


def ensure_empty_or_overwrite(path: Path, allow_overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()) and not allow_overwrite:
        raise FileExistsError(
            f"{path} already exists and is not empty. "
            "Use --overwrite to replace its contents."
        )


def materialize_file(
    src: Path,
    dest: Path,
    method: str,
) -> None:
    if dest.exists():
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)

    if method == "hardlink":
        try:
            os.link(src, dest)
            return
        except OSError as exc:
            logger.warning("Hardlink failed for %s -> %s (%s), copying instead", src, dest, exc)
            shutil.copy2(src, dest)
            return

    if method == "symlink":
        os.symlink(src, dest)
        return

    shutil.copy2(src, dest)


def write_manifest(pairs: Iterable[MaskPair], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene_id", "image", "mask"])
        for image_path, mask_path in pairs:
            scene_id = image_path.name.replace("_all_bands.tif", "")
            writer.writerow([scene_id, str(image_path), str(mask_path)])


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)

    raw_dir = args.raw_dir.resolve()
    mask_dir = (args.mask_dir or args.raw_dir).resolve()
    output_dir = args.output_dir
    images_out = output_dir / "images"
    masks_out = output_dir / "masks"
    manifest_path = output_dir / "manifest.csv"

    ensure_empty_or_overwrite(output_dir, args.overwrite)

    pairs = gather_pairs(raw_dir, mask_dir)

    for image_path, mask_path in pairs:
        dest_image = images_out / image_path.name
        dest_mask = masks_out / mask_path.name
        materialize_file(image_path, dest_image, args.copy_method)
        materialize_file(mask_path, dest_mask, args.copy_method)

    write_manifest(pairs, manifest_path)
    logger.info(
        "Finished assembling %d pairs into %s (method=%s)",
        len(pairs),
        output_dir,
        args.copy_method,
    )


if __name__ == "__main__":
    main()
