"""File I/O utilities for GeoTIFF and mask loading."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import rasterio
from PIL import Image


def load_geotiff(
    path: Union[str, Path],
    bands: Optional[List[int]] = None,
) -> np.ndarray:
    """Load a GeoTIFF file and return selected bands.

    Args:
        path: Path to the GeoTIFF file.
        bands: List of 1-indexed band numbers to load. If None, loads all bands.

    Returns:
        Array of shape (C, H, W) where C is the number of bands.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"GeoTIFF not found: {path}")

    with rasterio.open(path) as src:
        if bands is None:
            # Load all bands
            data = src.read()
        else:
            # Load specified bands (rasterio uses 1-indexed bands)
            data = src.read(bands)

    return data.astype(np.float32)


def load_mask(path: Union[str, Path]) -> np.ndarray:
    """Load a binary mask file.

    Args:
        path: Path to the mask file (GeoTIFF, PNG, or other image format).

    Returns:
        Binary mask array of shape (H, W).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Mask not found: {path}")

    suffix = path.suffix.lower()

    if suffix in [".png", ".jpg", ".jpeg"]:
        # Load with PIL for standard image formats
        img = Image.open(path)
        # Convert to grayscale if RGB
        if img.mode == "RGB" or img.mode == "RGBA":
            img = img.convert("L")
        mask = np.array(img)
    else:
        # Load with rasterio for GeoTIFF and other geo formats
        with rasterio.open(path) as src:
            mask = src.read(1)

    # Ensure binary mask
    mask = (mask > 0).astype(np.uint8)
    return mask


def find_image_mask_pairs(
    raw_dir: Union[str, Path],
    image_suffix: str = "_all_bands",
    mask_suffix: str = "_RGB",
    image_ext: str = ".tif",
    mask_ext: str = ".png",
) -> List[Tuple[Path, Path]]:
    """Find matching image and mask file pairs.

    Supports three naming conventions (tried in order):
    1. GEE export style: *_all_bands.tif -> *_RGB_mask.png
    2. Annotation style: *_all_bands.tif -> *_all_bands_false_rgb.png
    3. Simple style: image.tif -> image_mask.tif

    Args:
        raw_dir: Directory containing raw images and masks.
        image_suffix: Suffix identifying image files (e.g., "_all_bands").
        mask_suffix: Suffix identifying mask files (e.g., "_RGB_mask").
        image_ext: Image file extension (e.g., ".tif").
        mask_ext: Mask file extension (e.g., ".png").

    Returns:
        List of (image_path, mask_path) tuples.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    pairs = []

    # Try GEE export naming convention: *_all_bands.tif -> *_RGB_mask.png
    for image_path in sorted(raw_dir.glob(f"*{image_suffix}{image_ext}")):
        # Extract base name (everything before the image suffix)
        base_name = image_path.stem.replace(image_suffix, "")
        mask_name = f"{base_name}{mask_suffix}{mask_ext}"
        mask_path = image_path.parent / mask_name

        if mask_path.exists():
            pairs.append((image_path, mask_path))

    # If no pairs found, try annotation style: *_all_bands.tif -> *_all_bands_false_rgb.png
    if not pairs:
        for image_path in sorted(raw_dir.glob(f"*{image_suffix}{image_ext}")):
            mask_name = f"{image_path.stem}_false_rgb{mask_ext}"
            mask_path = image_path.parent / mask_name
            if mask_path.exists():
                pairs.append((image_path, mask_path))

    # If no pairs found, try simple naming convention: image.tif -> image_mask.tif
    if not pairs:
        for image_path in sorted(raw_dir.glob(f"*{image_ext}")):
            # Skip mask files
            if "_mask" in image_path.stem:
                continue

            # Try _mask suffix with same extension
            mask_name = f"{image_path.stem}_mask{image_path.suffix}"
            mask_path = image_path.parent / mask_name

            if mask_path.exists():
                pairs.append((image_path, mask_path))

    return pairs
