"""Utilities for exporting reference RGB and false-colour composites."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import numpy as np
import rasterio
from osgeo import gdal

logger = logging.getLogger(__name__)


def _ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _write_geotiff(
    path: Path,
    data: np.ndarray,
    profile: dict,
    *,
    compress: str | None = "LZW",
) -> None:
    """Write a multi-band GeoTIFF using metadata copied from the source."""
    export_profile = profile.copy()
    export_profile.update(
        count=int(data.shape[0]),
        dtype=str(data.dtype),
        nodata=None,
    )
    if compress:
        export_profile["compress"] = compress
    with rasterio.open(path, "w", **export_profile) as dst:
        dst.write(data)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray, eps: float) -> np.ndarray:
    """Divide two arrays while avoiding division by zero."""
    denom = np.where(np.abs(denominator) < eps, eps, denominator)
    return numerator / denom


def generate_scene_composites(
    image_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    rgb_bands: Sequence[int] = (4, 3, 2),
    rgb_scale: Tuple[float, float] = (0.0, 4000.0),
    nir_band: int = 8,
    red_band: int = 4,
    green_band: int = 3,
    blue_band: int = 2,
    false_scale: Tuple[float, float] | None = None,
    overwrite: bool = False,
    eps: float = 1e-6,
) -> Tuple[Path, Path]:
    """Generate RGB and false-color composites for a single scene.

    Args:
        image_path: Path to the *_all_bands GeoTIFF.
        output_dir: Directory where composite files will be created.
        rgb_bands: 1-indexed band numbers for the reference RGB composite.
        rgb_scale: (min, max) reflectance range mapped to 0-255 output.
        nir_band: Band index for the NIR channel.
        red_band: Band index for the red channel.
        green_band: Band index for the green channel.
        blue_band: Band index for the blue channel.
        false_scale: Optional (min, max) ratio range for 0-255 false RGB. If not
            provided, each channel is stretched to its own min/max, matching how
            viewers auto-scale floating outputs.
        overwrite: If False, skip scenes that already have both outputs.
        eps: Small constant for safe division.

    Returns:
        Tuple of (rgb_path, false_rgb_path).
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"GeoTIFF not found: {image_path}")

    output_dir = Path(output_dir)
    _ensure_directory(output_dir)
    base_name = image_path.stem
    rgb_output_path = output_dir / f"{base_name}_reference_rgb.tif"
    false_output_path = output_dir / f"{base_name}_false_rgb.tif"

    if (
        not overwrite
        and rgb_output_path.exists()
        and false_output_path.exists()
    ):
        logger.info("Skipping %s (outputs already exist)", image_path.name)
        return rgb_output_path, false_output_path

    _render_truecolor_rgb(image_path, rgb_output_path, rgb_bands, rgb_scale)

    with rasterio.open(image_path) as src:
        profile = src.profile
        band_sequence = list(rgb_bands) + [nir_band, red_band, green_band, blue_band]
        band_indices = list(dict.fromkeys(band_sequence))  # preserve order

        max_band = max(band_indices)
        if max_band > src.count:
            raise ValueError(
                f"{image_path.name} has only {src.count} bands, "
                f"but band {max_band} was requested.",
            )

        band_stack = src.read(band_indices).astype(np.float32)
        band_lookup = {band: band_stack[idx] for idx, band in enumerate(band_indices)}

        nir = band_lookup[nir_band]
        red = band_lookup[red_band]
        green = band_lookup[green_band]
        blue = band_lookup[blue_band]

        false_rgb = np.stack(
            [
                _safe_divide(nir, green, eps),  # NIR / Green
                _safe_divide(nir, red, eps),  # NIR / Red
                _safe_divide(green, blue, eps),  # Green / Blue
            ],
            axis=0,
        ).astype(np.float32)

        false_rgb = _scale_false_rgb(false_rgb, false_scale)

    _write_geotiff(false_output_path, false_rgb, profile)

    logger.info(
        "Generated composites for %s -> %s, %s",
        image_path.name,
        rgb_output_path,
        false_output_path,
    )

    return rgb_output_path, false_output_path


def generate_directory_composites(
    raw_dir: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    glob_pattern: str = "*_all_bands.tif",
    overwrite: bool = False,
    **kwargs,
) -> list[tuple[Path, Path, Path]]:
    """Generate composites for every matching GeoTIFF under ``raw_dir``."""
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")

    output_dir = Path(output_dir)
    _ensure_directory(output_dir)

    created: list[tuple[Path, Path, Path]] = []
    for image_path in sorted(raw_dir.glob(glob_pattern)):
        rgb_path, false_path = generate_scene_composites(
            image_path=image_path,
            output_dir=output_dir,
            overwrite=overwrite,
            **kwargs,
        )
        created.append((image_path, rgb_path, false_path))

    if not created:
        logger.warning("No GeoTIFFs matching %s were found in %s", glob_pattern, raw_dir)

    return created


def flatten_composites(
    records: List[Tuple[Path, Path, Path]],
    target_dir: Union[str, Path],
    *,
    overwrite: bool = False,
) -> List[Tuple[Path, Path]]:
    """Copy all RGB/false-colour outputs into a single flat directory.

    Args:
        records: Output of :func:`generate_directory_composites`.
        target_dir: Directory where flattened files will be stored.
        overwrite: If False, keep existing files.

    Returns:
        List of (rgb_path, false_rgb_path) in ``target_dir``.
    """
    target_dir = Path(target_dir)
    _ensure_directory(target_dir)

    flattened: List[Tuple[Path, Path]] = []
    for source, rgb_path, false_path in records:
        if not rgb_path.exists() or not false_path.exists():
            logger.warning("Skipping %s because composite files are missing", source)
            continue

        base_name = Path(source).stem
        dest_rgb = target_dir / f"{base_name}_reference_rgb.tif"
        dest_false = target_dir / f"{base_name}_false_rgb.tif"

        if overwrite or not dest_rgb.exists():
            shutil.copy2(rgb_path, dest_rgb)
        if overwrite or not dest_false.exists():
            shutil.copy2(false_path, dest_false)

        flattened.append((dest_rgb, dest_false))

    return flattened


def _render_truecolor_rgb(
    image_path: Path,
    output_path: Path,
    rgb_bands: Sequence[int],
    rgb_scale: Tuple[float, float],
) -> None:
    """Render a true-colour RGB GeoTIFF using GDAL for realistic scaling."""
    lo, hi = rgb_scale
    if hi <= lo:
        raise ValueError("rgb_scale upper bound must be greater than lower bound")

    scale = [float(lo), float(hi), 0.0, 255.0]
    options = gdal.TranslateOptions(
        format="GTiff",
        bandList=[int(b) for b in rgb_bands],
        outputType=gdal.GDT_Byte,
        scaleParams=[scale] * len(rgb_bands),
    )
    translated = gdal.Translate(str(output_path), str(image_path), options=options)
    if translated is None:
        raise RuntimeError(f"GDAL translate failed for {image_path}")
    translated = None


def _scale_false_rgb(
    false_rgb: np.ndarray,
    false_scale: Tuple[float, float] | None,
) -> np.ndarray:
    """Scale false-colour ratios into uint8 for consistent display."""
    if false_scale is not None:
        lo_false, hi_false = false_scale
        if hi_false <= lo_false:
            raise ValueError("false_scale upper bound must be greater than lower bound")
        scale = (false_rgb - lo_false) / (hi_false - lo_false)
        scale = np.clip(scale, 0.0, 1.0)
        return (scale * 255.0).round().astype(np.uint8)

    scaled = np.zeros_like(false_rgb, dtype=np.uint8)
    for idx in range(false_rgb.shape[0]):
        band = false_rgb[idx]
        finite_mask = np.isfinite(band)
        if not np.any(finite_mask):
            continue
        band_min = float(np.min(band[finite_mask]))
        band_max = float(np.max(band[finite_mask]))
        if band_max <= band_min:
            continue
        norm = (band - band_min) / (band_max - band_min)
        norm = np.clip(norm, 0.0, 1.0)
        scaled[idx] = (norm * 255.0).round().astype(np.uint8)

    return scaled
