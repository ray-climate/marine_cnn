"""Tests for RGB/false-colour composite generation."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from marine_cnn.preprocessing.composites import (
    flatten_composites,
    generate_directory_composites,
    generate_scene_composites,
)


def _create_sample_scene(path: Path, bands: int = 8) -> None:
    """Create a tiny multi-band GeoTIFF for testing."""
    profile = {
        "driver": "GTiff",
        "height": 4,
        "width": 4,
        "count": bands,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_origin(0, 0, 10, 10),
    }
    with rasterio.open(path, "w", **profile) as dst:
        for band in range(1, bands + 1):
            dst.write(
                np.full((profile["height"], profile["width"]), float(band)),
                band,
            )


def _create_gradient_scene(path: Path, bands: int = 8) -> None:
    """Create a GeoTIFF where each band has a simple gradient for scaling tests."""
    profile = {
        "driver": "GTiff",
        "height": 4,
        "width": 4,
        "count": bands,
        "dtype": "float32",
        "crs": "EPSG:4326",
        "transform": from_origin(0, 0, 10, 10),
    }
    base = np.arange(profile["height"] * profile["width"], dtype=np.float32).reshape(
        profile["height"],
        profile["width"],
    )
    with rasterio.open(path, "w", **profile) as dst:
        for band in range(1, bands + 1):
            dst.write(base + float(band), band)


def test_generate_scene_composites(temp_dir):
    """RGB bands should be copied and false-colour ratios computed."""
    source = temp_dir / "scene_all_bands.tif"
    _create_sample_scene(source)

    rgb_path, false_path = generate_scene_composites(
        image_path=source,
        output_dir=temp_dir / "reference_imagery",
        rgb_scale=(0.0, 8.0),
        false_scale=(0.0, 10.0),
    )

    assert rgb_path.name == "scene_all_bands_reference_rgb.tif"
    assert false_path.name == "scene_all_bands_false_rgb.tif"
    assert rgb_path.exists()
    assert false_path.exists()

    with rasterio.open(rgb_path) as ds:
        rgb = ds.read()
    assert rgb.shape == (3, 4, 4)
    assert rgb.dtype == np.uint8
    # Values are scaled to 0-255 range using GDAL, allow rounding tolerance
    assert np.allclose(rgb[0], 127, atol=1)  # Band 4 midpoint
    assert np.allclose(rgb[1], 95, atol=1)  # Band 3 midpoint (3/8 * 255)
    assert np.allclose(rgb[2], 63, atol=1)  # Band 2 midpoint (2/8 * 255)

    with rasterio.open(false_path) as ds:
        false_rgb = ds.read()
        profile = ds.profile
    assert false_rgb.shape == (3, 4, 4)
    assert false_rgb.dtype == np.uint8
    assert profile.get("compress", "").lower() == "lzw"
    scale = 255.0 / 10.0
    assert np.allclose(false_rgb[0], (8.0 / 3.0) * scale, atol=1)
    assert np.allclose(false_rgb[1], (8.0 / 4.0) * scale, atol=1)
    assert np.allclose(false_rgb[2], (3.0 / 2.0) * scale, atol=1)


def test_flatten_composites(temp_dir):
    """All scene outputs should copy into a flat directory."""
    source = temp_dir / "scene_all_bands.tif"
    _create_sample_scene(source)
    reference_dir = temp_dir / "reference_imagery"
    records = generate_directory_composites(
        raw_dir=temp_dir,
        output_dir=reference_dir,
        glob_pattern="*_all_bands.tif",
        rgb_scale=(0.0, 8.0),
    )

    flattened = flatten_composites(records, target_dir=temp_dir / "flat")

    assert len(flattened) == 1
    rgb_path, false_path = flattened[0]
    assert rgb_path.name == "scene_all_bands_reference_rgb.tif"
    assert false_path.name == "scene_all_bands_false_rgb.tif"
    assert rgb_path.exists()
    assert false_path.exists()


def test_generate_scene_composites_auto_false_scale(temp_dir):
    """False RGB channels should auto-stretch when no scale is provided."""
    source = temp_dir / "gradient_all_bands.tif"
    _create_gradient_scene(source)

    rgb_path, false_path = generate_scene_composites(
        image_path=source,
        output_dir=temp_dir / "reference_imagery",
        rgb_scale=(0.0, 12.0),
    )

    assert rgb_path.exists()
    with rasterio.open(false_path) as ds:
        false_rgb = ds.read()

    with rasterio.open(source) as src:
        nir = src.read(8).astype(np.float32)
        red = src.read(4).astype(np.float32)
        green = src.read(3).astype(np.float32)
        blue = src.read(2).astype(np.float32)

    raw_false = np.stack(
        [
            nir / green,
            nir / red,
            green / blue,
        ],
    )

    for idx in range(3):
        band = raw_false[idx]
        band_min = band.min()
        band_max = band.max()
        expected = ((band - band_min) / (band_max - band_min)) * 255.0
        expected_uint8 = np.rint(expected).astype(np.uint8)
        np.testing.assert_allclose(false_rgb[idx], expected_uint8, atol=1)
