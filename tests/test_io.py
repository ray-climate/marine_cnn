"""Tests for I/O utilities."""

import numpy as np
import pytest
from PIL import Image

from marine_cnn.preprocessing.io import find_image_mask_pairs, load_geotiff, load_mask


class TestLoadMask:
    """Test mask loading."""

    def test_load_png_mask(self, temp_dir):
        """Test loading PNG mask."""
        # Create a simple PNG mask
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:40, 20:40] = 255
        img = Image.fromarray(mask)
        mask_path = temp_dir / "mask.png"
        img.save(mask_path)

        loaded = load_mask(mask_path)

        assert loaded.shape == (64, 64)
        assert loaded.dtype == np.uint8
        assert loaded[30, 30] == 1  # Positive region
        assert loaded[0, 0] == 0  # Negative region

    def test_load_rgb_mask_converts_to_binary(self, temp_dir):
        """Test that RGB masks are converted to binary."""
        # Create an RGB mask
        mask = np.zeros((64, 64, 3), dtype=np.uint8)
        mask[20:40, 20:40] = [255, 0, 0]  # Red region
        img = Image.fromarray(mask)
        mask_path = temp_dir / "rgb_mask.png"
        img.save(mask_path)

        loaded = load_mask(mask_path)

        assert loaded.shape == (64, 64)
        assert loaded.max() == 1
        assert loaded.min() == 0

    def test_load_mask_file_not_found(self, temp_dir):
        """Test error on nonexistent mask file."""
        with pytest.raises(FileNotFoundError):
            load_mask(temp_dir / "nonexistent.png")

    def test_load_mask_binary_values(self, temp_dir):
        """Test that mask is always binary (0 or 1)."""
        # Create mask with arbitrary values
        mask = np.array([[0, 50, 100, 200]], dtype=np.uint8)
        img = Image.fromarray(mask)
        mask_path = temp_dir / "varied_mask.png"
        img.save(mask_path)

        loaded = load_mask(mask_path)

        assert set(np.unique(loaded)).issubset({0, 1})


class TestFindImageMaskPairs:
    """Test image-mask pair discovery."""

    def test_find_pairs_gee_convention(self, temp_dir):
        """Test finding pairs with GEE naming convention."""
        # Create image files
        for name in ["site_A", "site_B"]:
            (temp_dir / f"{name}_all_bands.tif").touch()
            (temp_dir / f"{name}_RGB_mask.png").touch()

        pairs = find_image_mask_pairs(
            temp_dir,
            image_suffix="_all_bands",
            mask_suffix="_RGB_mask",
            image_ext=".tif",
            mask_ext=".png",
        )

        assert len(pairs) == 2
        # Check that pairs are matched correctly
        pair_names = {p[0].stem.replace("_all_bands", "") for p in pairs}
        assert pair_names == {"site_A", "site_B"}

    def test_find_pairs_simple_convention(self, temp_dir):
        """Test finding pairs with simple naming convention."""
        # Create image and mask files with simple naming
        (temp_dir / "image1.tif").touch()
        (temp_dir / "image1_mask.tif").touch()
        (temp_dir / "image2.tif").touch()
        (temp_dir / "image2_mask.tif").touch()

        pairs = find_image_mask_pairs(
            temp_dir,
            image_suffix="_all_bands",  # Won't match
            mask_suffix="_RGB",  # Won't match
            image_ext=".tif",
            mask_ext=".png",  # Won't match
        )

        # Should fall back to simple convention
        assert len(pairs) == 2

    def test_find_pairs_missing_mask(self, temp_dir):
        """Test handling of missing masks."""
        # Create image without mask
        (temp_dir / "site_A_all_bands.tif").touch()
        # Create complete pair
        (temp_dir / "site_B_all_bands.tif").touch()
        (temp_dir / "site_B_RGB_mask.png").touch()

        pairs = find_image_mask_pairs(
            temp_dir,
            image_suffix="_all_bands",
            mask_suffix="_RGB_mask",
        )

        # Only site_B should be found
        assert len(pairs) == 1
        assert "site_B" in str(pairs[0][0])

    def test_find_pairs_nonexistent_directory(self, temp_dir):
        """Test error on nonexistent directory."""
        with pytest.raises(FileNotFoundError):
            find_image_mask_pairs(temp_dir / "nonexistent")

    def test_find_pairs_empty_directory(self, temp_dir):
        """Test empty result on directory with no matching pairs."""
        pairs = find_image_mask_pairs(temp_dir)
        assert pairs == []

    def test_find_pairs_annotation_convention(self, temp_dir):
        """Test finding pairs with annotation naming convention."""
        # Create annotation-style files: *_all_bands.tif -> *_all_bands_false_rgb.png
        for name in ["site_X", "site_Y"]:
            (temp_dir / f"{name}_all_bands.tif").touch()
            (temp_dir / f"{name}_all_bands_false_rgb.png").touch()

        pairs = find_image_mask_pairs(
            temp_dir,
            image_suffix="_all_bands",
            mask_suffix="_RGB_mask",  # Won't match GEE style
            image_ext=".tif",
            mask_ext=".png",
        )

        assert len(pairs) == 2
        # Verify mask paths use the _false_rgb suffix
        mask_names = {p[1].name for p in pairs}
        assert "site_X_all_bands_false_rgb.png" in mask_names
        assert "site_Y_all_bands_false_rgb.png" in mask_names

    def test_find_pairs_sorted_order(self, temp_dir):
        """Test that pairs are returned in sorted order."""
        # Create pairs in reverse alphabetical order
        for name in ["z_site", "a_site", "m_site"]:
            (temp_dir / f"{name}_all_bands.tif").touch()
            (temp_dir / f"{name}_RGB_mask.png").touch()

        pairs = find_image_mask_pairs(
            temp_dir,
            image_suffix="_all_bands",
            mask_suffix="_RGB_mask",
        )

        # Should be in alphabetical order
        assert len(pairs) == 3
        assert "a_site" in str(pairs[0][0])
        assert "m_site" in str(pairs[1][0])
        assert "z_site" in str(pairs[2][0])
