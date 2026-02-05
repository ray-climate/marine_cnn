"""Tests for patch extraction and handling."""

import numpy as np
import pytest

from marine_cnn.preprocessing.patcher import Patch, extract_patches, load_patch, save_patch


class TestPatchDataclass:
    """Test Patch dataclass."""

    def test_mask_ratio_all_positive(self):
        """Test mask_ratio when all pixels are positive."""
        patch = Patch(
            image=np.zeros((12, 32, 32)),
            mask=np.ones((32, 32)),
            source_image="test",
            row=0,
            col=0,
        )
        assert patch.mask_ratio == 1.0

    def test_mask_ratio_all_negative(self):
        """Test mask_ratio when all pixels are negative."""
        patch = Patch(
            image=np.zeros((12, 32, 32)),
            mask=np.zeros((32, 32)),
            source_image="test",
            row=0,
            col=0,
        )
        assert patch.mask_ratio == 0.0

    def test_mask_ratio_partial(self):
        """Test mask_ratio with partial positive pixels."""
        mask = np.zeros((32, 32))
        mask[:16, :] = 1  # Half positive
        patch = Patch(
            image=np.zeros((12, 32, 32)),
            mask=mask,
            source_image="test",
            row=0,
            col=0,
        )
        assert patch.mask_ratio == 0.5


class TestExtractPatches:
    """Test patch extraction function."""

    def test_basic_extraction(self, small_image, small_mask):
        """Test basic patch extraction with exact fit."""
        patches = extract_patches(
            image=small_image,
            mask=small_mask,
            patch_size=16,
            stride=16,
            source_name="test",
        )
        # 32x32 image with 16x16 patches and stride 16 = 4 patches
        assert len(patches) == 4

    def test_overlapping_patches(self, sample_image, sample_mask):
        """Test extraction with overlapping patches."""
        patches = extract_patches(
            image=sample_image,
            mask=sample_mask,
            patch_size=32,
            stride=16,  # 50% overlap
            source_name="test",
        )
        # 64x64 image with 32x32 patches and stride 16 = 3x3 = 9 patches
        assert len(patches) == 9

    def test_patch_shape(self, sample_image, sample_mask):
        """Test that extracted patches have correct shape."""
        patches = extract_patches(
            image=sample_image,
            mask=sample_mask,
            patch_size=32,
            stride=32,
            source_name="test",
        )
        for patch in patches:
            assert patch.image.shape == (12, 32, 32)
            assert patch.mask.shape == (32, 32)

    def test_source_name_preserved(self, sample_image, sample_mask):
        """Test that source name is preserved in patches."""
        patches = extract_patches(
            image=sample_image,
            mask=sample_mask,
            patch_size=32,
            stride=32,
            source_name="my_test_image",
        )
        for patch in patches:
            assert patch.source_image == "my_test_image"

    def test_position_tracking(self, sample_image, sample_mask):
        """Test that patch positions are correctly tracked."""
        patches = extract_patches(
            image=sample_image,
            mask=sample_mask,
            patch_size=32,
            stride=32,
            source_name="test",
        )
        # Should have patches at (0,0), (0,32), (32,0), (32,32)
        positions = {(p.row, p.col) for p in patches}
        assert (0, 0) in positions
        assert (0, 32) in positions
        assert (32, 0) in positions
        assert (32, 32) in positions

    def test_min_mask_ratio_filtering(self, sample_image, sample_mask):
        """Test filtering by minimum mask ratio."""
        # sample_mask has positive pixels in [20:40, 20:40]
        patches_all = extract_patches(
            image=sample_image,
            mask=sample_mask,
            patch_size=32,
            stride=32,
            source_name="test",
            min_mask_ratio=0.0,
        )
        patches_filtered = extract_patches(
            image=sample_image,
            mask=sample_mask,
            patch_size=32,
            stride=32,
            source_name="test",
            min_mask_ratio=0.1,  # Require some positive pixels
        )
        # Filtered should have fewer patches
        assert len(patches_filtered) <= len(patches_all)

    def test_invalid_image_shape(self, sample_mask):
        """Test error on invalid image shape."""
        image_2d = np.zeros((64, 64))  # Should be 3D
        with pytest.raises(ValueError, match="Image must be 3D"):
            extract_patches(image_2d, sample_mask, 32, 32)

    def test_invalid_mask_shape(self, sample_image):
        """Test error on invalid mask shape."""
        mask_3d = np.zeros((1, 64, 64))  # Should be 2D
        with pytest.raises(ValueError, match="Mask must be 2D"):
            extract_patches(sample_image, mask_3d, 32, 32)

    def test_shape_mismatch(self, sample_image):
        """Test error on image/mask shape mismatch."""
        mask_wrong_size = np.zeros((32, 32))  # Wrong size
        with pytest.raises(ValueError, match="Mask shape.*doesn't match"):
            extract_patches(sample_image, mask_wrong_size, 32, 32)


class TestSaveLoadPatch:
    """Test patch serialization."""

    def test_save_load_roundtrip(self, sample_image, sample_mask, temp_dir):
        """Test saving and loading a patch preserves data."""
        original = Patch(
            image=sample_image,
            mask=sample_mask,
            source_image="test_image",
            row=10,
            col=20,
        )

        # Save
        save_path = save_patch(original, temp_dir, index=1)
        assert save_path.exists()

        # Load
        loaded = load_patch(save_path)

        # Verify
        np.testing.assert_array_equal(loaded.image, original.image)
        np.testing.assert_array_equal(loaded.mask, original.mask)
        assert loaded.source_image == original.source_image
        assert loaded.row == original.row
        assert loaded.col == original.col

    def test_save_creates_directory(self, sample_image, sample_mask, temp_dir):
        """Test that save_patch creates parent directory if needed."""
        patch = Patch(
            image=sample_image,
            mask=sample_mask,
            source_image="test",
            row=0,
            col=0,
        )
        new_dir = temp_dir / "new" / "nested" / "dir"
        save_path = save_patch(patch, new_dir, index=1)
        assert save_path.exists()

    def test_filename_format(self, sample_image, sample_mask, temp_dir):
        """Test that saved filename has expected format."""
        patch = Patch(
            image=sample_image,
            mask=sample_mask,
            source_image="my_image",
            row=100,
            col=200,
        )
        save_path = save_patch(patch, temp_dir, index=42)
        assert "patch_000042" in save_path.name
        assert "my_image" in save_path.name
        assert "r100" in save_path.name
        assert "c200" in save_path.name
        assert save_path.suffix == ".npz"
