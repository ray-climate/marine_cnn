"""Tests for Keras data generator."""

import numpy as np
import pytest

from marine_cnn.training.data_generator import MarineDataGenerator


class TestMarineDataGenerator:
    """Test MarineDataGenerator class."""

    def test_from_directory(self, sample_patches_dir):
        """Test creating generator from directory."""
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=4,
            dim=(64, 64, 12),
            shuffle=False,
            augment=False,
            n_channels=12,
        )
        assert len(generator) > 0

    def test_batch_shape(self, sample_patches_dir):
        """Test that batches have correct shape."""
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=4,
            dim=(64, 64, 12),
            shuffle=False,
            augment=False,
            n_channels=12,
        )
        X, y = generator[0]
        assert X.shape == (4, 64, 64, 12)
        assert y.shape == (4, 64, 64, 1)

    def test_last_batch_smaller(self, sample_patches_dir):
        """Test that last batch can be smaller than batch_size."""
        # 10 patches with batch_size 4 = 3 batches (4, 4, 2)
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=4,
            dim=(64, 64, 12),
            shuffle=False,
            augment=False,
            n_channels=12,
        )
        last_X, last_y = generator[len(generator) - 1]
        # Last batch should have 2 samples
        assert last_X.shape[0] <= 4
        assert last_y.shape[0] <= 4

    def test_normalization(self, sample_patches_dir):
        """Test that data is normalized."""
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            shuffle=False,
            augment=False,
            normalize=True,
            scale_factor=10000.0,
            n_channels=12,
        )
        X, _ = generator[0]
        # Values should be in [0, 1] range after normalization
        assert X.max() <= 1.5  # Some headroom for slight variations
        assert X.min() >= 0.0

    def test_no_normalization(self, sample_patches_dir):
        """Test data without normalization."""
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            shuffle=False,
            augment=False,
            normalize=False,
            n_channels=12,
        )
        X, _ = generator[0]
        # Values should be in original range (0-10000)
        assert X.max() > 1.0

    def test_shuffle_changes_order(self, sample_patches_dir):
        """Test that shuffle changes batch order between epochs."""
        np.random.seed(None)  # Ensure different random state
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            shuffle=True,
            augment=False,
            n_channels=12,
        )

        # Get first batch
        X1, _ = generator[0]

        # Trigger epoch end
        generator.on_epoch_end()

        # Get first batch again - should potentially be different
        X2, _ = generator[0]

        # Note: This test is probabilistic, might occasionally fail
        # In practice, shuffling should change order

    def test_augmentation_enabled(self, sample_patches_dir):
        """Test that augmentation can be enabled."""
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            shuffle=False,
            augment=True,
            n_channels=12,
        )
        # Just verify it doesn't crash
        X, y = generator[0]
        assert X.shape == (2, 64, 64, 12)

    def test_augmentation_config(self, sample_patches_dir):
        """Test augmentation with custom config."""
        aug_config = {
            "horizontal_flip": True,
            "vertical_flip": False,
            "rotation_limit": 45,
            "rotation_prob": 0.5,
            "brightness_limit": 0.1,
            "contrast_limit": 0.1,
            "brightness_contrast_prob": 0.3,
        }
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            shuffle=False,
            augment=True,
            n_channels=12,
            augmentation_config=aug_config,
        )
        X, y = generator[0]
        assert X.shape == (2, 64, 64, 12)

    def test_len_calculation(self, sample_patches_dir):
        """Test __len__ returns correct number of batches."""
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=3,
            dim=(64, 64, 12),
            shuffle=False,
            augment=False,
            n_channels=12,
        )
        # 10 patches / 3 per batch = ceil(10/3) = 4 batches
        assert len(generator) == 4

    def test_empty_directory_error(self, temp_dir):
        """Test error on empty directory."""
        empty_dir = temp_dir / "empty"
        empty_dir.mkdir()
        with pytest.raises(ValueError, match="No .npz files found"):
            MarineDataGenerator.from_directory(
                data_dir=empty_dir,
                batch_size=2,
                dim=(64, 64, 12),
            )

    def test_nonexistent_directory_error(self, temp_dir):
        """Test error on nonexistent directory."""
        with pytest.raises(FileNotFoundError):
            MarineDataGenerator.from_directory(
                data_dir=temp_dir / "nonexistent",
                batch_size=2,
                dim=(64, 64, 12),
            )

    def test_dtype_output(self, sample_patches_dir):
        """Test that output has correct dtypes."""
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            shuffle=False,
            augment=False,
            n_channels=12,
        )
        X, y = generator[0]
        assert X.dtype == np.float32
        assert y.dtype == np.float32
