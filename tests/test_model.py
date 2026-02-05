"""Tests for model creation."""

import os

import pytest

# Set backend before importing TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["SM_FRAMEWORK"] = "tf.keras"

import tensorflow as tf

from marine_cnn.models import create_model, get_model


class TestCreateModel:
    """Test model creation function."""

    def test_create_default_model(self):
        """Test creating model with default parameters."""
        model = create_model()
        assert model is not None
        assert isinstance(model, tf.keras.Model)

    def test_create_model_input_shape(self):
        """Test model accepts correct input shape."""
        model = create_model(input_shape=(256, 256, 12))

        # Create dummy input
        dummy_input = tf.random.normal((1, 256, 256, 12))
        output = model(dummy_input, training=False)

        assert output.shape == (1, 256, 256, 1)

    def test_create_model_different_backbone(self):
        """Test creating model with different backbone."""
        model = create_model(backbone="resnet34", input_shape=(256, 256, 3))
        assert model is not None

    def test_create_model_num_classes(self):
        """Test model with different number of classes."""
        model = create_model(num_classes=5, input_shape=(256, 256, 3))
        dummy_input = tf.random.normal((1, 256, 256, 3))
        output = model(dummy_input, training=False)
        assert output.shape == (1, 256, 256, 5)


class TestGetModel:
    """Test get_model factory function."""

    def test_get_model_unet(self):
        """Test getting U-Net model."""
        model = get_model(name="unet", in_channels=12, pretrained=False)
        assert model is not None

    def test_get_model_invalid_name(self):
        """Test error on invalid model name."""
        with pytest.raises(ValueError, match="Unsupported model"):
            get_model(name="invalid_model")

    def test_get_model_3_channels_pretrained(self):
        """Test getting 3-channel pretrained model."""
        model = get_model(
            name="unet",
            encoder="resnet18",
            in_channels=3,
            pretrained=True,
        )
        assert model is not None

    def test_get_model_12_channels_pretrained(self):
        """Test getting 12-channel model with weight transfer."""
        model = get_model(
            name="unet",
            encoder="resnet18",
            in_channels=12,
            pretrained=True,
        )
        assert model is not None

        # Verify input shape is correct
        dummy_input = tf.random.normal((1, 256, 256, 12))
        output = model(dummy_input, training=False)
        assert output.shape == (1, 256, 256, 1)

    def test_get_model_no_pretrained(self):
        """Test getting model without pretrained weights."""
        model = get_model(
            name="unet",
            encoder="resnet18",
            in_channels=12,
            pretrained=False,
        )
        assert model is not None


@pytest.mark.slow
class TestModelTraining:
    """Integration tests for model training (slow)."""

    def test_model_can_train(self, sample_patches_dir):
        """Test that model can be compiled and trained."""
        from marine_cnn.training import MarineDataGenerator

        # Create small generator
        generator = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            shuffle=False,
            augment=False,
            n_channels=12,
        )

        # Create small model
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        model.compile(
            optimizer="adam",
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )

        # Train for 1 epoch
        history = model.fit(
            generator,
            epochs=1,
            verbose=0,
        )

        assert "loss" in history.history
        assert len(history.history["loss"]) == 1
