"""Tests for Trainer class."""

import os

import pytest

# Set backend before importing TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["SM_FRAMEWORK"] = "tf.keras"

import tensorflow as tf

from marine_cnn.models import create_model
from marine_cnn.training import MarineDataGenerator, Trainer
from marine_cnn.training.trainer import compile_model, seed_everything


class TestSeedEverything:
    """Test random seed setting."""

    def test_seed_everything_reproducibility(self):
        """Test that seeding produces reproducible results."""
        import numpy as np

        seed_everything(42)
        a1 = np.random.rand(10)
        t1 = tf.random.uniform((10,)).numpy()

        seed_everything(42)
        a2 = np.random.rand(10)
        t2 = tf.random.uniform((10,)).numpy()

        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_almost_equal(t1, t2)


class TestCompileModel:
    """Test model compilation."""

    def test_compile_model_basic(self):
        """Test basic model compilation."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )
        compiled = compile_model(model, learning_rate=0.001)
        assert compiled.optimizer is not None
        assert compiled.loss is not None

    def test_compile_model_with_weight_decay(self):
        """Test compilation with weight decay (AdamW)."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )
        compiled = compile_model(model, learning_rate=0.001, weight_decay=0.0001)
        assert compiled.optimizer is not None

    def test_compile_model_loss_weights(self):
        """Test compilation with custom loss weights."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )
        compiled = compile_model(
            model,
            learning_rate=0.001,
            dice_weight=0.5,
            focal_weight=1.5,
        )
        assert compiled.loss is not None


class TestTrainerInit:
    """Test Trainer initialization."""

    def test_trainer_init(self, sample_patches_dir, temp_dir):
        """Test Trainer initialization."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        train_gen = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            n_channels=12,
        )

        trainer = Trainer(
            model=model,
            train_generator=train_gen,
            val_generator=train_gen,
            output_dir=temp_dir,
            epochs=5,
            learning_rate=0.001,
        )

        assert trainer.epochs == 5
        assert trainer.learning_rate == 0.001
        assert trainer.output_dir == temp_dir

    def test_trainer_creates_output_dir(self, sample_patches_dir, temp_dir):
        """Test that Trainer creates output directory."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        train_gen = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            n_channels=12,
        )

        output_dir = temp_dir / "new_output"
        Trainer(
            model=model,
            train_generator=train_gen,
            val_generator=train_gen,
            output_dir=output_dir,
        )

        assert output_dir.exists()


class TestTrainerCompile:
    """Test Trainer.compile method."""

    def test_compile(self, sample_patches_dir, temp_dir):
        """Test Trainer compile method."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        train_gen = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            n_channels=12,
        )

        trainer = Trainer(
            model=model,
            train_generator=train_gen,
            val_generator=train_gen,
            output_dir=temp_dir,
        )

        trainer.compile()
        assert trainer.model.optimizer is not None

    def test_compile_with_loss_weights(self, sample_patches_dir, temp_dir):
        """Test compile with custom loss weights."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        train_gen = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            n_channels=12,
        )

        trainer = Trainer(
            model=model,
            train_generator=train_gen,
            val_generator=train_gen,
            output_dir=temp_dir,
        )

        trainer.compile(dice_weight=0.5, focal_weight=1.5)
        assert trainer.model.optimizer is not None


@pytest.mark.slow
class TestTrainerTrain:
    """Integration tests for training (slow)."""

    def test_train_one_epoch(self, sample_patches_dir, temp_dir):
        """Test training for one epoch."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        train_gen = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            n_channels=12,
            augment=False,
        )

        trainer = Trainer(
            model=model,
            train_generator=train_gen,
            val_generator=train_gen,
            output_dir=temp_dir,
            epochs=1,
            patience=1,
        )

        trainer.compile()
        history = trainer.train()

        assert "loss" in history
        assert "val_loss" in history
        assert len(history["loss"]) == 1

    def test_train_creates_checkpoints(self, sample_patches_dir, temp_dir):
        """Test that training creates checkpoint files."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        train_gen = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            n_channels=12,
        )

        trainer = Trainer(
            model=model,
            train_generator=train_gen,
            val_generator=train_gen,
            output_dir=temp_dir,
            epochs=1,
            patience=1,
        )

        trainer.compile()
        trainer.train()

        checkpoint_dir = temp_dir / "checkpoints"
        assert checkpoint_dir.exists()
        # Should have at least one checkpoint file
        assert list(checkpoint_dir.glob("*.h5"))


class TestTrainerLoadWeights:
    """Test weight loading."""

    def test_load_weights_file_not_found(self, sample_patches_dir, temp_dir):
        """Test error when checkpoint file doesn't exist."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        train_gen = MarineDataGenerator.from_directory(
            data_dir=sample_patches_dir,
            batch_size=2,
            dim=(64, 64, 12),
            n_channels=12,
        )

        trainer = Trainer(
            model=model,
            train_generator=train_gen,
            val_generator=train_gen,
            output_dir=temp_dir,
        )

        with pytest.raises(FileNotFoundError):
            trainer.load_weights(temp_dir / "nonexistent.h5")
