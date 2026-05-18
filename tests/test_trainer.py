"""Tests for Trainer class."""

import os

import pytest

# Set backend before importing TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["SM_FRAMEWORK"] = "tf.keras"

import numpy as np
import tensorflow as tf

from marine_cnn.models import create_model, freeze_encoder, unfreeze_encoder
from marine_cnn.training import EncoderUnfreezeCallback, MarineDataGenerator, Trainer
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


class TestCosineSchedule:
    """Test cosine annealing LR schedule."""

    def test_cosine_schedule_values(self, sample_patches_dir, temp_dir):
        """Verify LR values at different epochs match expected cosine curve."""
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

        initial_lr = 0.001
        min_lr = 1e-6
        warmup_epochs = 2
        total_epochs = 10

        trainer = Trainer(
            model=model,
            train_generator=train_gen,
            val_generator=train_gen,
            output_dir=temp_dir,
            epochs=total_epochs,
            learning_rate=initial_lr,
            min_lr=min_lr,
            warmup_epochs=warmup_epochs,
            lr_schedule="cosine",
        )

        callback = trainer._create_cosine_schedule_callback()

        # Test warmup phase: epoch 0 should be initial_lr * 1/2
        lr_epoch_0 = callback.schedule(0, initial_lr)
        assert abs(lr_epoch_0 - initial_lr * 1 / warmup_epochs) < 1e-10

        # Test warmup phase: epoch 1 should be initial_lr * 2/2
        lr_epoch_1 = callback.schedule(1, initial_lr)
        assert abs(lr_epoch_1 - initial_lr) < 1e-10

        # Test cosine phase: epoch 2 (start of cosine) should be ~initial_lr
        lr_epoch_2 = callback.schedule(2, initial_lr)
        expected = min_lr + 0.5 * (initial_lr - min_lr) * (1 + np.cos(np.pi * 0 / 8))
        assert abs(lr_epoch_2 - expected) < 1e-10

        # Test cosine phase: last epoch should approach min_lr
        lr_last = callback.schedule(total_epochs - 1, initial_lr)
        # At progress = 7/8, not quite at min_lr but close
        assert lr_last < initial_lr
        assert lr_last > min_lr

    def test_cosine_schedule_no_warmup(self, sample_patches_dir, temp_dir):
        """Test cosine schedule with warmup_epochs=0."""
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
            epochs=10,
            learning_rate=0.001,
            min_lr=1e-6,
            warmup_epochs=0,
            lr_schedule="cosine",
        )

        callback = trainer._create_cosine_schedule_callback()

        # Epoch 0 should start at initial_lr (progress=0 => cos(0)=1)
        lr_epoch_0 = callback.schedule(0, 0.001)
        expected = 1e-6 + 0.5 * (0.001 - 1e-6) * (1 + np.cos(0))
        assert abs(lr_epoch_0 - expected) < 1e-10

    def test_trainer_init_with_cosine(self, sample_patches_dir, temp_dir):
        """Test Trainer can be initialized with cosine schedule."""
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
            lr_schedule="cosine",
        )

        assert trainer.lr_schedule == "cosine"


class TestEncoderFreezing:
    """Test encoder freeze/unfreeze functionality."""

    def test_freeze_encoder(self):
        """Test that freezing makes encoder layers non-trainable."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        count = freeze_encoder(model, "resnet18")
        assert count > 0

        # Verify encoder layers are frozen
        for layer in model.layers:
            if layer.name.startswith("resnet18"):
                assert layer.trainable is False

    def test_unfreeze_encoder(self):
        """Test that unfreezing makes encoder layers trainable again."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        freeze_encoder(model, "resnet18")
        count = unfreeze_encoder(model, "resnet18")
        assert count > 0

        for layer in model.layers:
            if layer.name.startswith("resnet18"):
                assert layer.trainable is True

    def test_freeze_unfreeze_roundtrip(self):
        """Test that freeze then unfreeze restores original state."""
        model = create_model(
            backbone="resnet18",
            input_shape=(64, 64, 12),
            encoder_weights=None,
        )

        # All layers should be trainable initially
        original_trainable = {
            layer.name: layer.trainable for layer in model.layers
        }

        freeze_encoder(model, "resnet18")
        unfreeze_encoder(model, "resnet18")

        for layer in model.layers:
            assert layer.trainable == original_trainable[layer.name]

    def test_trainer_with_encoder_freezing(self, sample_patches_dir, temp_dir):
        """Test Trainer initialization with encoder freezing."""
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
            freeze_encoder_epochs=5,
            encoder_name="resnet18",
        )

        assert trainer.freeze_encoder_epochs == 5
        assert trainer.encoder_name == "resnet18"
