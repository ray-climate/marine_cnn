"""Main trainer class for TensorFlow/Keras training."""

from __future__ import annotations

import logging
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np

# Set SM backend before importing
os.environ["SM_FRAMEWORK"] = "tf.keras"

import segmentation_models as sm
import tensorflow as tf
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.optimizers import Adam

from .callbacks import get_callbacks
from .data_generator import MarineDataGenerator

logger = logging.getLogger(__name__)


def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def compile_model(
    model: tf.keras.Model,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0,
    dice_weight: float = 1.0,
    focal_weight: float = 1.0,
) -> tf.keras.Model:
    """Compile a model with Dice + Focal loss and standard metrics.

    Args:
        model: Keras model to compile.
        learning_rate: Learning rate for Adam optimizer.
        weight_decay: L2 weight decay regularization (AdamW-style).
        dice_weight: Weight for Dice loss component.
        focal_weight: Weight for Focal loss component.

    Returns:
        Compiled model.
    """
    # Use weight_decay if specified
    if weight_decay > 0:
        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
        )
        logger.info(f"Using AdamW optimizer with weight_decay={weight_decay}")
    else:
        optimizer = Adam(learning_rate=learning_rate)

    # Combined loss: Dice + Focal
    dice_loss = sm.losses.DiceLoss()
    focal_loss = sm.losses.BinaryFocalLoss()
    total_loss = dice_weight * dice_loss + focal_weight * focal_loss

    # Metrics
    precision = Precision(name="precision")
    recall = Recall(name="recall")
    iou_score = sm.metrics.IOUScore(threshold=0.5, name="iou_score")

    model.compile(
        optimizer=optimizer,
        loss=total_loss,
        metrics=[precision, recall, iou_score],
    )

    return model


class Trainer:
    """Training manager for submarine volcano segmentation."""

    def __init__(
        self,
        model: tf.keras.Model,
        train_generator: MarineDataGenerator,
        val_generator: MarineDataGenerator,
        output_dir: str | Path,
        epochs: int = 800,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0,
        warmup_epochs: int = 0,
        min_lr: float = 1e-6,
        patience: int = 100,
        checkpoint_every: int = 0,
        seed: int = 42,
    ):
        """Initialize the trainer.

        Args:
            model: Keras model to train.
            train_generator: Training data generator.
            val_generator: Validation data generator.
            output_dir: Directory for outputs (checkpoints, logs, plots).
            epochs: Maximum number of training epochs.
            learning_rate: Learning rate for optimizer.
            weight_decay: L2 weight decay regularization.
            warmup_epochs: Number of epochs for learning rate warmup.
            min_lr: Minimum learning rate for ReduceLROnPlateau.
            patience: Early stopping patience.
            checkpoint_every: Save checkpoint every N epochs (0 to disable).
            seed: Random seed for reproducibility.
        """
        seed_everything(seed)

        self.model = model
        self.train_generator = train_generator
        self.val_generator = val_generator
        self.output_dir = Path(output_dir)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr
        self.patience = patience
        self.checkpoint_every = checkpoint_every

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Generate unique training ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.training_id = f"unet_{timestamp}"

        logger.info(f"Training ID: {self.training_id}")
        logger.info(f"Output directory: {self.output_dir}")

    def _create_warmup_callback(self) -> tf.keras.callbacks.Callback:
        """Create a learning rate warmup callback.

        Returns:
            LearningRateScheduler callback with warmup.
        """
        initial_lr = self.learning_rate
        warmup_epochs = self.warmup_epochs

        def warmup_schedule(epoch: int, lr: float) -> float:
            """Linear warmup schedule."""
            if epoch < warmup_epochs:
                # Linear warmup from 0 to initial_lr
                return initial_lr * (epoch + 1) / warmup_epochs
            return lr

        return tf.keras.callbacks.LearningRateScheduler(warmup_schedule, verbose=0)

    def compile(
        self, dice_weight: float = 1.0, focal_weight: float = 1.0
    ) -> None:
        """Compile the model with loss and metrics.

        Args:
            dice_weight: Weight for Dice loss.
            focal_weight: Weight for Focal loss.
        """
        compile_model(
            self.model,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            dice_weight=dice_weight,
            focal_weight=focal_weight,
        )
        logger.info(
            f"Model compiled with LR={self.learning_rate}, "
            f"weight_decay={self.weight_decay}, "
            f"Dice weight={dice_weight}, Focal weight={focal_weight}"
        )

    def train(self) -> Dict:
        """Run the full training loop.

        Returns:
            Training history dictionary.
        """
        logger.info(f"Starting training for {self.epochs} epochs")
        logger.info(f"Training batches: {len(self.train_generator)}")
        logger.info(f"Validation batches: {len(self.val_generator)}")

        # Get callbacks
        callbacks = get_callbacks(
            output_dir=self.output_dir,
            model_name=self.training_id,
            patience=self.patience,
            monitor="val_loss",
        )

        # Add warmup scheduler if configured
        if self.warmup_epochs > 0:
            warmup_callback = self._create_warmup_callback()
            callbacks.append(warmup_callback)
            logger.info(f"Using learning rate warmup for {self.warmup_epochs} epochs")

        # Add ReduceLROnPlateau if min_lr is configured
        if self.min_lr > 0 and self.min_lr < self.learning_rate:
            reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=self.patience // 3,  # Reduce LR faster than early stopping
                min_lr=self.min_lr,
                verbose=1,
            )
            callbacks.append(reduce_lr)
            logger.info(f"Using ReduceLROnPlateau with min_lr={self.min_lr}")

        # Add periodic checkpoint if configured
        if self.checkpoint_every > 0:
            checkpoint_dir = self.output_dir / "checkpoints"
            checkpoint_dir.mkdir(exist_ok=True)
            periodic_checkpoint = tf.keras.callbacks.ModelCheckpoint(
                str(checkpoint_dir / "epoch_{epoch:04d}.h5"),
                save_freq=self.checkpoint_every * len(self.train_generator),
                verbose=0,
            )
            callbacks.append(periodic_checkpoint)
            logger.info(f"Saving checkpoint every {self.checkpoint_every} epochs")

        # Train
        history = self.model.fit(
            self.train_generator,
            steps_per_epoch=len(self.train_generator),
            epochs=self.epochs,
            validation_data=self.val_generator,
            validation_steps=len(self.val_generator),
            callbacks=callbacks,
            verbose=1,
        )

        # Save final model
        # Detect experiment directory structure
        is_experiment = (self.output_dir / "plots").exists() or (self.output_dir / "logs").exists()
        if is_experiment:
            final_model_path = self.output_dir / "checkpoints" / "final.h5"
        else:
            final_model_path = self.output_dir / "checkpoints" / f"{self.training_id}_final.h5"
        self.model.save(str(final_model_path))
        logger.info(f"Final model saved to {final_model_path}")

        # Log final metrics
        if history.history:
            final_loss = history.history.get("val_loss", [None])[-1]
            final_iou = history.history.get("val_iou_score", [None])[-1]
            if final_loss is not None:
                logger.info(f"Final val_loss: {final_loss:.4f}")
            if final_iou is not None:
                logger.info(f"Final val_iou: {final_iou:.4f}")

        return history.history

    def load_weights(self, checkpoint_path: str | Path) -> None:
        """Load model weights from a checkpoint.

        Args:
            checkpoint_path: Path to .h5 checkpoint file.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        self.model.load_weights(str(checkpoint_path))
        logger.info(f"Loaded weights from {checkpoint_path}")

    def save_model(self, path: Optional[str | Path] = None) -> Path:
        """Save the model.

        Args:
            path: Optional custom path. If None, saves to output_dir.

        Returns:
            Path where model was saved.
        """
        if path is None:
            path = self.output_dir / "checkpoints" / f"{self.training_id}.h5"
        else:
            path = Path(path)

        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path))
        logger.info(f"Model saved to {path}")

        return path
