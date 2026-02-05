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
    dice_weight: float = 1.0,
    focal_weight: float = 1.0,
) -> tf.keras.Model:
    """Compile a model with Dice + Focal loss and standard metrics.

    Args:
        model: Keras model to compile.
        learning_rate: Learning rate for Adam optimizer.
        dice_weight: Weight for Dice loss component.
        focal_weight: Weight for Focal loss component.

    Returns:
        Compiled model.
    """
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
        patience: int = 100,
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
            patience: Early stopping patience.
            seed: Random seed for reproducibility.
        """
        seed_everything(seed)

        self.model = model
        self.train_generator = train_generator
        self.val_generator = val_generator
        self.output_dir = Path(output_dir)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.patience = patience

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Generate unique training ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.training_id = f"unet_{timestamp}"

        logger.info(f"Training ID: {self.training_id}")
        logger.info(f"Output directory: {self.output_dir}")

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
            dice_weight=dice_weight,
            focal_weight=focal_weight,
        )
        logger.info(
            f"Model compiled with LR={self.learning_rate}, "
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
