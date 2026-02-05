"""Keras callbacks for training monitoring and visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import (
    CSVLogger,
    Callback,
    EarlyStopping,
    ModelCheckpoint,
)


class PlotHistory(Callback):
    """Callback to plot training history after each epoch.

    Generates a figure with loss, precision, recall, and IoU plots.
    """

    def __init__(self, plot_file: str = "training_history.png"):
        """Initialize the callback.

        Args:
            plot_file: Path to save the plot.
        """
        super().__init__()
        self.plot_file = plot_file
        self.history: Dict[str, List[float]] = {}

    def on_train_begin(self, logs: Optional[Dict] = None) -> None:
        """Initialize history at training start."""
        self.history = {
            "loss": [],
            "val_loss": [],
            "precision": [],
            "val_precision": [],
            "recall": [],
            "val_recall": [],
            "iou": [],
            "val_iou": [],
        }

    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None) -> None:
        """Record metrics and update plot at end of each epoch."""
        logs = logs or {}

        # Record metrics
        self.history["loss"].append(logs.get("loss", 0))
        self.history["val_loss"].append(logs.get("val_loss", 0))
        self.history["precision"].append(logs.get("precision", 0))
        self.history["val_precision"].append(logs.get("val_precision", 0))
        self.history["recall"].append(logs.get("recall", 0))
        self.history["val_recall"].append(logs.get("val_recall", 0))
        self.history["iou"].append(logs.get("iou_score", 0))
        self.history["val_iou"].append(logs.get("val_iou_score", 0))

        # Create plot
        fig, axs = plt.subplots(nrows=1, ncols=4, figsize=(20, 5), sharex=True)
        fig.suptitle("Training History")

        for ax in axs:
            ax.set_xlabel("Epochs")
            ax.set_xlim(0, epoch + 1)
            ax.grid(True, linestyle="--", color="gray", linewidth=0.5)

        # Set y-limits
        max_loss = max(self.history["loss"] + self.history["val_loss"]) if self.history["loss"] else 1.2
        axs[0].set_ylim(0, max(1.2, max_loss * 1.1))
        axs[1].set_ylim(0, 1)
        axs[2].set_ylim(0, 1)
        axs[3].set_ylim(0, 1)

        # Plot loss
        axs[0].plot(self.history["loss"], label="Training Loss", color="blue")
        axs[0].plot(self.history["val_loss"], label="Validation Loss", color="red")
        axs[0].set_title("Loss")
        axs[0].legend()

        # Plot precision
        axs[1].plot(self.history["precision"], label="Train Precision", color="green")
        axs[1].plot(
            self.history["val_precision"], label="Val Precision", color="purple"
        )
        axs[1].set_title("Precision")
        axs[1].legend()

        # Plot recall
        axs[2].plot(self.history["recall"], label="Train Recall", color="orange")
        axs[2].plot(self.history["val_recall"], label="Val Recall", color="cyan")
        axs[2].set_title("Recall")
        axs[2].legend()

        # Plot IoU
        axs[3].plot(self.history["iou"], label="Train IoU", color="magenta")
        axs[3].plot(self.history["val_iou"], label="Val IoU", color="gold")
        axs[3].set_title("IoU")
        axs[3].legend()

        plt.tight_layout()
        fig.savefig(self.plot_file)
        plt.close(fig)


def get_callbacks(
    output_dir: str | Path,
    model_name: str = "model",
    patience: int = 100,
    monitor: str = "val_loss",
    save_history_plot: bool = True,
    save_csv_log: bool = True,
) -> List[Callback]:
    """Create standard training callbacks.

    Automatically detects experiment directory structure (with plots/, logs/
    subdirectories) and uses appropriate paths.

    Args:
        output_dir: Directory for saving outputs.
        model_name: Base name for model files.
        patience: Early stopping patience (epochs without improvement).
        monitor: Metric to monitor for checkpointing/early stopping.
        save_history_plot: Whether to save training history plot.
        save_csv_log: Whether to save CSV training log.

    Returns:
        List of Keras callbacks.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    callbacks = []

    # Detect experiment directory structure
    is_experiment = (output_dir / "plots").exists() or (output_dir / "logs").exists()

    # Model checkpoints
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    # Save best model
    checkpoint_best = ModelCheckpoint(
        str(checkpoint_dir / "best.h5"),
        monitor=monitor,
        verbose=1,
        save_best_only=True,
        mode="min" if "loss" in monitor else "max",
    )
    callbacks.append(checkpoint_best)

    # Save latest model every epoch (for resuming after timeout)
    checkpoint_latest = ModelCheckpoint(
        str(checkpoint_dir / "latest.h5"),
        verbose=0,
        save_best_only=False,
    )
    callbacks.append(checkpoint_latest)

    # Early stopping
    early_stopping = EarlyStopping(
        monitor=monitor,
        patience=patience,
        verbose=1,
        mode="min" if "loss" in monitor else "max",
        restore_best_weights=True,
    )
    callbacks.append(early_stopping)

    # Determine paths based on directory structure
    if is_experiment:
        plots_dir = output_dir / "plots"
        logs_dir = output_dir / "logs"
        plots_dir.mkdir(exist_ok=True)
        logs_dir.mkdir(exist_ok=True)
        plot_path = plots_dir / "history.png"
        csv_path = logs_dir / "metrics.csv"
    else:
        plot_path = output_dir / f"{model_name}_history.png"
        csv_path = output_dir / f"{model_name}_log.csv"

    # Training history plot
    if save_history_plot:
        plot_callback = PlotHistory(plot_file=str(plot_path))
        callbacks.append(plot_callback)

    # CSV logger
    if save_csv_log:
        csv_logger = CSVLogger(str(csv_path), append=True, separator=",")
        callbacks.append(csv_logger)

    return callbacks
