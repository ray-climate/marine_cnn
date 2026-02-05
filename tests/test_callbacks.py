"""Tests for Keras callbacks."""

from pathlib import Path

import pytest

from marine_cnn.training.callbacks import PlotHistory, get_callbacks


class TestGetCallbacks:
    """Test callback creation."""

    def test_creates_callbacks_list(self, temp_dir):
        """Test that get_callbacks returns a list."""
        callbacks = get_callbacks(output_dir=temp_dir, model_name="test")
        assert isinstance(callbacks, list)
        assert len(callbacks) > 0

    def test_creates_checkpoint_directory(self, temp_dir):
        """Test that checkpoint directory is created."""
        get_callbacks(output_dir=temp_dir, model_name="test")
        assert (temp_dir / "checkpoints").exists()

    def test_callback_types(self, temp_dir):
        """Test that expected callback types are included."""
        callbacks = get_callbacks(output_dir=temp_dir, model_name="test")

        # Check for expected callback types by class name
        callback_names = [cb.__class__.__name__ for cb in callbacks]
        assert "ModelCheckpoint" in callback_names
        assert "EarlyStopping" in callback_names
        assert "PlotHistory" in callback_names
        assert "CSVLogger" in callback_names

    def test_disable_plot_history(self, temp_dir):
        """Test disabling plot history callback."""
        callbacks = get_callbacks(
            output_dir=temp_dir,
            model_name="test",
            save_history_plot=False,
        )
        callback_names = [cb.__class__.__name__ for cb in callbacks]
        assert "PlotHistory" not in callback_names

    def test_disable_csv_log(self, temp_dir):
        """Test disabling CSV logger."""
        callbacks = get_callbacks(
            output_dir=temp_dir,
            model_name="test",
            save_csv_log=False,
        )
        callback_names = [cb.__class__.__name__ for cb in callbacks]
        assert "CSVLogger" not in callback_names

    def test_experiment_directory_structure(self, temp_dir):
        """Test callbacks with experiment directory structure."""
        # Create experiment-style directories
        (temp_dir / "plots").mkdir()
        (temp_dir / "logs").mkdir()

        callbacks = get_callbacks(output_dir=temp_dir, model_name="test")

        # Check for expected callback types
        callback_names = [cb.__class__.__name__ for cb in callbacks]
        assert "PlotHistory" in callback_names
        assert "CSVLogger" in callback_names


class TestPlotHistory:
    """Test PlotHistory callback."""

    def test_initialization(self, temp_dir):
        """Test PlotHistory initialization."""
        plot_path = str(temp_dir / "history.png")
        callback = PlotHistory(plot_file=plot_path)
        assert callback.plot_file == plot_path

    def test_on_train_begin_initializes_history(self, temp_dir):
        """Test that on_train_begin initializes history dict."""
        callback = PlotHistory(plot_file=str(temp_dir / "history.png"))
        callback.on_train_begin()

        assert "loss" in callback.history
        assert "val_loss" in callback.history
        assert "iou" in callback.history
        assert callback.history["loss"] == []

    def test_on_epoch_end_records_metrics(self, temp_dir):
        """Test that on_epoch_end records metrics."""
        callback = PlotHistory(plot_file=str(temp_dir / "history.png"))
        callback.on_train_begin()

        logs = {
            "loss": 0.5,
            "val_loss": 0.6,
            "precision": 0.7,
            "val_precision": 0.65,
            "recall": 0.8,
            "val_recall": 0.75,
            "iou_score": 0.55,
            "val_iou_score": 0.5,
        }
        callback.on_epoch_end(epoch=0, logs=logs)

        assert callback.history["loss"] == [0.5]
        assert callback.history["val_loss"] == [0.6]
        assert callback.history["iou"] == [0.55]

    def test_on_epoch_end_creates_plot(self, temp_dir):
        """Test that on_epoch_end creates plot file."""
        plot_path = temp_dir / "history.png"
        callback = PlotHistory(plot_file=str(plot_path))
        callback.on_train_begin()

        logs = {
            "loss": 0.5,
            "val_loss": 0.6,
            "precision": 0.7,
            "val_precision": 0.65,
            "recall": 0.8,
            "val_recall": 0.75,
            "iou_score": 0.55,
            "val_iou_score": 0.5,
        }
        callback.on_epoch_end(epoch=0, logs=logs)

        assert plot_path.exists()

    def test_multiple_epochs(self, temp_dir):
        """Test recording multiple epochs."""
        callback = PlotHistory(plot_file=str(temp_dir / "history.png"))
        callback.on_train_begin()

        for epoch in range(5):
            logs = {
                "loss": 0.5 - epoch * 0.05,
                "val_loss": 0.6 - epoch * 0.05,
                "precision": 0.5 + epoch * 0.05,
                "val_precision": 0.45 + epoch * 0.05,
                "recall": 0.5 + epoch * 0.05,
                "val_recall": 0.45 + epoch * 0.05,
                "iou_score": 0.3 + epoch * 0.05,
                "val_iou_score": 0.25 + epoch * 0.05,
            }
            callback.on_epoch_end(epoch=epoch, logs=logs)

        assert len(callback.history["loss"]) == 5
        assert len(callback.history["val_iou"]) == 5
