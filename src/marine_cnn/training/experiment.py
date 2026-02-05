"""Experiment tracking and management for training runs."""

from __future__ import annotations

import csv
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

logger = logging.getLogger(__name__)


class Experiment:
    """Manages experiment lifecycle and tracking.

    Creates a structured directory for each experiment with:
    - config.yaml: Frozen copy of the configuration
    - checkpoints/: Model checkpoints (best.h5, final.h5)
    - logs/: Training logs (metrics.csv, training.log)
    - plots/: Training visualizations (history.png)
    - summary.json: Final metrics and metadata
    """

    def __init__(
        self,
        name: str,
        config: Any,
        base_dir: str | Path = "experiments",
    ):
        """Initialize an experiment.

        Args:
            name: Unique experiment name (e.g., "exp_001_baseline").
            config: Configuration object (will be serialized to YAML).
            base_dir: Base directory for all experiments.
        """
        self.name = name
        self.config = config
        self.base_dir = Path(base_dir)
        self.dir = self.base_dir / name
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None

    @property
    def checkpoints_dir(self) -> Path:
        """Path to checkpoints directory."""
        return self.dir / "checkpoints"

    @property
    def logs_dir(self) -> Path:
        """Path to logs directory."""
        return self.dir / "logs"

    @property
    def plots_dir(self) -> Path:
        """Path to plots directory."""
        return self.dir / "plots"

    @property
    def config_path(self) -> Path:
        """Path to frozen config file."""
        return self.dir / "config.yaml"

    @property
    def summary_path(self) -> Path:
        """Path to experiment summary file."""
        return self.dir / "summary.json"

    def setup(self) -> None:
        """Create experiment directory structure.

        Raises:
            FileExistsError: If experiment directory already exists.
        """
        if self.dir.exists():
            raise FileExistsError(
                f"Experiment directory already exists: {self.dir}. "
                "Use a different name or delete the existing directory."
            )

        # Create directories
        self.checkpoints_dir.mkdir(parents=True)
        self.logs_dir.mkdir()
        self.plots_dir.mkdir()

        # Save frozen config
        self._save_config()

        # Record start time
        self.start_time = datetime.now()

        logger.info(f"Created experiment directory: {self.dir}")

    def _save_config(self) -> None:
        """Freeze config to experiment directory."""
        config_dict = self._config_to_dict(self.config)

        with open(self.config_path, "w") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)

        logger.info(f"Saved config to {self.config_path}")

    def _config_to_dict(self, config: Any) -> Dict[str, Any]:
        """Convert config object to dictionary.

        Handles dataclass objects by converting to dict recursively.
        """
        if hasattr(config, "__dataclass_fields__"):
            # It's a dataclass
            result = {}
            for field_name in config.__dataclass_fields__:
                value = getattr(config, field_name)
                result[field_name] = self._config_to_dict(value)
            return result
        elif isinstance(config, dict):
            return {k: self._config_to_dict(v) for k, v in config.items()}
        elif isinstance(config, (list, tuple)):
            return [self._config_to_dict(item) for item in config]
        else:
            return config

    def save_summary(
        self,
        metrics: Dict[str, Any],
        best_epoch: Optional[int] = None,
        total_epochs: Optional[int] = None,
    ) -> None:
        """Save final experiment summary as JSON.

        Args:
            metrics: Dictionary of final/best metrics.
            best_epoch: Epoch number of best model (if known).
            total_epochs: Total number of epochs trained.
        """
        self.end_time = datetime.now()

        duration_seconds = None
        if self.start_time and self.end_time:
            duration_seconds = (self.end_time - self.start_time).total_seconds()

        summary = {
            "experiment_name": self.name,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": duration_seconds,
            "best_epoch": best_epoch,
            "total_epochs": total_epochs,
            "metrics": metrics,
        }

        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Saved experiment summary to {self.summary_path}")

        # Update registry
        self._update_registry(metrics)

    def _update_registry(self, metrics: Dict[str, Any]) -> None:
        """Append experiment to global registry CSV.

        Args:
            metrics: Dictionary of metrics to include in registry.
        """
        registry_path = self.base_dir / "registry.csv"

        # Define registry columns
        fieldnames = [
            "experiment",
            "date",
            "duration_hours",
            "val_loss",
            "val_iou_score",
            "val_precision",
            "val_recall",
        ]

        # Check if registry exists to determine if we need header
        write_header = not registry_path.exists()

        duration_hours = None
        if self.start_time and self.end_time:
            duration_hours = (self.end_time - self.start_time).total_seconds() / 3600

        row = {
            "experiment": self.name,
            "date": self.end_time.strftime("%Y-%m-%d") if self.end_time else "",
            "duration_hours": f"{duration_hours:.2f}" if duration_hours else "",
            "val_loss": f"{metrics.get('val_loss', ''):.4f}" if metrics.get("val_loss") else "",
            "val_iou_score": f"{metrics.get('val_iou_score', ''):.4f}" if metrics.get("val_iou_score") else "",
            "val_precision": f"{metrics.get('val_precision', ''):.4f}" if metrics.get("val_precision") else "",
            "val_recall": f"{metrics.get('val_recall', ''):.4f}" if metrics.get("val_recall") else "",
        }

        with open(registry_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        logger.info(f"Updated experiment registry: {registry_path}")

    @classmethod
    def load(cls, experiment_dir: str | Path) -> "Experiment":
        """Load an existing experiment from directory.

        Args:
            experiment_dir: Path to experiment directory.

        Returns:
            Experiment instance with loaded config.

        Raises:
            FileNotFoundError: If experiment directory or config doesn't exist.
        """
        experiment_dir = Path(experiment_dir)
        if not experiment_dir.exists():
            raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")

        config_path = experiment_dir / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")

        with open(config_path) as f:
            config = yaml.safe_load(f)

        experiment = cls(
            name=experiment_dir.name,
            config=config,
            base_dir=experiment_dir.parent,
        )
        experiment.dir = experiment_dir

        # Load summary if exists
        summary_path = experiment_dir / "summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                summary = json.load(f)
            if summary.get("start_time"):
                experiment.start_time = datetime.fromisoformat(summary["start_time"])
            if summary.get("end_time"):
                experiment.end_time = datetime.fromisoformat(summary["end_time"])

        return experiment

    @staticmethod
    def list_experiments(base_dir: str | Path = "experiments") -> list[str]:
        """List all experiment names in base directory.

        Args:
            base_dir: Base directory containing experiments.

        Returns:
            List of experiment names sorted by modification time (newest first).
        """
        base_dir = Path(base_dir)
        if not base_dir.exists():
            return []

        experiments = []
        for path in base_dir.iterdir():
            if path.is_dir() and (path / "config.yaml").exists():
                experiments.append((path.name, path.stat().st_mtime))

        # Sort by modification time, newest first
        experiments.sort(key=lambda x: x[1], reverse=True)
        return [name for name, _ in experiments]
