"""Tests for experiment tracking module."""

import json
from datetime import datetime

import pytest
import yaml

from marine_cnn.training.experiment import Experiment


class TestExperimentSetup:
    """Test experiment directory creation."""

    def test_setup_creates_directories(self, temp_dir, minimal_config_dict):
        """Test that setup creates all required directories."""
        experiment = Experiment(
            name="test_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        experiment.setup()

        assert experiment.dir.exists()
        assert experiment.checkpoints_dir.exists()
        assert experiment.logs_dir.exists()
        assert experiment.plots_dir.exists()

    def test_setup_saves_config(self, temp_dir, minimal_config_dict):
        """Test that setup saves config to YAML."""
        experiment = Experiment(
            name="test_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        experiment.setup()

        assert experiment.config_path.exists()
        with open(experiment.config_path) as f:
            saved_config = yaml.safe_load(f)
        assert saved_config["model"]["encoder"] == "resnet18"

    def test_setup_sets_start_time(self, temp_dir, minimal_config_dict):
        """Test that setup records start time."""
        experiment = Experiment(
            name="test_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        experiment.setup()

        assert experiment.start_time is not None
        assert isinstance(experiment.start_time, datetime)

    def test_setup_fails_on_existing_directory(self, temp_dir, minimal_config_dict):
        """Test that setup fails if directory exists."""
        # Create first experiment
        exp1 = Experiment(
            name="duplicate_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        exp1.setup()

        # Try to create second with same name
        exp2 = Experiment(
            name="duplicate_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        with pytest.raises(FileExistsError):
            exp2.setup()


class TestExperimentSummary:
    """Test experiment summary saving."""

    def test_save_summary_creates_file(self, temp_dir, minimal_config_dict):
        """Test that save_summary creates JSON file."""
        experiment = Experiment(
            name="test_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        experiment.setup()
        experiment.save_summary(
            metrics={"val_loss": 0.5, "val_iou_score": 0.8},
            best_epoch=50,
            total_epochs=100,
        )

        assert experiment.summary_path.exists()

    def test_save_summary_content(self, temp_dir, minimal_config_dict):
        """Test summary content is correct."""
        experiment = Experiment(
            name="test_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        experiment.setup()
        experiment.save_summary(
            metrics={"val_loss": 0.5, "val_iou_score": 0.8},
            best_epoch=50,
            total_epochs=100,
        )

        with open(experiment.summary_path) as f:
            summary = json.load(f)

        assert summary["experiment_name"] == "test_exp"
        assert summary["best_epoch"] == 50
        assert summary["total_epochs"] == 100
        assert summary["metrics"]["val_loss"] == 0.5
        assert summary["metrics"]["val_iou_score"] == 0.8
        assert summary["start_time"] is not None
        assert summary["end_time"] is not None
        assert summary["duration_seconds"] is not None

    def test_save_summary_updates_registry(self, temp_dir, minimal_config_dict):
        """Test that save_summary updates registry CSV."""
        experiment = Experiment(
            name="test_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        experiment.setup()
        experiment.save_summary(
            metrics={"val_loss": 0.5, "val_iou_score": 0.8},
        )

        registry_path = temp_dir / "registry.csv"
        assert registry_path.exists()

        with open(registry_path) as f:
            lines = f.readlines()
        # Should have header + 1 row
        assert len(lines) == 2
        assert "test_exp" in lines[1]


class TestExperimentLoad:
    """Test loading existing experiments."""

    def test_load_experiment(self, temp_dir, minimal_config_dict):
        """Test loading an existing experiment."""
        # Create and save experiment
        original = Experiment(
            name="saved_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        original.setup()
        original.save_summary(
            metrics={"val_loss": 0.3},
            best_epoch=25,
            total_epochs=50,
        )

        # Load it
        loaded = Experiment.load(temp_dir / "saved_exp")

        assert loaded.name == "saved_exp"
        assert loaded.start_time is not None
        assert loaded.end_time is not None

    def test_load_nonexistent_experiment(self, temp_dir):
        """Test error when loading nonexistent experiment."""
        with pytest.raises(FileNotFoundError):
            Experiment.load(temp_dir / "nonexistent")

    def test_load_experiment_without_config(self, temp_dir):
        """Test error when config is missing."""
        exp_dir = temp_dir / "no_config"
        exp_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="Config not found"):
            Experiment.load(exp_dir)


class TestListExperiments:
    """Test experiment listing."""

    def test_list_empty_directory(self, temp_dir):
        """Test listing with no experiments."""
        experiments = Experiment.list_experiments(temp_dir)
        assert experiments == []

    def test_list_experiments(self, temp_dir, minimal_config_dict):
        """Test listing multiple experiments."""
        # Create several experiments
        for name in ["exp_a", "exp_b", "exp_c"]:
            exp = Experiment(name=name, config=minimal_config_dict, base_dir=temp_dir)
            exp.setup()

        experiments = Experiment.list_experiments(temp_dir)
        assert len(experiments) == 3
        assert set(experiments) == {"exp_a", "exp_b", "exp_c"}

    def test_list_experiments_nonexistent_dir(self):
        """Test listing with nonexistent base directory."""
        experiments = Experiment.list_experiments("/nonexistent/path")
        assert experiments == []


class TestConfigSerialization:
    """Test config serialization for different config types."""

    def test_dict_config(self, temp_dir, minimal_config_dict):
        """Test serialization of dict config."""
        experiment = Experiment(
            name="dict_config_exp",
            config=minimal_config_dict,
            base_dir=temp_dir,
        )
        experiment.setup()

        with open(experiment.config_path) as f:
            loaded = yaml.safe_load(f)
        assert loaded["model"]["encoder"] == "resnet18"

    def test_dataclass_config(self, temp_dir, sample_config_file):
        """Test serialization of dataclass config."""
        from marine_cnn.config import load_config

        config = load_config(sample_config_file)
        experiment = Experiment(
            name="dataclass_config_exp",
            config=config,
            base_dir=temp_dir,
        )
        experiment.setup()

        with open(experiment.config_path) as f:
            loaded = yaml.safe_load(f)
        assert loaded["model"]["encoder"] == "resnet18"
