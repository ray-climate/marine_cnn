"""Tests for configuration loading and validation."""

import pytest
import yaml

from marine_cnn.config import (
    AugmentationConfig,
    CallbacksConfig,
    Config,
    DataConfig,
    LossConfig,
    ModelConfig,
    PreprocessingConfig,
    SplitConfig,
    TrainConfig,
    load_config,
)


class TestDataclasses:
    """Test configuration dataclass defaults."""

    def test_data_config_defaults(self):
        config = DataConfig()
        assert config.raw_dir == "data/raw"
        assert config.output_dir == "data/processed"
        assert len(config.bands) == 12

    def test_model_config_defaults(self):
        config = ModelConfig()
        assert config.name == "unet"
        assert config.encoder == "resnet18"
        assert config.pretrained is True
        assert config.in_channels == 12
        assert config.num_classes == 1

    def test_train_config_defaults(self):
        config = TrainConfig()
        assert config.epochs == 800
        assert config.batch_size == 32
        assert config.learning_rate == 0.001
        assert config.patience == 100

    def test_loss_config_defaults(self):
        config = LossConfig()
        assert config.dice_weight == 1.0
        assert config.focal_weight == 1.0

    def test_augmentation_config_defaults(self):
        config = AugmentationConfig()
        assert config.enabled is True
        assert config.rotation_limit == 360
        assert config.brightness_limit == 0.2


class TestConfigLoading:
    """Test configuration file loading."""

    def test_load_default_config(self):
        """Test loading default config when no path is provided."""
        config = load_config(None)
        assert isinstance(config, Config)
        assert config.model.name == "unet"

    def test_load_from_yaml(self, sample_config_file):
        """Test loading config from YAML file."""
        config = load_config(sample_config_file)
        assert isinstance(config, Config)
        assert config.train.epochs == 2  # From test fixture

    def test_load_nonexistent_file(self, temp_dir):
        """Test error on nonexistent file."""
        with pytest.raises(FileNotFoundError):
            load_config(temp_dir / "nonexistent.yaml")

    def test_load_with_missing_sections(self, temp_dir):
        """Test loading config with missing sections uses defaults."""
        config_path = temp_dir / "partial.yaml"
        with open(config_path, "w") as f:
            yaml.dump({"model": {"encoder": "resnet34"}}, f)

        config = load_config(config_path)
        # Custom value should be set
        assert config.model.encoder == "resnet34"
        # Other values should use defaults
        assert config.model.name == "unet"
        assert config.train.epochs == 800


class TestConfigValidation:
    """Test configuration validation."""

    def test_valid_config_passes(self, sample_config_file):
        """Test that valid config passes validation."""
        config = load_config(sample_config_file)
        config.validate()  # Should not raise

    def test_invalid_split_ratios(self, minimal_config_dict, temp_dir):
        """Test error on invalid split ratios."""
        minimal_config_dict["split"]["train"] = 0.5
        minimal_config_dict["split"]["val"] = 0.3
        minimal_config_dict["split"]["test"] = 0.3  # Sum = 1.1

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
            config.validate()

    def test_invalid_patch_size(self, minimal_config_dict, temp_dir):
        """Test error on invalid patch size."""
        minimal_config_dict["preprocessing"]["patch_size"] = 0

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        with pytest.raises(ValueError, match="patch_size must be positive"):
            config.validate()

    def test_stride_exceeds_patch_size(self, minimal_config_dict, temp_dir):
        """Test error when stride exceeds patch size."""
        minimal_config_dict["preprocessing"]["stride"] = 300
        minimal_config_dict["preprocessing"]["patch_size"] = 256

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        with pytest.raises(ValueError, match="stride cannot exceed patch_size"):
            config.validate()

    def test_invalid_min_mask_ratio(self, minimal_config_dict, temp_dir):
        """Test error on invalid min_mask_ratio."""
        minimal_config_dict["preprocessing"]["min_mask_ratio"] = 1.5

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        with pytest.raises(ValueError, match="min_mask_ratio must be between 0 and 1"):
            config.validate()

    def test_empty_bands(self, minimal_config_dict, temp_dir):
        """Test error on empty bands list."""
        minimal_config_dict["data"]["bands"] = []

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        with pytest.raises(ValueError, match="At least one band must be specified"):
            config.validate()

    def test_invalid_learning_rate(self, minimal_config_dict, temp_dir):
        """Test error on invalid learning rate."""
        minimal_config_dict["train"]["learning_rate"] = -0.001

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        with pytest.raises(ValueError, match="learning_rate must be positive"):
            config.validate()

    def test_invalid_model_channels(self, minimal_config_dict, temp_dir):
        """Test error on invalid model channels."""
        minimal_config_dict["model"]["in_channels"] = 0

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        with pytest.raises(ValueError, match="in_channels must be positive"):
            config.validate()
