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
        assert config.compute_ratios is False
        assert config.ratio_scale == 2000.0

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
        assert config.lr_schedule == "plateau"
        assert config.freeze_encoder_epochs == 0

    def test_loss_config_defaults(self):
        config = LossConfig()
        assert config.dice_weight == 1.0
        assert config.focal_weight == 1.0

    def test_augmentation_config_defaults(self):
        config = AugmentationConfig()
        assert config.enabled is True
        assert config.rotation_limit == 360
        assert config.brightness_limit == 0.2
        assert config.gaussian_noise is False
        assert config.gaussian_noise_var_limit == (10.0, 50.0)
        assert config.channel_shuffle is False
        assert config.elastic_transform is False
        assert config.elastic_transform_prob == 0.3
        assert config.balance_classes is False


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

        with pytest.raises(ValueError, match="Split ratios must sum to 1.0"):
            load_config(config_path)

    def test_invalid_patch_size(self, minimal_config_dict, temp_dir):
        """Test error on invalid patch size."""
        minimal_config_dict["preprocessing"]["patch_size"] = 0

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        with pytest.raises(ValueError, match="patch_size must be positive"):
            load_config(config_path)

    def test_stride_exceeds_patch_size(self, minimal_config_dict, temp_dir):
        """Test error when stride exceeds patch size."""
        minimal_config_dict["preprocessing"]["stride"] = 300
        minimal_config_dict["preprocessing"]["patch_size"] = 256

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        with pytest.raises(ValueError, match="stride cannot exceed patch_size"):
            load_config(config_path)

    def test_invalid_min_mask_ratio(self, minimal_config_dict, temp_dir):
        """Test error on invalid min_mask_ratio."""
        minimal_config_dict["preprocessing"]["min_mask_ratio"] = 1.5

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        with pytest.raises(ValueError, match="min_mask_ratio must be between 0 and 1"):
            load_config(config_path)

    def test_empty_bands(self, minimal_config_dict, temp_dir):
        """Test error on empty bands list."""
        minimal_config_dict["data"]["bands"] = []

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        with pytest.raises(ValueError, match="At least one band must be specified"):
            load_config(config_path)

    def test_invalid_learning_rate(self, minimal_config_dict, temp_dir):
        """Test error on invalid learning rate."""
        minimal_config_dict["train"]["learning_rate"] = -0.001

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        with pytest.raises(ValueError, match="learning_rate must be positive"):
            load_config(config_path)

    def test_invalid_model_channels(self, minimal_config_dict, temp_dir):
        """Test error on invalid model channels."""
        minimal_config_dict["model"]["in_channels"] = 0

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        with pytest.raises(ValueError, match="in_channels must be positive"):
            load_config(config_path)

    def test_invalid_lr_schedule(self, minimal_config_dict, temp_dir):
        """Test error on invalid lr_schedule value."""
        minimal_config_dict["train"]["lr_schedule"] = "invalid"

        config_path = temp_dir / "invalid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        with pytest.raises(ValueError, match="lr_schedule must be one of"):
            load_config(config_path)

    def test_valid_lr_schedule_cosine(self, minimal_config_dict, temp_dir):
        """Test that cosine lr_schedule is accepted."""
        minimal_config_dict["train"]["lr_schedule"] = "cosine"

        config_path = temp_dir / "valid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        config.validate()  # Should not raise
        assert config.train.lr_schedule == "cosine"

    def test_valid_lr_schedule_plateau(self, minimal_config_dict, temp_dir):
        """Test that plateau lr_schedule is accepted."""
        minimal_config_dict["train"]["lr_schedule"] = "plateau"

        config_path = temp_dir / "valid.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        config.validate()  # Should not raise
        assert config.train.lr_schedule == "plateau"

    def test_compute_ratios_valid(self, minimal_config_dict, temp_dir):
        """Test that compute_ratios passes when required bands are present."""
        minimal_config_dict["data"]["compute_ratios"] = True
        minimal_config_dict["data"]["ratio_scale"] = 2000.0
        # bands already includes [1..12], so 2,3,4,8 are present

        config_path = temp_dir / "ratios.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        config = load_config(config_path)
        assert config.data.compute_ratios is True
        assert config.data.ratio_scale == 2000.0

    def test_compute_ratios_missing_bands(self, minimal_config_dict, temp_dir):
        """Test that compute_ratios fails when required bands are missing."""
        minimal_config_dict["data"]["compute_ratios"] = True
        minimal_config_dict["data"]["bands"] = [1, 2, 3, 5, 6]  # Missing 4 and 8

        config_path = temp_dir / "invalid_ratios.yaml"
        with open(config_path, "w") as f:
            yaml.dump(minimal_config_dict, f)

        with pytest.raises(ValueError, match="compute_ratios requires bands"):
            load_config(config_path)
