"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

import yaml


@dataclass
class DataConfig:
    raw_dir: str = "data/raw"
    output_dir: str = "data/processed"
    stats_path: str = "data/stats.npz"
    bands: List[int] = field(
        default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    )
    compute_ratios: bool = False
    ratio_scale: float = 2000.0


@dataclass
class ModelConfig:
    """Model architecture configuration."""

    name: str = "unet"
    encoder: str = "resnet18"
    pretrained: bool = True
    in_channels: int = 12
    num_classes: int = 1


@dataclass
class TrainConfig:
    """Training configuration."""

    epochs: int = 800
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    warmup_epochs: int = 10
    min_lr: float = 1e-6
    patience: int = 100
    use_amp: bool = True
    checkpoint_every: int = 50
    num_workers: int = 4
    seed: int = 42
    output_dir: str = "outputs"
    lr_schedule: str = "plateau"
    freeze_encoder_epochs: int = 0


@dataclass
class PreprocessingConfig:
    patch_size: int = 256
    stride: int = 230
    min_mask_ratio: float = 0.0


@dataclass
class SplitConfig:
    train: float = 0.7
    val: float = 0.15
    test: float = 0.15
    seed: int = 42
    by_image: bool = True


@dataclass
class AugmentationConfig:
    """Data augmentation configuration."""

    enabled: bool = True
    horizontal_flip: bool = True
    vertical_flip: bool = True
    random_rotate: bool = True
    normalize: bool = True
    # Detailed augmentation parameters
    rotation_limit: int = 360
    rotation_prob: float = 0.7
    brightness_limit: float = 0.2
    contrast_limit: float = 0.2
    brightness_contrast_prob: float = 0.5
    # Additional augmentations
    gaussian_noise: bool = False
    gaussian_noise_var_limit: Tuple[float, float] = (10.0, 50.0)
    channel_shuffle: bool = False
    elastic_transform: bool = False
    elastic_transform_prob: float = 0.3
    # Class-balanced sampling
    balance_classes: bool = False


@dataclass
class LossConfig:
    """Loss function configuration."""

    dice_weight: float = 1.0
    focal_weight: float = 1.0


@dataclass
class CallbacksConfig:
    """Callbacks configuration."""

    monitor_metric: str = "val_loss"
    monitor_mode: str = "min"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    callbacks: CallbacksConfig = field(default_factory=CallbacksConfig)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load configuration from a YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            raw = yaml.safe_load(f)

        return cls(
            data=DataConfig(**raw.get("data", {})),
            preprocessing=PreprocessingConfig(**raw.get("preprocessing", {})),
            split=SplitConfig(**raw.get("split", {})),
            augmentation=AugmentationConfig(**raw.get("augmentation", {})),
            model=ModelConfig(**raw.get("model", {})),
            train=TrainConfig(**raw.get("train", {})),
            loss=LossConfig(**raw.get("loss", {})),
            callbacks=CallbacksConfig(**raw.get("callbacks", {})),
        )

    def validate(self) -> None:
        """Validate configuration values."""
        # Check split ratios sum to 1
        total = self.split.train + self.split.val + self.split.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total}")

        # Check preprocessing values
        if self.preprocessing.patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if self.preprocessing.stride <= 0:
            raise ValueError("stride must be positive")
        if self.preprocessing.stride > self.preprocessing.patch_size:
            raise ValueError("stride cannot exceed patch_size")
        if not (0.0 <= self.preprocessing.min_mask_ratio <= 1.0):
            raise ValueError("min_mask_ratio must be between 0 and 1")

        # Check bands
        if not self.data.bands:
            raise ValueError("At least one band must be specified")

        # Check ratio band requirements
        if self.data.compute_ratios:
            required_bands = {2, 3, 4, 8}
            missing = required_bands - set(self.data.bands)
            if missing:
                raise ValueError(
                    f"compute_ratios requires bands {sorted(required_bands)}, "
                    f"missing: {sorted(missing)}"
                )

        # Check training values
        if self.train.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.train.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.train.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.train.patience <= 0:
            raise ValueError("patience must be positive")

        # Check lr_schedule
        valid_schedules = ("cosine", "plateau")
        if self.train.lr_schedule not in valid_schedules:
            raise ValueError(
                f"lr_schedule must be one of {valid_schedules}, got '{self.train.lr_schedule}'"
            )

        # Check model values
        if self.model.in_channels <= 0:
            raise ValueError("in_channels must be positive")
        if self.model.num_classes <= 0:
            raise ValueError("num_classes must be positive")


def load_config(path: Optional[Union[str, Path]] = None) -> Config:
    """Load and validate configuration.

    Args:
        path: Path to YAML config file. If None, returns default config.

    Returns:
        Validated Config object.
    """
    if path is None:
        config = Config()
    else:
        config = Config.from_yaml(path)

    config.validate()
    return config
