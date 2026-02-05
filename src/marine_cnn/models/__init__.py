"""Model architectures for marine CNN using segmentation_models."""

from .unet import create_model, get_model

__all__ = ["create_model", "get_model"]
