"""U-Net model using segmentation_models library.

Uses pretrained encoders (ResNet, EfficientNet, etc.) from segmentation_models.
Supports transfer of ImageNet pretrained weights to multi-channel input models.
"""

from __future__ import annotations

import logging
import os

# Set backend before importing segmentation_models
os.environ["SM_FRAMEWORK"] = "tf.keras"

import numpy as np
import segmentation_models as sm
import tensorflow as tf

logger = logging.getLogger(__name__)


def _transfer_pretrained_weights(
    source_model: tf.keras.Model,
    target_model: tf.keras.Model,
    in_channels: int,
    init_method: str = "mean",
) -> None:
    """Transfer weights from 3-channel pretrained model to multi-channel model.

    The first convolutional layer is expanded from 3 to N channels.
    All other layers are copied directly.

    Args:
        source_model: Pretrained model with 3 input channels.
        target_model: Target model with N input channels.
        in_channels: Number of input channels in target model.
        init_method: How to initialize extra channels. Options:
            - "mean": Use mean of RGB weights (default, good for spectral bands)
            - "replicate": Cycle through RGB weights
            - "random": Random initialization matching pretrained statistics
    """
    first_conv_found = False

    for source_layer, target_layer in zip(source_model.layers, target_model.layers):
        # Skip layers without weights
        if not source_layer.get_weights():
            continue

        source_weights = source_layer.get_weights()

        # Check if this is the first conv layer (has 3 input channels)
        if (
            not first_conv_found
            and len(source_weights) > 0
            and len(source_weights[0].shape) == 4
            and source_weights[0].shape[2] == 3
        ):
            first_conv_found = True
            kernel = source_weights[0]  # Shape: (H, W, 3, out_channels)
            h, w, _, out_ch = kernel.shape

            # Create expanded kernel for N channels
            new_kernel = np.zeros((h, w, in_channels, out_ch), dtype=kernel.dtype)

            # Copy RGB weights to first 3 channels
            new_kernel[:, :, :3, :] = kernel

            # Initialize remaining channels based on method
            if init_method == "mean":
                # Use mean of RGB weights - good default for spectral bands
                mean_weights = kernel.mean(axis=2, keepdims=True)
                for c in range(3, in_channels):
                    new_kernel[:, :, c, :] = mean_weights[:, :, 0, :]

            elif init_method == "replicate":
                # Cycle through RGB weights
                for c in range(3, in_channels):
                    new_kernel[:, :, c, :] = kernel[:, :, c % 3, :]

            elif init_method == "random":
                # Random init matching pretrained weight statistics
                mean, std = kernel.mean(), kernel.std()
                random_weights = np.random.normal(mean, std, (h, w, in_channels - 3, out_ch))
                new_kernel[:, :, 3:, :] = random_weights.astype(kernel.dtype)

            else:
                raise ValueError(f"Unknown init_method: {init_method}")

            # Set expanded weights
            new_weights = [new_kernel] + source_weights[1:]
            target_layer.set_weights(new_weights)

            logger.info(
                f"Expanded first conv layer '{source_layer.name}' from 3 to {in_channels} channels "
                f"(init_method='{init_method}')"
            )
        else:
            # Copy weights directly for all other layers
            try:
                target_layer.set_weights(source_weights)
            except ValueError:
                # Shape mismatch - skip (shouldn't happen for same architecture)
                logger.warning(
                    f"Could not copy weights for layer '{source_layer.name}', skipping"
                )


_DECODER_PREFIXES = ("decoder_", "final_", "sigmoid", "softmax")


def _is_encoder_layer(layer) -> bool:
    """Check if a layer belongs to the encoder (not decoder/head)."""
    return not any(layer.name.startswith(p) for p in _DECODER_PREFIXES)


def freeze_encoder(model: tf.keras.Model, encoder_name: str = "") -> int:
    """Freeze encoder layers (set trainable=False).

    In segmentation_models U-Net, encoder layers are all layers whose names
    do NOT start with decoder/final/output prefixes.

    Args:
        model: Keras model containing the encoder.
        encoder_name: Encoder backbone name (kept for API compatibility).

    Returns:
        Number of layers frozen.
    """
    count = 0
    for layer in model.layers:
        if _is_encoder_layer(layer):
            layer.trainable = False
            count += 1
    logger.info(f"Froze {count} encoder layers")
    return count


def unfreeze_encoder(model: tf.keras.Model, encoder_name: str = "") -> int:
    """Unfreeze encoder layers (set trainable=True).

    Args:
        model: Keras model containing the encoder.
        encoder_name: Encoder backbone name (kept for API compatibility).

    Returns:
        Number of layers unfrozen.
    """
    count = 0
    for layer in model.layers:
        if _is_encoder_layer(layer):
            layer.trainable = True
            count += 1
    logger.info(f"Unfroze {count} encoder layers")
    return count


def create_model(
    backbone: str = "resnet18",
    input_shape: tuple = (256, 256, 12),
    num_classes: int = 1,
    activation: str = "sigmoid",
    encoder_weights: str | None = None,
):
    """Create a U-Net model with a pretrained encoder.

    Args:
        backbone: Encoder backbone architecture. Options include:
            - 'resnet18', 'resnet34', 'resnet50'
            - 'seresnet18', 'seresnet34', 'seresnet50'
            - 'efficientnetb0', 'efficientnetb1', etc.
            - 'vgg16', 'vgg19'
            See segmentation_models documentation for full list.
        input_shape: Input image shape (H, W, C).
        num_classes: Number of output classes.
        activation: Output activation ('sigmoid' for binary, 'softmax' for multi-class).
        encoder_weights: Pretrained weights. Use 'imagenet' for pretrained,
            None for random initialization. Note: ImageNet weights expect 3 channels,
            so for 12-channel input, use None.

    Returns:
        Compiled U-Net model.
    """
    model = sm.Unet(
        backbone,
        classes=num_classes,
        activation=activation,
        input_shape=(None, None, input_shape[2]),  # Allow variable spatial dims
        encoder_weights=encoder_weights,
    )

    return model


def get_model(
    name: str = "unet",
    encoder: str = "resnet18",
    in_channels: int = 12,
    num_classes: int = 1,
    pretrained: bool = False,
    pretrained_init_method: str = "mean",
):
    """Factory function to create models with optional pretrained weights.

    Args:
        name: Model architecture name. Currently only "unet" is supported.
        encoder: Encoder backbone (resnet18, seresnet18, etc.).
        in_channels: Number of input channels.
        num_classes: Number of output classes.
        pretrained: Whether to use ImageNet pretrained weights.
            For multi-channel input (>3), weights are transferred from a
            3-channel pretrained model with the first conv layer expanded.
        pretrained_init_method: How to initialize extra input channels when
            using pretrained weights with >3 channels. Options:
            - "mean": Use mean of RGB weights (default, recommended for spectral)
            - "replicate": Cycle through RGB weights
            - "random": Random initialization matching pretrained statistics

    Returns:
        U-Net model with optional pretrained encoder weights.

    Raises:
        ValueError: If unsupported model is specified.
    """
    if name.lower() != "unet":
        raise ValueError(f"Unsupported model: {name}. Only 'unet' is supported.")

    # Case 1: 3 channels with pretrained - use directly
    if pretrained and in_channels == 3:
        logger.info(f"Creating {encoder} U-Net with ImageNet pretrained weights (3 channels)")
        return create_model(
            backbone=encoder,
            input_shape=(256, 256, in_channels),
            num_classes=num_classes,
            encoder_weights="imagenet",
        )

    # Case 2: Multi-channel with pretrained - transfer weights
    if pretrained and in_channels != 3:
        logger.info(
            f"Creating {encoder} U-Net with transferred ImageNet weights "
            f"(3 -> {in_channels} channels)"
        )

        # Create pretrained 3-channel model
        source_model = create_model(
            backbone=encoder,
            input_shape=(256, 256, 3),
            num_classes=num_classes,
            encoder_weights="imagenet",
        )

        # Create target N-channel model (no pretrained weights)
        target_model = create_model(
            backbone=encoder,
            input_shape=(256, 256, in_channels),
            num_classes=num_classes,
            encoder_weights=None,
        )

        # Transfer weights with expanded first conv layer
        _transfer_pretrained_weights(
            source_model=source_model,
            target_model=target_model,
            in_channels=in_channels,
            init_method=pretrained_init_method,
        )

        # Clean up source model
        del source_model

        logger.info("Pretrained weight transfer complete")
        return target_model

    # Case 3: No pretrained weights
    logger.info(f"Creating {encoder} U-Net with random initialization ({in_channels} channels)")
    return create_model(
        backbone=encoder,
        input_shape=(256, 256, in_channels),
        num_classes=num_classes,
        encoder_weights=None,
    )
