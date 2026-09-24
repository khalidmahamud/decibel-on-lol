"""Helper utilities for image processing."""

import torch
from torchvision.transforms.functional import adjust_saturation, adjust_contrast


def ensure_rgb_channels(x: torch.Tensor) -> torch.Tensor:
    """
    Utility function to ensure tensor has 3 channels (RGB).

    Args:
        x: Input tensor of shape (B, C, H, W)

    Returns:
        Tensor with exactly 3 channels
    """
    if x.shape[1] == 1:
        return x.repeat(1, 3, 1, 1)
    elif x.shape[1] == 3:
        return x
    elif x.shape[1] > 3:
        return x[:, :3, :, :]
    else:
        padding = torch.zeros(
            x.shape[0], 3 - x.shape[1], x.shape[2], x.shape[3],
            device=x.device
        )
        return torch.cat([x, padding], dim=1)


def boost_vibrancy(
    image: torch.Tensor,
    saturation_factor: float = 1.2,
    contrast_factor: float = 1.1
) -> torch.Tensor:
    """
    Simple HSV-based vibrancy boost.

    Args:
        image: Input image tensor in [0, 1] range
        saturation_factor: Saturation multiplier (>1 increases saturation)
        contrast_factor: Contrast multiplier (>1 increases contrast)

    Returns:
        Boosted image tensor in [0, 1] range
    """
    image = adjust_saturation(image, saturation_factor)
    image = adjust_contrast(image, contrast_factor)
    return torch.clamp(image, 0.0, 1.0)
