"""Perceptual module for detail enhancement."""

import torch
import torch.nn as nn


class PerceptualModule(nn.Module):
    """
    Perceptual module with consistent range handling.

    Enhances details by comparing processed and original images
    and applying learned blending.
    """

    def __init__(self):
        super().__init__()

        # Detail enhancement network
        self.detail_net = nn.Sequential(
            nn.Conv2d(6, 32, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 3, 1, 1),
        )

        # Initialize with small weights for subtle enhancements
        with torch.no_grad():
            self.detail_net[-1].weight.data *= 0.005
            self.detail_net[-1].bias.data.zero_()

        # Blending weight network
        self.blend_net = nn.Sequential(
            nn.Conv2d(6, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, processed: torch.Tensor, original: torch.Tensor):
        """
        Forward pass.

        Args:
            processed: Processed image tensor in [0, 1]
            original: Original input tensor in [0, 1]

        Returns:
            Tuple of (enhanced_image, blend_weight)
        """
        combined = torch.cat([processed, original], dim=1)

        # Compute detail enhancement
        detail_enhancement = self.detail_net(combined)
        detail_enhancement = torch.clamp(detail_enhancement, -0.1, 0.1)

        # Compute blending weight
        blend_weight = self.blend_net(combined)

        # Apply enhancement
        enhanced = processed + blend_weight * detail_enhancement
        enhanced = torch.clamp(enhanced, 0.0, 1.0)

        return enhanced, blend_weight
