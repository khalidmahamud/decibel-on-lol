"""Discriminator with spectral normalization."""

import torch
import torch.nn as nn

from ..utils.helpers import ensure_rgb_channels


class Discriminator(nn.Module):
    """
    Improved discriminator with reduced capacity and spectral normalization.

    Uses PatchGAN-style architecture with spectral normalization for
    training stability.
    """

    def __init__(self, in_channels: int = 3):
        """
        Args:
            in_channels: Number of input channels
        """
        super().__init__()

        def conv_block(
            in_ch: int,
            out_ch: int,
            stride: int = 2,
            use_norm: bool = True,
            use_spectral: bool = True
        ) -> nn.Sequential:
            """Create a convolutional block."""
            layers = []
            conv = nn.Conv2d(in_ch, out_ch, 4, stride, 1, bias=not use_norm)
            if use_spectral:
                conv = nn.utils.spectral_norm(conv)
            layers.append(conv)

            if use_norm:
                layers.append(nn.InstanceNorm2d(out_ch))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return nn.Sequential(*layers)

        self.main = nn.Sequential(
            conv_block(in_channels, 32, use_norm=False, use_spectral=False),
            conv_block(32, 64, use_spectral=True),
            conv_block(64, 128, use_spectral=True),
            conv_block(128, 256, stride=1, use_spectral=True),
            nn.utils.spectral_norm(nn.Conv2d(256, 1, 4, 1, 1)),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input image tensor of shape (B, C, H, W)

        Returns:
            Discriminator output (real/fake scores)
        """
        x = ensure_rgb_channels(x)
        features = self.main[:-3](x)
        features = self.dropout(features)
        output = self.main[-3:](features)
        return output
