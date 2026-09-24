"""Local color correction with spatial awareness."""

import torch
import torch.nn as nn


class LocalColorCorrection(nn.Module):
    """
    Local color correction with spatial awareness.

    Applies learnable color transformation matrix and spatial
    corrections to improve color accuracy.
    """

    def __init__(self):
        super().__init__()

        # Spatial correction network
        self.spatial_correct = nn.Sequential(
            nn.Conv2d(6, 32, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 3, 1, 1),
        )

        # Initialize with small weights
        with torch.no_grad():
            self.spatial_correct[-1].weight.data *= 0.005
            self.spatial_correct[-1].bias.data.zero_()

        # Learnable color transformation matrix (3x3 + bias)
        self.color_matrix = nn.Conv2d(3, 3, 1, bias=True)
        with torch.no_grad():
            # Initialize close to identity
            self.color_matrix.weight.data = (
                torch.eye(3).unsqueeze(-1).unsqueeze(-1) * 0.99 +
                0.01 * torch.randn(3, 3, 1, 1)
            )
            self.color_matrix.bias.data = torch.zeros(3) * 0.005

    def forward(self, x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input image tensor in [0, 1]
            reference: Reference image tensor in [0, 1]

        Returns:
            Color-corrected image tensor
        """
        # Apply color transformation
        color_adjusted = self.color_matrix(x)
        color_adjusted = torch.clamp(color_adjusted, 0.0, 1.0)

        # Compute spatial correction
        combined = torch.cat([color_adjusted, reference], dim=1)
        spatial_correction = self.spatial_correct(combined)
        spatial_correction = torch.clamp(spatial_correction, -0.1, 0.1)

        # Apply correction
        output = color_adjusted + spatial_correction
        output = torch.clamp(output, 0.0, 1.0)

        return output
