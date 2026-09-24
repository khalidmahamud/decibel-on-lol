"""Frequency decomposition module for luminance processing."""

import torch
import torch.nn as nn


class FrequencyDecomposition(nn.Module):
    """
    Frequency decomposition that processes luminance while preserving chrominance.

    Converts RGB to YCbCr, applies learnable frequency filters to the Y channel,
    and reconstructs the output with color preservation.
    """

    def __init__(self, num_bands: int = 3):
        """
        Args:
            num_bands: Number of frequency bands to decompose
        """
        super().__init__()
        self.num_bands = num_bands

        # Color space conversion layers
        self.rgb_to_ycbcr = nn.Conv2d(3, 3, 1, bias=True)
        self.ycbcr_to_rgb = nn.Conv2d(3, 3, 1, bias=True)

        # Initialize with standard conversion matrices
        with torch.no_grad():
            self.rgb_to_ycbcr.weight.data = torch.tensor([
                [[0.299], [0.587], [0.114]],
                [[-0.168], [-0.331], [0.5]],
                [[0.5], [-0.419], [-0.081]]
            ]).unsqueeze(-1)
            self.rgb_to_ycbcr.bias.data = torch.tensor([0.0, 0.5, 0.5])

            self.ycbcr_to_rgb.weight.data = torch.tensor([
                [[1.0], [0.0], [1.402]],
                [[1.0], [-0.344], [-0.714]],
                [[1.0], [1.772], [0.0]]
            ]).unsqueeze(-1)
            self.ycbcr_to_rgb.bias.data = torch.tensor([0.0, 0.0, 0.0])

        # Frequency filters for each band
        self.freq_filters = nn.ModuleList()
        for i in range(num_bands):
            self.freq_filters.append(
                nn.Sequential(
                    nn.Conv2d(1, 16, 7, 1, 3, bias=False),
                    nn.GroupNorm(4, 16),
                    nn.GELU(),
                    nn.Conv2d(16, 1, 5, 1, 2),
                    nn.Tanh()
                )
            )

        # Band processor combines frequency bands with chrominance
        self.band_processor = nn.Sequential(
            nn.Conv2d(num_bands + 2, 32, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 16, 3, 1, 1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 3, 3, 1, 1),
            nn.Tanh()
        )

        # Spatial weight network for adaptive band weighting
        self.spatial_weight_net = nn.Sequential(
            nn.Conv2d(3, 16, 5, 1, 2, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, num_bands, 3, 1, 1),
            nn.Softmax(dim=1)
        )

    def forward(self, x: torch.Tensor):
        """
        Forward pass.

        Args:
            x: Input RGB tensor in [0, 1] range, shape (B, 3, H, W)

        Returns:
            Tuple of (output_rgb, spatial_weights, band_outputs)
        """
        # Convert to YCbCr
        ycbcr = self.rgb_to_ycbcr(x)
        ycbcr = torch.clamp(ycbcr, 0.0, 1.0)

        y_channel = ycbcr[:, 0:1, :, :]
        cb_channel = ycbcr[:, 1:2, :, :]
        cr_channel = ycbcr[:, 2:3, :, :]

        # Compute spatial weights
        spatial_weights = self.spatial_weight_net(x)

        # Process each frequency band
        band_outputs = []
        for i in range(self.num_bands):
            band_y = self.freq_filters[i](y_channel)
            weighted_band = band_y * spatial_weights[:, i:i+1, :, :]
            band_outputs.append(weighted_band)

        # Combine bands with chrominance
        all_features = torch.cat(band_outputs + [cb_channel, cr_channel], dim=1)
        corrections = self.band_processor(all_features)

        # Apply corrections
        corrected_y = y_channel + 0.3 * corrections[:, 0:1, :, :]
        corrected_cb = cb_channel + 0.15 * corrections[:, 1:2, :, :]
        corrected_cr = cr_channel + 0.15 * corrections[:, 2:3, :, :]

        corrected_ycbcr = torch.cat([corrected_y, corrected_cb, corrected_cr], dim=1)
        corrected_ycbcr = torch.clamp(corrected_ycbcr, 0.0, 1.0)

        # Convert back to RGB
        output_rgb = self.ycbcr_to_rgb(corrected_ycbcr)
        output_rgb = torch.clamp(output_rgb, 0.0, 1.0)

        # Blend with original
        final_output = 0.65 * output_rgb + 0.35 * x

        return final_output, spatial_weights, band_outputs
