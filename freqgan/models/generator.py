"""Generator architecture with frequency decomposition."""

import torch
import torch.nn as nn

from .modules import (
    FrequencyDecomposition,
    PerceptualModule,
    LocalColorCorrection,
    DifferentiableHistogramAlignment,
)


class ResidualBlock(nn.Module):
    """Residual block with dilation for larger receptive field."""

    def __init__(
        self,
        channels: int,
        dropout: float = 0.03,
        use_dilation: bool = False
    ):
        """
        Args:
            channels: Number of input/output channels
            dropout: Dropout probability
            use_dilation: Whether to use dilated convolution
        """
        super().__init__()
        dilation = 2 if use_dilation else 1
        padding = 2 if use_dilation else 1

        self.conv1 = nn.Conv2d(channels, channels, 3, 1, padding=1, bias=False)
        self.conv2 = nn.Conv2d(
            channels, channels, 3, 1,
            dilation=dilation, padding=padding, bias=False
        )
        norm_groups = min(8, max(1, channels // 8))
        self.norm1 = nn.GroupNorm(norm_groups, channels)
        self.norm2 = nn.GroupNorm(norm_groups, channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection."""
        residual = x
        out = self.activation(self.norm1(self.conv1(x)))
        out = self.dropout(out)
        out = self.norm2(self.conv2(out))
        return self.activation(out + residual)


class ChannelAttention(nn.Module):
    """Channel attention module."""

    def __init__(self, channels: int, reduction: int = 16):
        """
        Args:
            channels: Number of input channels
            reduction: Channel reduction ratio
        """
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, max(channels // reduction, 8), 1, bias=False),
            nn.GELU(),
            nn.Conv2d(max(channels // reduction, 8), channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply channel attention."""
        return x * self.fc(self.avg_pool(x))


class Generator(nn.Module):
    """
    Enhanced generator with global context and improved color preservation.

    Uses frequency decomposition, encoder-decoder architecture with skip
    connections, and multiple color correction modules.
    """

    def __init__(self, num_bands: int = 3):
        """
        Args:
            num_bands: Number of frequency bands for decomposition
        """
        super().__init__()

        # Frequency decomposition module
        self.freq_decomp = FrequencyDecomposition(num_bands)

        # Encoder
        self.encoder1 = nn.Sequential(
            nn.Conv2d(3, 64, 7, 1, 3, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )

        self.encoder2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, 2, 1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
        )

        # Middle layers with dilation for larger receptive field
        self.middle = nn.Sequential(
            ResidualBlock(128, use_dilation=True),
            ChannelAttention(128),
            ResidualBlock(128),
        )

        # Global context module for better generalization
        self.global_stats = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(128, 128, 1),
            nn.GELU(),
            nn.Conv2d(128, 128, 1),
        )

        # Decoder
        self.decoder1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )

        self.decoder2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 32, 3, 1, 1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 3, 3, 1, 1),
            nn.Sigmoid()
        )

        # Color correction modules
        self.perceptual = PerceptualModule()
        self.color_correction = LocalColorCorrection()
        self.histogram_alignment = DifferentiableHistogramAlignment(
            num_bins=64, sigma=0.02
        )

    def forward(self, x: torch.Tensor) -> dict:
        """
        Forward pass.

        Args:
            x: Input tensor in [0, 1] range, shape (B, 3, H, W)

        Returns:
            Dictionary containing:
                - enhanced: Final output in [-1, 1] range
                - freq_processed: Frequency-processed intermediate
                - band_weights: Frequency band weights
                - band_components: Individual band outputs
                - blend_weight: Perceptual blending weights
                - histogram_aligned: Final output in [0, 1] range
        """
        original = x

        # Frequency decomposition
        freq_processed, band_weights, band_components = self.freq_decomp(x)

        # Encode
        enc1 = self.encoder1(freq_processed)
        enc2 = self.encoder2(enc1)

        # Middle with global context
        middle = self.middle(enc2)
        global_feat = self.global_stats(enc2)
        middle = middle + global_feat  # Broadcast add

        # Decode with skip connection
        dec1 = self.decoder1(middle)
        dec1_combined = torch.cat([dec1, enc1], dim=1)
        output = self.decoder2(dec1_combined)

        # Color enhancement
        enhanced, blend_weight = self.perceptual(output, original)
        color_corrected = self.color_correction(enhanced, original)

        # Blend with original
        output_rgb = 0.85 * color_corrected + 0.15 * original

        # Histogram alignment
        final_output = self.histogram_alignment(output_rgb, original)

        # Convert to [-1, 1] for discriminator
        final_output_normalized = final_output * 2.0 - 1.0

        return {
            "enhanced": final_output_normalized,
            "freq_processed": freq_processed,
            "band_weights": band_weights,
            "band_components": band_components,
            "blend_weight": blend_weight,
            "histogram_aligned": final_output,
        }
