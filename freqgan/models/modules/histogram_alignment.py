"""Differentiable histogram alignment using CDF matching."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableHistogramAlignment(nn.Module):
    """
    Differentiable histogram alignment using CDF matching.

    Aligns the color histogram of processed images to reference images
    in a differentiable manner using soft histogram computation.
    """

    def __init__(
        self,
        num_bins: int = 64,
        sigma: float = 0.01,
        transport_reg: float = 0.1
    ):
        """
        Args:
            num_bins: Number of histogram bins
            sigma: Smoothness parameter for soft histogram
            transport_reg: Regularization for optimal transport
        """
        super().__init__()
        self.num_bins = num_bins
        self.sigma = sigma
        self.transport_reg = transport_reg

        self.register_buffer('bin_centers', torch.linspace(0, 1, num_bins))

        # Learnable alignment weights per channel (Y, Cb, Cr)
        self.alignment_weights = nn.Parameter(torch.tensor([0.3, 0.7, 0.7]))

        # Correction strength network
        self.correction_net = nn.Sequential(
            nn.Conv2d(3, 16, 1),
            nn.GELU(),
            nn.Conv2d(16, 3, 1),
            nn.Sigmoid()
        )

        # Color space conversion buffers
        self.register_buffer(
            'rgb_to_y',
            torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'rgb_to_cb',
            torch.tensor([-0.168, -0.331, 0.5]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'rgb_to_cr',
            torch.tensor([0.5, -0.419, -0.081]).view(1, 3, 1, 1)
        )

        self.register_buffer(
            'ycbcr_to_rgb_matrix',
            torch.tensor([
                [1.0, 0.0, 1.402],
                [1.0, -0.344, -0.714],
                [1.0, 1.772, 0.0]
            ]).view(3, 3, 1, 1)
        )

    def rgb_to_ycbcr(self, rgb: torch.Tensor) -> torch.Tensor:
        """Convert RGB to YCbCr with proper clamping."""
        y = (rgb * self.rgb_to_y).sum(dim=1, keepdim=True)
        cb = (rgb * self.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5
        cr = (rgb * self.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5
        return torch.cat([
            torch.clamp(y, 0, 1),
            torch.clamp(cb, 0, 1),
            torch.clamp(cr, 0, 1)
        ], dim=1)

    def ycbcr_to_rgb(self, ycbcr: torch.Tensor) -> torch.Tensor:
        """Convert YCbCr to RGB with proper handling."""
        adjusted = ycbcr.clone()
        adjusted[:, 1:2] = torch.clamp(ycbcr[:, 1:2] - 0.5, -0.5, 0.5)
        adjusted[:, 2:3] = torch.clamp(ycbcr[:, 2:3] - 0.5, -0.5, 0.5)

        rgb = F.conv2d(adjusted, self.ycbcr_to_rgb_matrix.to(ycbcr.device))
        return torch.clamp(rgb, 0.0, 1.0)

    def compute_soft_histogram(
        self,
        values: torch.Tensor,
        bin_centers: torch.Tensor,
        sigma: float
    ) -> torch.Tensor:
        """Compute differentiable soft histogram using Gaussian kernels."""
        values = torch.clamp(values, 0.0, 1.0)
        values_flat = values.view(values.shape[0], -1, 1)
        bin_centers = bin_centers.view(1, 1, -1)

        distances = torch.abs(values_flat - bin_centers)
        soft_assignments = torch.exp(-distances**2 / (2 * sigma**2))
        histogram = soft_assignments.sum(dim=1)
        histogram = histogram / (histogram.sum(dim=1, keepdim=True) + 1e-8)

        return histogram

    def differentiable_cdf_matching(
        self,
        source_channel: torch.Tensor,
        target_hist: torch.Tensor,
        source_hist: torch.Tensor
    ) -> torch.Tensor:
        """True differentiable histogram matching using CDF mapping."""
        B, C, H, W = source_channel.shape

        source_flat = source_channel.view(B, -1)

        bin_centers = self.bin_centers.view(1, 1, -1)
        source_flat_exp = source_flat.unsqueeze(-1)

        distances = torch.abs(source_flat_exp - bin_centers)
        soft_assign = torch.exp(-distances**2 / (2 * self.sigma**2))
        soft_assign = soft_assign / (soft_assign.sum(dim=-1, keepdim=True) + 1e-8)

        # Compute CDFs
        source_cdf = torch.cumsum(source_hist, dim=1)
        target_cdf = torch.cumsum(target_hist, dim=1)

        # Map pixels through CDF
        pixel_quantiles = (soft_assign * source_cdf.unsqueeze(1)).sum(dim=-1)
        pixel_quantiles = torch.clamp(pixel_quantiles, 0.0, 1.0)

        quantile_exp = pixel_quantiles.unsqueeze(-1)
        target_cdf_exp = target_cdf.unsqueeze(1)

        cdf_distances = torch.abs(quantile_exp - target_cdf_exp)
        interp_weights = torch.exp(-cdf_distances / (2 * self.sigma**2))
        interp_weights = interp_weights / (interp_weights.sum(dim=-1, keepdim=True) + 1e-8)

        bin_centers_exp = self.bin_centers.unsqueeze(0).unsqueeze(0)
        mapped_values = (interp_weights * bin_centers_exp).sum(dim=-1)

        # Apply correction with strength factor
        corrections = mapped_values - source_flat
        corrected_flat = source_flat + 0.7 * corrections
        corrected_flat = torch.clamp(corrected_flat, 0.0, 1.0)

        corrected_channel = corrected_flat.view(B, C, H, W)

        return corrected_channel

    def forward(
        self,
        processed_rgb: torch.Tensor,
        reference_rgb: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply differentiable histogram alignment to preserve color distributions.

        Args:
            processed_rgb: Processed image in [0, 1], shape (B, 3, H, W)
            reference_rgb: Reference image in [0, 1], shape (B, 3, H, W)

        Returns:
            Histogram-aligned image tensor
        """
        # Convert to YCbCr
        processed_ycbcr = self.rgb_to_ycbcr(processed_rgb)
        reference_ycbcr = self.rgb_to_ycbcr(reference_rgb)

        # Compute adaptive correction strength
        correction_strength = self.correction_net(processed_rgb)
        correction_strength = correction_strength.mean(dim=[2, 3], keepdim=True)

        aligned_channels = []

        for ch in range(3):
            processed_ch = processed_ycbcr[:, ch:ch+1]
            reference_ch = reference_ycbcr[:, ch:ch+1]

            # Compute histograms
            processed_hist = self.compute_soft_histogram(
                processed_ch, self.bin_centers, self.sigma
            )
            reference_hist = self.compute_soft_histogram(
                reference_ch, self.bin_centers, self.sigma
            )

            # Apply CDF matching
            aligned_ch = self.differentiable_cdf_matching(
                processed_ch, reference_hist, processed_hist
            )

            # Blend based on learnable weights
            weight = self.alignment_weights[ch] * correction_strength[:, ch:ch+1]
            final_ch = (1 - weight) * processed_ch + weight * aligned_ch

            aligned_channels.append(final_ch)

        aligned_ycbcr = torch.cat(aligned_channels, dim=1)
        aligned_ycbcr = torch.clamp(aligned_ycbcr, 0.0, 1.0)
        aligned_rgb = self.ycbcr_to_rgb(aligned_ycbcr)

        return aligned_rgb
