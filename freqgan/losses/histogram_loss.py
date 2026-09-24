"""Histogram loss using Wasserstein distance."""

import torch
import torch.nn as nn


class HistogramLoss(nn.Module):
    """
    Histogram loss using Wasserstein distance for better stability.

    Computes soft histograms in YCbCr space and measures the
    Earth Mover's Distance between them.
    """

    def __init__(self, num_bins: int = 32, sigma: float = 0.02):
        """
        Args:
            num_bins: Number of histogram bins
            sigma: Smoothness parameter for soft histogram
        """
        super().__init__()
        self.num_bins = num_bins
        self.sigma = sigma
        self.register_buffer('bin_centers', torch.linspace(0, 1, num_bins))

        # Color conversion coefficients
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

    def compute_soft_histogram(self, values: torch.Tensor) -> torch.Tensor:
        """Compute differentiable soft histogram."""
        values = torch.clamp(values, 0.0, 1.0)
        values_flat = values.view(values.shape[0], -1, 1)
        bin_centers = self.bin_centers.view(1, 1, -1)
        distances = torch.abs(values_flat - bin_centers)
        soft_assignments = torch.exp(-distances**2 / (2 * self.sigma**2))
        histogram = soft_assignments.sum(dim=1)
        return histogram / (histogram.sum(dim=1, keepdim=True) + 1e-8)

    def wasserstein_distance(
        self,
        hist1: torch.Tensor,
        hist2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute 1-Wasserstein distance (Earth Mover's Distance) between histograms.
        """
        cdf1 = torch.cumsum(hist1, dim=1)
        cdf2 = torch.cumsum(hist2, dim=1)
        return torch.mean(torch.abs(cdf1 - cdf2))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute histogram loss.

        Args:
            pred: Predicted image in [0, 1]
            target: Target image in [0, 1]

        Returns:
            Histogram loss value
        """
        # Convert to YCbCr
        pred_y = torch.clamp(
            (pred * self.rgb_to_y).sum(dim=1, keepdim=True), 0, 1
        )
        pred_cb = torch.clamp(
            (pred * self.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5, 0, 1
        )
        pred_cr = torch.clamp(
            (pred * self.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5, 0, 1
        )

        target_y = torch.clamp(
            (target * self.rgb_to_y).sum(dim=1, keepdim=True), 0, 1
        )
        target_cb = torch.clamp(
            (target * self.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5, 0, 1
        )
        target_cr = torch.clamp(
            (target * self.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5, 0, 1
        )

        total_loss = 0.0
        channel_weights = [0.5, 1.0, 1.0]  # Y, Cb, Cr weights

        for pred_ch, target_ch, weight in zip(
            [pred_y, pred_cb, pred_cr],
            [target_y, target_cb, target_cr],
            channel_weights
        ):
            pred_hist = self.compute_soft_histogram(pred_ch)
            target_hist = self.compute_soft_histogram(target_ch)
            w_dist = self.wasserstein_distance(pred_hist, target_hist)
            total_loss += weight * w_dist

        return total_loss
