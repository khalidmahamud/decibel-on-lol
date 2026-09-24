"""Chroma preservation loss using YCbCr space."""

import torch
import torch.nn as nn


class ChromaPreservationLoss(nn.Module):
    """
    Enhanced loss for color preservation using YCbCr space.

    Separately penalizes luminance and chrominance differences
    to preserve color accuracy.
    """

    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.l2 = nn.MSELoss()

        # RGB to YCbCr conversion coefficients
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

    def rgb_to_ycbcr(self, rgb: torch.Tensor):
        """Convert RGB to YCbCr components."""
        y = (rgb * self.rgb_to_y).sum(dim=1, keepdim=True)
        cb = (rgb * self.rgb_to_cb).sum(dim=1, keepdim=True) + 0.5
        cr = (rgb * self.rgb_to_cr).sum(dim=1, keepdim=True) + 0.5
        return y, cb, cr

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute chroma preservation loss.

        Args:
            pred: Predicted image in [0, 1]
            target: Target image in [0, 1]

        Returns:
            Chroma preservation loss value
        """
        pred_y, pred_cb, pred_cr = self.rgb_to_ycbcr(pred)
        target_y, target_cb, target_cr = self.rgb_to_ycbcr(target)

        # Luminance loss (L1)
        y_loss = self.l1(pred_y, target_y)

        # Chrominance loss (L2)
        cb_loss = self.l2(pred_cb, target_cb)
        cr_loss = self.l2(pred_cr, target_cr)
        chroma_loss = cb_loss + cr_loss

        # Global mean color loss
        pred_mean = pred.mean(dim=[2, 3])
        target_mean = target.mean(dim=[2, 3])
        mean_loss = self.l2(pred_mean, target_mean)

        total_loss = 0.3 * y_loss + 2.0 * chroma_loss + mean_loss

        return total_loss
