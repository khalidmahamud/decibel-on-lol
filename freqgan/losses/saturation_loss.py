"""Saturation loss for encouraging vibrant colors."""

import torch
import torch.nn as nn


class SaturationLoss(nn.Module):
    """
    Loss to encourage vibrant saturation in HSV space.

    Computes the difference between predicted and target saturation
    and value channels in HSV color space.
    """

    def __init__(self):
        super().__init__()
        self.l2 = nn.MSELoss()

    def rgb_to_hsv(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Differentiable RGB to HSV conversion.

        Args:
            rgb: RGB tensor in [0, 1] range

        Returns:
            HSV tensor with channels (H, S, V)
        """
        rgb = torch.clamp(rgb, 0.0, 1.0)
        max_val, max_idx = torch.max(rgb, dim=1, keepdim=True)
        min_val, _ = torch.min(rgb, dim=1, keepdim=True)
        delta = max_val - min_val

        h = torch.zeros_like(max_val)
        s = torch.where(
            max_val > 0,
            delta / (max_val + 1e-8),
            torch.zeros_like(delta)
        )
        v = max_val

        # Hue calculation
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]

        # When max is red
        mask_r = (max_idx == 0) & (delta > 0)
        h = torch.where(mask_r, ((g - b) / (delta + 1e-8)) % 6.0, h)

        # When max is green
        mask_g = (max_idx == 1) & (delta > 0)
        h = torch.where(mask_g, 2.0 + (b - r) / (delta + 1e-8), h)

        # When max is blue
        mask_b = (max_idx == 2) & (delta > 0)
        h = torch.where(mask_b, 4.0 + (r - g) / (delta + 1e-8), h)

        h = h / 6.0

        return torch.cat([h, s, v], dim=1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute saturation loss.

        Args:
            pred: Predicted image in [0, 1]
            target: Target image in [0, 1]

        Returns:
            Saturation loss value
        """
        pred_hsv = self.rgb_to_hsv(pred)
        target_hsv = self.rgb_to_hsv(target)

        # Focus on saturation (S) channel and value (V) for contrast
        s_loss = self.l2(pred_hsv[:, 1:2], target_hsv[:, 1:2])
        v_loss = 1.0 * self.l2(pred_hsv[:, 2:3], target_hsv[:, 2:3])

        return s_loss + v_loss
