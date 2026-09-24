"""LPIPS-based perceptual loss."""

import torch
import torch.nn as nn

# Try to import LPIPS
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False


def ensure_rgb_channels(x: torch.Tensor) -> torch.Tensor:
    """Ensure tensor has 3 channels."""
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


class LPIPSPerceptualLoss(nn.Module):
    """
    LPIPS-based perceptual loss for better perceptual quality assessment.

    Uses a pre-trained network to measure perceptual similarity.
    """

    def __init__(self, net: str = 'alex', use_gpu: bool = True):
        """
        Args:
            net: Network backbone ('alex', 'vgg', 'squeeze')
            use_gpu: Whether to use GPU
        """
        super().__init__()

        if LPIPS_AVAILABLE:
            self.lpips = lpips.LPIPS(net=net)
            self.lpips.eval()
            for param in self.lpips.parameters():
                param.requires_grad = False
        else:
            self.lpips = None
            print("Warning: LPIPS not available. Install with: pip install lpips")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute LPIPS perceptual loss.

        Args:
            pred: Predicted image in [0, 1] or [-1, 1]
            target: Target image in [0, 1] or [-1, 1]

        Returns:
            LPIPS distance value
        """
        if self.lpips is None:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)

        # Normalize to [-1, 1] if needed
        if pred.min() >= 0 and pred.max() <= 1:
            pred_norm = pred * 2.0 - 1.0
        else:
            pred_norm = torch.clamp(pred, -1.0, 1.0)

        if target.min() >= 0 and target.max() <= 1:
            target_norm = target * 2.0 - 1.0
        else:
            target_norm = torch.clamp(target, -1.0, 1.0)

        pred_norm = ensure_rgb_channels(pred_norm)
        target_norm = ensure_rgb_channels(target_norm)

        with torch.no_grad() if not self.training else torch.enable_grad():
            lpips_dist = self.lpips(pred_norm, target_norm)

        return lpips_dist.mean()
