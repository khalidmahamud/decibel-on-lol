"""The global stage of DDA-LFNet as a front-end for another enhancement backbone.

The front-end brightens the input exactly as DDA-LFNet's global stage does -- predicted target distribution of the
illumination layer imposed by histogram specification, global chroma transform, and the resulting gain transferred
to the detail bands and chroma -- and hands the pre-enhanced image to the backbone, which restores it. Without a
local stage, the gain is transferred in full; attenuating it where it would amplify noise is left to the backbone.

    front = GlobalFrontEnd()
    out = front(x)                       # out['pre']: pre-enhanced RGB; out['target_dist']: predicted distribution
    y = backbone(out['pre'])
    loss = l1(y, gt) + front.distribution_loss(out, gt)
"""
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .color import LaplacianSplit, rgb_to_ycbcr, ycbcr_to_rgb
from .tone import DistributionPredictor, cdf_knots, histogram, specify


class GlobalFrontEnd(nn.Module):
    def __init__(self, num_bands: int = 3, num_bins: int = 64, predictor_width: int = 32, predictor_size: int = 128,
                 max_gain: float = 20.0, gain_eps: float = 0.01):
        super().__init__()
        self.max_gain, self.gain_eps = max_gain, gain_eps
        self.split = LaplacianSplit(num_bands)
        self.predictor = DistributionPredictor(num_bins, width=predictor_width, size=predictor_size)

    def _base(self, rgb: torch.Tensor) -> torch.Tensor:
        return self.split(rgb_to_ycbcr(rgb)[:, :1])[-1]

    def forward(self, x: torch.Tensor, teacher: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """x: RGB in [0, 1], (B, 3, H, W). ``teacher`` optionally replaces the predicted global parameters
        (keys 'target_dist', 'chroma_matrix', 'chroma_offset'), e.g. a user-chosen target distribution."""
        h, w = x.shape[-2:]
        x_pad = F.pad(x, (0, -w % 4, 0, -h % 4), mode='replicate')
        ycbcr = rgb_to_ycbcr(x_pad)
        y, chroma = ycbcr[:, :1], ycbcr[:, 1:] - 0.5
        *details, base = self.split(y)
        k = self.predictor.num_bins
        target, matrix, offset = self.predictor(x_pad, base, histogram(base, k))[:3]
        used = {'target_dist': target, 'chroma_matrix': matrix, 'chroma_offset': offset}
        if teacher is not None:
            used.update({key: teacher[key] for key in used if key in teacher})

        base_out = specify(base, used['target_dist'])
        gain = ((base_out + self.gain_eps) / (base.clamp_min(0) + self.gain_eps)).clamp(max=self.max_gain)
        chroma = torch.einsum('bij,bjhw->bihw', used['chroma_matrix'], chroma) + used['chroma_offset'][:, :, None, None]
        y_pre = base_out + gain * sum(details)
        pre = ycbcr_to_rgb(torch.cat([y_pre, gain * chroma + 0.5], dim=1)).clamp(0, 1)
        crop = (..., slice(0, h), slice(0, w))
        return {'pre': pre[crop], 'target_dist': target, 'chroma_matrix': matrix, 'chroma_offset': offset,
                'base_out': base_out[crop], 'gain': gain[crop]}

    def distribution_loss(self, out: Dict[str, torch.Tensor], gt: torch.Tensor) -> torch.Tensor:
        """L1 distance between the CDF knots of the predicted distribution and of the reference's illumination layer
        (the 1-Wasserstein term of DDA-LFNet's loss)."""
        h, w = gt.shape[-2:]
        base = self._base(F.pad(gt, (0, -w % 4, 0, -h % 4), mode='replicate'))
        k = self.predictor.num_bins
        return (cdf_knots(out['target_dist']) - cdf_knots(histogram(base, k) + 1e-6)).abs().mean()
