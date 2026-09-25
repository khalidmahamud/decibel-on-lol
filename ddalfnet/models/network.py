"""DDA-LFNet: distribution alignment in a decoupled luminance-frequency space."""

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .color import LaplacianSplit, rgb_to_ycbcr, ycbcr_to_rgb
from .tone import DistributionPredictor, histogram, specify


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, 1, dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class LocalNet(nn.Module):
    """Encoder-context-decoder that predicts per-pixel modulation maps."""

    def __init__(self, in_channels: int, out_channels: int, width: int = 32):
        super().__init__()
        w1, w2, w3 = width, 2 * width, 4 * width

        def conv(cin, cout, k=3, stride=1):
            return nn.Sequential(
                nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
                nn.GroupNorm(8, cout),
                nn.GELU(),
            )

        def up(cin, cout):
            return nn.Sequential(
                nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False),
                nn.GroupNorm(8, cout),
                nn.GELU(),
            )

        self.encoder1 = conv(in_channels, w1, k=7)          # full resolution
        self.encoder2 = conv(w1, w2, stride=2)              # 1/2
        self.encoder3 = conv(w2, w3, stride=2)              # 1/4
        self.middle = nn.Sequential(
            ResidualBlock(w3, dilation=2),
            ChannelAttention(w3),
            ResidualBlock(w3),
        )
        self.global_context = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(w3, w3, 1),
            nn.GELU(),
            nn.Conv2d(w3, w3, 1),
        )
        self.up2 = up(w3, w2)
        self.decoder2 = conv(2 * w2, w2)
        self.up1 = up(w2, w1)
        self.decoder1 = conv(2 * w1, w1)
        self.head = nn.Conv2d(w1, out_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input height and width must be multiples of 4."""
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        m = self.middle(e3) + self.global_context(e3)
        d2 = self.decoder2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.decoder1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class DDALFNet(nn.Module):
    """Low-light enhancement by distribution alignment of the illumination layer.

    1. RGB -> fixed YCbCr; Y is split into detail bands and a smooth base layer.
    2. A predicted target distribution brightens the base layer by histogram
       specification (a monotone global tone curve); a predicted global 2x2
       chroma transform corrects the colour balance.
    3. The resulting base gain is transferred to the detail bands and chroma,
       each attenuated per pixel by LocalNet to control noise amplification,
       plus bounded luminance/chroma corrections.

    With ``chroma_split=True`` chroma is decomposed like luminance, so the gain
    is transferred to the smooth chroma layer and each chroma detail band gets
    its own attenuation (low-light chroma noise is mostly high-frequency).
    """

    def __init__(
        self,
        num_bands: int = 3,
        num_bins: int = 64,
        width: int = 32,
        max_gain: float = 20.0,
        gain_eps: float = 0.01,
        chroma_split: bool = False,
    ):
        super().__init__()
        self.num_details = num_bands - 1
        self.max_gain = max_gain
        self.gain_eps = gain_eps
        self.chroma_split = chroma_split
        self.split = LaplacianSplit(num_bands)
        self.predictor = DistributionPredictor(num_bins)
        # outputs: detail gains, chroma (base) gain, dCb, dCr, dY[, chroma detail gains]
        n_out = self.num_details + 4 + (self.num_details if chroma_split else 0)
        self.local = LocalNet(in_channels=6, out_channels=n_out, width=width)

        last = self.local.head
        nn.init.normal_(last.weight, std=1e-3)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            # start with detail gains of 1.0 (= 1.5 * sigmoid(ln 2)) and chroma gain 1.0 (= 2 * sigmoid(0))
            last.bias[:self.num_details] = math.log(2.0)
            if chroma_split:
                last.bias[self.num_details + 4:] = math.log(2.0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x: RGB in [0, 1], (B, 3, H, W), any H and W."""
        h, w = x.shape[-2:]
        x_pad = F.pad(x, (0, -w % 4, 0, -h % 4), mode='replicate')

        ycbcr = rgb_to_ycbcr(x_pad)
        y, chroma = ycbcr[:, :1], ycbcr[:, 1:] - 0.5
        *details, base = self.split(y)

        target, chroma_matrix, chroma_offset = self.predictor(
            x_pad, base, histogram(base, self.predictor.num_bins))
        chroma = torch.einsum('bij,bjhw->bihw', chroma_matrix, chroma) + chroma_offset[:, :, None, None]
        base_out = specify(base, target)
        gain = ((base_out + self.gain_eps) / (base.clamp_min(0) + self.gain_eps)).clamp(max=self.max_gain)

        feats = torch.cat([x_pad, y, base_out, gain.log() / math.log(self.max_gain)], dim=1)
        o = self.local(feats)
        nd = self.num_details
        detail_gain = 1.5 * torch.sigmoid(o[:, :nd])
        chroma_gain = 2.0 * torch.sigmoid(o[:, nd:nd + 1])
        d_chroma = 0.2 * torch.tanh(o[:, nd + 1:nd + 3])
        d_y = 0.2 * torch.tanh(o[:, nd + 3:nd + 4])

        y_out = base_out + gain * sum(detail_gain[:, i:i + 1] * d for i, d in enumerate(details)) + d_y
        if self.chroma_split:
            b, _, hh, ww = chroma.shape
            *c_details, c_base = [c.view(b, 2, hh, ww) for c in self.split(chroma.reshape(b * 2, 1, hh, ww))]
            c_detail_gain = 1.5 * torch.sigmoid(o[:, nd + 4:])
            chroma_out = gain * (chroma_gain * c_base
                                 + sum(c_detail_gain[:, i:i + 1] * d for i, d in enumerate(c_details))) + d_chroma
        else:
            chroma_out = chroma_gain * gain * chroma + d_chroma
        rgb = ycbcr_to_rgb(torch.cat([y_out, chroma_out + 0.5], dim=1)).clamp(0, 1)

        crop = (..., slice(0, h), slice(0, w))
        return {
            'output': rgb[crop],
            'target_dist': target,
            'chroma_matrix': chroma_matrix,
            'chroma_offset': chroma_offset,
            'base': base[crop],
            'base_out': base_out[crop],
            'gain': gain[crop],
        }
