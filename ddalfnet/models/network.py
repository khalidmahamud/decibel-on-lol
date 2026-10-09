"""DDA-LFNet: distribution alignment in a decoupled luminance-frequency space."""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .color import LaplacianSplit, rgb_to_ycbcr, ycbcr_to_rgb
from .tone import (DensePredictor, DistributionPredictor, grid_shape, histogram, local_specify, specify,
                   tile_histograms, apply_cdf, cdf_knots, soft_histogram)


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

    def __init__(self, in_channels: int, out_channels: int, width: int = 32, exposure_head: bool = False):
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
        # optional scalar log-exposure correction from the pooled full-resolution context
        self.exposure_head = nn.Linear(w3, 1) if exposure_head else None
        if exposure_head:
            nn.init.zeros_(self.exposure_head.weight)
            nn.init.zeros_(self.exposure_head.bias)

    def forward(self, x: torch.Tensor):
        """Input height and width must be multiples of 4. Returns the modulation maps, and
        also a (B,) log-exposure correction when the exposure head is enabled."""
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        context = self.global_context(e3)
        m = self.middle(e3) + context
        d2 = self.decoder2(torch.cat([self.up2(m), e2], dim=1))
        d1 = self.decoder1(torch.cat([self.up1(d2), e1], dim=1))
        maps = self.head(d1)
        if self.exposure_head is None:
            return maps
        return maps, self.exposure_head(context.flatten(1))[:, 0]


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

    LOG_GAMMA_MIN, LOG_GAMMA_MAX = -3.0, 1.0   # gamma stage: gamma in [0.05, 2.72]

    def __init__(
        self,
        num_bands: int = 3,
        num_bins: int = 64,
        width: int = 32,
        max_gain: float = 20.0,
        gain_eps: float = 0.01,
        chroma_split: bool = False,
        tile_size: int = 0,
        local_input: str = 'raw',
        predictor_size: int = 128,
        predictor_width: int = 32,
        predictor_keep_aspect: bool = False,
        predictor_extra_blocks: int = 0,
        exposure_refine: bool = False,
        predictor_mode: str = 'hist',
        gain_transfer: bool = True,
        chroma_transform: bool = True,
        zero_mean_dy: bool = False,
    ):
        super().__init__()
        # zero_mean_dy: the luminance correction dY has zero mean over each image, so it reshapes the illumination
        # locally but cannot shift the image's overall level (for single-pass brightness control)
        self.zero_mean_dy = zero_mean_dy
        self.num_details = num_bands - 1
        self.max_gain = max_gain
        self.gain_eps = gain_eps
        self.chroma_split = chroma_split
        # 0: one global target distribution; > 0: a grid of tiles of about this many pixels
        self.tile_size = tile_size
        # 'raw': the local stage sees the low-light input;
        # 'lit': it sees the preliminary brightened image (pure gain transfer) instead
        if local_input not in ('raw', 'lit'):
            raise ValueError("local_input must be 'raw' or 'lit'")
        self.local_input = local_input
        self.split = LaplacianSplit(num_bands)
        # 'hist': regress the target distribution; 'dense': histogram of a densely supervised
        # coarse reference-illumination map (DensePredictor)
        # 'curve' (ablation): the predicted masses define the tone curve directly (cumulative increments),
        # instead of a target distribution reached by histogram specification
        # 'gamma' (ablation): one predicted number, a global power curve B ** gamma on the illumination layer
        if predictor_mode not in ('hist', 'dense', 'curve', 'gamma'):
            raise ValueError("predictor_mode must be 'hist', 'dense', 'curve' or 'gamma'")
        if predictor_mode == 'gamma' and tile_size > 0:
            raise ValueError('the gamma stage is global only')
        self.predictor_mode = predictor_mode
        # ablations: gain_transfer=False keeps details and chroma at the input scale (no gain);
        # chroma_transform=False fixes the global chroma transform to the identity
        self.gain_transfer = gain_transfer
        self.chroma_transform = chroma_transform
        if predictor_mode == 'dense' and tile_size > 0:
            raise ValueError('the dense predictor supports global distributions only')
        self.predictor = DensePredictor(num_bins, width=predictor_width) if predictor_mode == 'dense' else \
            DistributionPredictor(num_bins, width=predictor_width, size=predictor_size,
                                  tiled=tile_size > 0, keep_aspect=predictor_keep_aspect,
                                  extra_blocks=predictor_extra_blocks)
        # outputs: detail gains, chroma (base) gain, dCb, dCr, dY[, chroma detail gains]
        n_out = self.num_details + 4 + (self.num_details if chroma_split else 0)
        # exposure_refine: the local stage, which sees the full-resolution image and is trained by the
        # pixel losses, also predicts a bounded global exposure factor exp(0.5 tanh(c)) on the output
        self.exposure_refine = exposure_refine
        self.local = LocalNet(in_channels=6, out_channels=n_out, width=width, exposure_head=exposure_refine)

        last = self.local.head
        nn.init.normal_(last.weight, std=1e-3)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            # start with detail gains of 1.0 (= 1.5 * sigmoid(ln 2)) and chroma gain 1.0 (= 2 * sigmoid(0))
            last.bias[:self.num_details] = math.log(2.0)
            if chroma_split:
                last.bias[self.num_details + 4:] = math.log(2.0)

    # ------------------------------------------------------------------ helpers
    def _gain(self, base: torch.Tensor, base_out: torch.Tensor) -> torch.Tensor:
        return ((base_out + self.gain_eps) / (base.clamp_min(0) + self.gain_eps)).clamp(max=self.max_gain)

    def _grid(self, base: torch.Tensor):
        return grid_shape(base.shape[-2], base.shape[-1], self.tile_size) if self.tile_size else None

    def _specify(self, base: torch.Tensor, target: torch.Tensor, grid) -> torch.Tensor:
        return specify(base, target) if grid is None else local_specify(base, target, *grid)

    @staticmethod
    def _power(base: torch.Tensor, log_gamma: torch.Tensor) -> torch.Tensor:
        return base.clamp(1e-4, 1) ** log_gamma.exp().view(-1, 1, 1, 1)

    def _fit_log_gamma(self, base: torch.Tensor, gt_base: torch.Tensor, iters: int = 40) -> torch.Tensor:
        """log gamma (within the range the gamma stage can represent) with mean(base ** gamma) = mean(gt_base)"""
        target = gt_base.clamp(0, 1).mean(dim=(1, 2, 3))
        lo = torch.full_like(target, self.LOG_GAMMA_MIN)
        hi = torch.full_like(target, self.LOG_GAMMA_MAX)
        for _ in range(iters):   # the mean falls as gamma grows
            mid = (lo + hi) / 2
            brighter = self._power(base, mid).mean(dim=(1, 2, 3)) > target
            lo, hi = torch.where(brighter, mid, lo), torch.where(brighter, hi, mid)
        return (lo + hi) / 2

    def _smooth(self, c: torch.Tensor) -> torch.Tensor:
        """Blur each channel with the finest Gaussian of the Laplacian split."""
        b, ch, h, w = c.shape
        return self.split.blur(c.reshape(b * ch, 1, h, w), 0).view(b, ch, h, w)

    @torch.no_grad()
    def global_targets(self, x: torch.Tensor, gt: torch.Tensor, ridge: float = 1e-2) -> Dict[str, torch.Tensor]:
        """Closed-form global parameters that best explain ``gt`` from ``x``.

        * target_dist: histogram of the ground truth's base layer, i.e. the
          distribution the global stage should produce;
        * chroma_matrix, chroma_offset: ridge-regularised least-squares fit of
          the ground-truth chroma as ``gain * (A c + b)`` on smoothed chroma,
          clamped to the range the predictor can represent.
        """
        h, w = x.shape[-2:]
        pad = (0, -w % 4, 0, -h % 4)
        x_pad, gt_pad = F.pad(x, pad, mode='replicate'), F.pad(gt, pad, mode='replicate')
        yc, gtc = rgb_to_ycbcr(x_pad), rgb_to_ycbcr(gt_pad)
        base, gt_base = self.split(yc[:, :1])[-1], self.split(gtc[:, :1])[-1]

        k = self.predictor.num_bins
        grid = self._grid(base)
        target = (histogram(gt_base, k) if grid is None else tile_histograms(gt_base, *grid, k)) + 1e-6
        target = target / target.sum(dim=-1, keepdim=True)
        extra = {}
        if self.predictor_mode == 'gamma':
            extra['log_gamma'] = self._fit_log_gamma(base, gt_base)
            gain = self._gain(base, self._power(base, extra['log_gamma']))
        else:
            gain = self._gain(base, self._specify(base, target, grid))

        c_in = self._smooth(yc[:, 1:] - 0.5).flatten(2)                # (B, 2, N)
        c_gt = self._smooth(gtc[:, 1:] - 0.5).flatten(2).transpose(1, 2)  # (B, N, 2)
        g = gain.flatten(2)                                            # (B, 1, N)
        X = torch.cat([g * c_in, g], dim=1).transpose(1, 2)            # (B, N, 3)
        theta0 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], device=x.device, dtype=x.dtype)
        xtx = X.transpose(1, 2) @ X
        lam = ridge * xtx.diagonal(dim1=1, dim2=2).mean(dim=1).clamp_min(1e-8)[:, None, None]
        eye = torch.eye(3, device=x.device, dtype=x.dtype)
        theta = torch.linalg.solve(xtx + lam * eye, X.transpose(1, 2) @ c_gt + lam * theta0)  # (B, 3, 2)

        eye2 = torch.eye(2, device=x.device, dtype=x.dtype)
        matrix = theta[:, :2, :].transpose(1, 2)
        matrix = eye2 + (matrix - eye2).clamp(-0.49, 0.49)
        offset = theta[:, 2, :].clamp(-0.099, 0.099)
        return {'target_dist': target, 'chroma_matrix': matrix, 'chroma_offset': offset, **extra}

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor, teacher: Optional[Dict[str, torch.Tensor]] = None,
                detach_predictor: bool = False) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: RGB in [0, 1], (B, 3, H, W), any H and W.
            teacher: optional global parameters to use instead of the predicted
                ones (keys as returned by :meth:`global_targets`). An optional
                boolean ``mask`` (B,) selects which samples use them.
            detach_predictor: block gradients from the image into the predictor
                (it is then trained only by its own parameter losses).

        The returned ``target_dist`` / ``chroma_*`` are always the predictions.
        """
        h, w = x.shape[-2:]
        x_pad = F.pad(x, (0, -w % 4, 0, -h % 4), mode='replicate')

        ycbcr = rgb_to_ycbcr(x_pad)
        y, chroma = ycbcr[:, :1], ycbcr[:, 1:] - 0.5
        *details, base = self.split(y)

        k = self.predictor.num_bins
        grid = self._grid(base)
        pred = self.predictor(
            x_pad, base, histogram(base, k),
            tile_hist=None if grid is None else tile_histograms(base, *grid, k), grid=grid)
        target, chroma_matrix, chroma_offset = pred[:3]
        illum_map = pred[3] if len(pred) > 3 else None
        used = {'target_dist': target, 'chroma_matrix': chroma_matrix, 'chroma_offset': chroma_offset}
        if self.predictor_mode == 'gamma':
            # the first output of the predictor's head, bounded to the representable range of log gamma
            mid, half = (self.LOG_GAMMA_MAX + self.LOG_GAMMA_MIN) / 2, (self.LOG_GAMMA_MAX - self.LOG_GAMMA_MIN) / 2
            used['log_gamma'] = mid + half * torch.tanh(self.predictor.last_logits[:, 0])
        if detach_predictor:
            used = {k: v.detach() for k, v in used.items()}
        if teacher is not None:
            mask = teacher.get('mask')
            for key in used:
                if mask is None:
                    used[key] = teacher[key]
                else:
                    m = mask.view(-1, *([1] * (used[key].dim() - 1))).to(used[key].dtype)
                    used[key] = m * teacher[key] + (1 - m) * used[key]

        if self.chroma_transform:
            chroma = (torch.einsum('bij,bjhw->bihw', used['chroma_matrix'], chroma)
                      + used['chroma_offset'][:, :, None, None])
        if self.predictor_mode == 'curve':
            base_out = apply_cdf(base, cdf_knots(used['target_dist']))       # the masses ARE the curve
            target = soft_histogram(base_out, k)                             # supervise the realised distribution
        elif self.predictor_mode == 'gamma':
            base_out = self._power(base, used['log_gamma'])
            target = soft_histogram(base_out, k)                             # supervise the realised distribution
        else:
            base_out = self._specify(base, used['target_dist'], grid)
        gain = self._gain(base, base_out)
        transfer = gain if self.gain_transfer else torch.ones_like(gain)

        log_gain = gain.log() / math.log(self.max_gain)
        if self.local_input == 'lit':
            # preliminary result: global exposure/colour applied, full gain on details and chroma
            y_pre = base_out + gain * sum(details)
            rgb_pre = ycbcr_to_rgb(torch.cat([y_pre, gain * chroma + 0.5], dim=1)).clamp(0, 1)
            feats = torch.cat([rgb_pre, y_pre.clamp(0, 1), base_out, log_gain], dim=1)
        else:
            feats = torch.cat([x_pad, y, base_out, log_gain], dim=1)
        o = self.local(feats)
        if self.exposure_refine:
            o, log_exposure = o
            log_exposure = 0.5 * torch.tanh(log_exposure)
        nd = self.num_details
        detail_gain = 1.5 * torch.sigmoid(o[:, :nd])
        chroma_gain = 2.0 * torch.sigmoid(o[:, nd:nd + 1])
        d_chroma = 0.2 * torch.tanh(o[:, nd + 1:nd + 3])
        d_y = 0.2 * torch.tanh(o[:, nd + 3:nd + 4])
        if self.zero_mean_dy:
            d_y = d_y - d_y[..., :h, :w].mean(dim=(2, 3), keepdim=True)

        y_out = base_out + transfer * sum(detail_gain[:, i:i + 1] * d for i, d in enumerate(details)) + d_y
        if self.chroma_split:
            b, _, hh, ww = chroma.shape
            *c_details, c_base = [c.view(b, 2, hh, ww) for c in self.split(chroma.reshape(b * 2, 1, hh, ww))]
            c_detail_gain = 1.5 * torch.sigmoid(o[:, nd + 4:])
            chroma_out = transfer * (chroma_gain * c_base
                                 + sum(c_detail_gain[:, i:i + 1] * d for i, d in enumerate(c_details))) + d_chroma
        else:
            chroma_out = chroma_gain * transfer * chroma + d_chroma
        if self.exposure_refine:
            factor = log_exposure.exp().view(-1, 1, 1, 1)
            y_out, chroma_out = y_out * factor, chroma_out * factor
        rgb = ycbcr_to_rgb(torch.cat([y_out, chroma_out + 0.5], dim=1)).clamp(0, 1)

        crop = (..., slice(0, h), slice(0, w))
        return {
            'output': rgb[crop],
            'target_dist': target,
            'grid': grid,
            'chroma_matrix': chroma_matrix,
            'chroma_offset': chroma_offset,
            'base': base[crop],
            'base_out': base_out[crop],
            'gain': gain[crop],
            'exposure': log_exposure.exp() if self.exposure_refine else None,
            'illum_map': illum_map,
            'log_gamma': used.get('log_gamma'),
        }
