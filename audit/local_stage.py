"""What the local stage does in practice, on the LOLv1 test set.

Per checkpoint, averaged over the test images: the local factors on each detail band and on chroma; the mean
magnitude of the luminance and chroma terms of the output (gain-transferred detail, gain-transferred chroma, and the
bounded corrections Delta Y, Delta C); and the change in PSNR / SSIM when the local modulation is switched off at test
time (all factors 1, corrections 0, i.e. the full gain transferred), without retraining.

    python audit/local_stage.py --checkpoints a/best.pth b/best.pth --low <low dir> --high <high dir> \
        --output audit/local_stage.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from evaluate import load_model  # noqa: E402
from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from ddalfnet.metrics import paired_metrics  # noqa: E402
from ddalfnet.models import rgb_to_ycbcr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--checkpoints', nargs='+', required=True)
    p.add_argument('--low', required=True)
    p.add_argument('--high', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_grad_enabled(False)
    highs = {pair_key(f): f for f in list_images(args.high)}
    lows = {pair_key(f): f for f in list_images(args.low)}
    result = []
    for ckpt in args.checkpoints:
        m = load_model(ckpt, 'cpu').eval()
        assert not m.chroma_split and not m.exposure_refine and m.predictor_mode != 'curve'
        nd = m.num_details
        state = {'off': False}

        def hook(module, inputs, out):
            state['o'] = out
            if not state['off']:
                return out
            o = torch.zeros_like(out)
            o[:, :nd] = math.log(2.0)  # 1.5 sigmoid(log 2) = 1, 2 sigmoid(0) = 1, tanh(0) = 0
            return o
        handle = m.local.register_forward_hook(hook)
        rows = []
        for key in sorted(highs):
            x = to_tensor(load_rgb(os.path.join(args.low, lows[key])))[None]
            y = to_tensor(load_rgb(os.path.join(args.high, highs[key])))[None]
            state['off'] = False
            out = m(x)
            o = state['o']
            pad = (0, -x.shape[-1] % 4, 0, -x.shape[-2] % 4)
            ycc = rgb_to_ycbcr(F.pad(x, pad, mode='replicate'))
            *details, _ = m.split(ycc[:, :1])
            chroma = ycc[:, 1:] - 0.5
            if m.chroma_transform:
                chroma = (torch.einsum('bij,bjhw->bihw', out['chroma_matrix'], chroma)
                          + out['chroma_offset'][:, :, None, None])
            gain = F.pad(out['gain'], pad, mode='replicate')
            alpha = 1.5 * torch.sigmoid(o[:, :nd])
            beta = 2.0 * torch.sigmoid(o[:, nd:nd + 1])
            d_c = 0.2 * torch.tanh(o[:, nd + 1:nd + 3])
            d_y = 0.2 * torch.tanh(o[:, nd + 3:nd + 4])
            transfer = gain if m.gain_transfer else torch.ones_like(gain)
            row = {'file': highs[key],
                   **{f'alpha_band{i + 1}': float(alpha[:, i].mean()) for i in range(nd)},
                   'beta_chroma': float(beta.mean()),
                   'mean_base_out': float(out['base_out'].mean()),
                   'abs_detail_term': float((transfer * sum(alpha[:, i:i + 1] * d for i, d in enumerate(details))).abs().mean()),
                   'abs_delta_y': float(d_y.abs().mean()),
                   'abs_chroma_transfer_term': float((beta * transfer * chroma).abs().mean()),
                   'abs_delta_c': float(d_c.abs().mean())}
            on = paired_metrics(out['output'].clamp(0, 1), y, None)
            state['off'] = True
            off = paired_metrics(m(x)['output'].clamp(0, 1), y, None)
            row.update({'psnr': on['psnr'], 'ssim': on['ssim'], 'psnr_off': off['psnr'], 'ssim_off': off['ssim']})
            rows.append(row)
        handle.remove()
        summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != 'file'}
        summary['delta_psnr'] = summary['psnr'] - summary['psnr_off']
        summary['delta_ssim'] = summary['ssim'] - summary['ssim_off']
        summary['chroma_correction_over_transfer'] = summary['abs_delta_c'] / summary['abs_chroma_transfer_term']
        result.append({'checkpoint': ckpt, 'summary': summary, 'rows': rows})
        print(ckpt, {k: round(v, 4) for k, v in summary.items()}, flush=True)
    with open(args.output, 'w') as fh:
        json.dump(result, fh, indent=1)


if __name__ == '__main__':
    main()
