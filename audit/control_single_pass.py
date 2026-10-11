"""Open-loop (single-pass) brightness control for DDA-LFNet: the exponent gamma is chosen from the predicted target
distribution alone, so that the mean level of the illumination layer it specifies equals the requested brightness
(the mean grey level of the reference, times k); the network is then run once. No output brightness is measured
before rendering, unlike the closed-loop search of audit/scalar_control.py. Also records how often the bounded chroma
correction Delta C = 0.2 tanh(.) is near its limit, and where each deviation arises: the mean of the illumination layer
the global stage actually produces (after histogram specification with the 64-bin target), the mean of the local
stage's luminance correction Delta Y and of its detail term, and the brightness of the clamped RGB output.

    python audit/control_single_pass.py --checkpoints a/best.pth ... --sets lolv1=<low>:<high> lsrw_Nikon=<low>:<high> \
        --levels 0.7 0.85 1 1.2 1.4 --output audit/scalar_control/control_single_pass.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from evaluate import load_model  # noqa: E402
from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from ddalfnet.metrics import paired_metrics  # noqa: E402
from ddalfnet.models import histogram, rgb_to_ycbcr  # noqa: E402
from scalar_control import grey_mean  # noqa: E402


def gamma_for_mean(levels, target, lo=0.2, hi=5.0, iters=40):
    """gamma with mean(levels ** gamma) == target (levels in (0, 1]; the mean falls with gamma), clipped to [lo, hi]"""
    a, b = np.log(lo), np.log(hi)
    for _ in range(iters):
        g = np.exp((a + b) / 2)
        if (levels ** g).mean() > target:
            a = np.log(g)
        else:
            b = np.log(g)
    return float(np.exp((a + b) / 2))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--checkpoints', nargs='+', required=True)
    p.add_argument('--sets', nargs='+', required=True, help='name=<low dir>:<high dir>')
    p.add_argument('--levels', nargs='+', type=float, default=[1.0])
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_grad_enabled(False)
    result = []
    for ckpt in args.checkpoints:
        m = load_model(ckpt, 'cpu').eval()
        nb, nd = m.predictor.num_bins, m.num_details
        state = {}
        m.local.register_forward_hook(lambda mod, i, o: state.__setitem__('o', o))
        rows = []
        for spec in args.sets:
            name, dirs = spec.split('=', 1)
            low_dir, high_dir = dirs.split(':')
            highs = {pair_key(f): f for f in list_images(high_dir)}
            lows = {pair_key(f): f for f in list_images(low_dir)}
            for key in sorted(highs):
                x = to_tensor(load_rgb(os.path.join(low_dir, lows[key])))[None]
                y = to_tensor(load_rgb(os.path.join(high_dir, highs[key])))[None]
                ref = grey_mean(y)
                auto = m(x)
                levels = auto['base_out'].clamp(1e-6, 1).flatten().numpy()
                for k in (args.levels if name.startswith('lolv1') else [1.0]):
                    g = gamma_for_mean(levels, k * ref)
                    res = m(x, teacher={'target_dist': histogram(auto['base_out'].clamp(0, 1) ** g, nb) + 1e-6,
                                        'chroma_matrix': auto['chroma_matrix'],
                                        'chroma_offset': auto['chroma_offset']})
                    out = res['output'].clamp(0, 1)
                    o = state['o']
                    h, w = x.shape[-2:]
                    d_y = (0.2 * torch.tanh(o[:, nd + 3:nd + 4]))[..., :h, :w]
                    if getattr(m, 'zero_mean_dy', False):   # as in the model's forward pass
                        d_y = d_y - d_y.mean(dim=(2, 3), keepdim=True)
                    y_out = rgb_to_ycbcr(res['output'])[:, :1]          # output luminance (the RGB output is clamped)
                    parts = {'mean_base_out': float(res['base_out'].mean()), 'mean_delta_y': float(d_y.mean()),
                             'mean_detail_and_clamp': float(y_out.mean() - res['base_out'].mean() - d_y.mean()),
                             'mean_y_out': float(y_out.mean())}
                    sat = float((torch.tanh(o[:, nd + 1:nd + 3]).abs() > 0.95).float().mean())
                    row = {'set': name, 'file': highs[key], 'k': k, 'requested': k * ref, 'reached': grey_mean(out),
                           'gamma': g, 'delta_c_saturated': sat, **parts}
                    if k == 1.0:
                        row.update(paired_metrics(out, y, None))
                    rows.append(row)
        dev = np.array([r['reached'] / r['requested'] - 1 for r in rows])
        summary = {'n': len(rows), 'within_2pct': int((np.abs(dev) <= 0.02).sum()),
                   'within_5pct': int((np.abs(dev) <= 0.05).sum()), 'mean_abs_dev': float(np.abs(dev).mean()),
                   'max_abs_dev': float(np.abs(dev).max()), 'mean_dev': float(dev.mean()),
                   'delta_c_saturated': float(np.mean([r['delta_c_saturated'] for r in rows]))}
        for name in sorted({r['set'] for r in rows}):
            d = np.array([r['reached'] / r['requested'] - 1 for r in rows if r['set'] == name])
            summary[f'{name}_within_2pct'] = f'{int((np.abs(d) <= 0.02).sum())}/{len(d)}'
            summary[f'{name}_mean_abs_dev'] = float(np.abs(d).mean())
            ps = [r['psnr'] for r in rows if r['set'] == name and 'psnr' in r]
            summary[f'{name}_psnr_k1'] = float(np.mean(ps))
        result.append({'checkpoint': ckpt, 'summary': summary, 'rows': rows})
        print(os.path.basename(os.path.dirname(ckpt)), summary, flush=True)
    with open(args.output, 'w') as fh:
        json.dump(result, fh, indent=1)


if __name__ == '__main__':
    main()
