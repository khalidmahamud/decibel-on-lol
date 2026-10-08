"""Is the target distribution worth supplying inside the model? Same-information comparisons on the LOL test sets.

Per checkpoint and test image:
  * automatic output, and GT-mean (gain to the reference mean grey level, after the fact);
  * in-model: the closed-form reference targets supplied to the global stage -- luminance distribution and chroma
    transform (oracle_full), or the luminance distribution only, with the predicted chroma transform (oracle_lum);
  * after the fact, with the same information: the automatic output's luminance histogram-matched to the reference
    luminance with 64 bins (post_hist64, the operation the global stage performs), exactly (post_hist_exact), and
    post_hist64 followed by a least-squares 2x2 + offset chroma transform (post_hist64_chroma, the same six numbers
    as the model's chroma transform);
  * the global chroma transform switched off at test time (identity), everything else predicted (chroma_off);
  * resolution of the distribution, without training: the reference targets supplied with 32 / 128 / 256 bins
    (oracle_bins*), and how well histogram specification alone reproduces the reference illumination layer at each
    bin count (base_psnr_bins*, illumination layer only, no local stage);
  * the bounded luminance correction Delta Y of the local stage: signed mean, mean magnitude, magnitude of its smooth
    part (base layer of the same split), relative to the mean of the illumination layer.

    python audit/distribution_control.py --sets lolv1=<low>:<high>:<ckpt>,<ckpt>,... --output audit/distribution_control.json
"""
import argparse
import json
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
from ddalfnet.models import histogram, rgb_to_ycbcr, ycbcr_to_rgb  # noqa: E402
from ddalfnet.models.tone import specify  # noqa: E402

BINS = (32, 64, 128, 256)


def normalised_hist(v, k):
    h = histogram(v, k) + 1e-6
    return h / h.sum(dim=-1, keepdim=True)


def match_exact(y, y_ref):
    """values of y replaced by those of y_ref with the same rank (exact histogram matching)"""
    flat = y.flatten()
    out = torch.empty_like(flat)
    out[flat.argsort()] = y_ref.flatten().sort().values
    return out.view_as(y)


def chroma_fit(c, c_ref):
    """least-squares c_ref ~ A c + b per image (2x2 + offset), applied to c; c (1, 2, H, W)"""
    X = torch.cat([c.flatten(2)[0].T, torch.ones(c[0, 0].numel(), 1)], dim=1)
    W = torch.linalg.lstsq(X, c_ref.flatten(2)[0].T).solution
    return (X @ W).T.reshape(c.shape)


def psnr(a, b):
    return float(-10 * torch.log10(((a.clamp(0, 1) - b) ** 2).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--sets', nargs='+', required=True, help='name=<low dir>:<high dir>:<ckpt>,<ckpt>,...')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_grad_enabled(False)
    import lpips
    lpips_fn = lpips.LPIPS(net='alex', verbose=False).eval()
    result = []
    for spec in args.sets:
        name, rest = spec.split('=', 1)
        low_dir, high_dir, ckpts = rest.split(':')
        highs = {pair_key(f): f for f in list_images(high_dir)}
        lows = {pair_key(f): f for f in list_images(low_dir)}
        for ckpt in ckpts.split(','):
            m = load_model(ckpt, 'cpu').eval()
            nd = m.num_details
            state = {}
            m.local.register_forward_hook(lambda mod, i, o: state.__setitem__('o', o))
            rows = []
            for key in sorted(highs):
                x = to_tensor(load_rgb(os.path.join(low_dir, lows[key])))[None]
                y = to_tensor(load_rgb(os.path.join(high_dir, highs[key])))[None]
                h, w = x.shape[-2:]
                row = {'file': highs[key]}

                def score(tag, img):
                    mt = paired_metrics(img.clamp(0, 1), y, lpips_fn)
                    row.update({f'{tag}_{k}': mt[k] for k in ('psnr', 'ssim', 'lpips', 'delta_e2000')})
                    return mt

                auto = m(x)
                o = state['o']
                mt = score('auto', auto['output'])
                row['gtmean_psnr'] = mt['psnr_gtmean']
                d_y = (0.2 * torch.tanh(o[:, nd + 3:nd + 4]))[..., :h, :w]
                base_out = auto['base_out']
                row.update({'mean_base_out': float(base_out.mean()), 'mean_delta_y': float(d_y.mean()),
                            'abs_delta_y': float(d_y.abs().mean()),
                            'abs_delta_y_smooth': float(m.split(d_y)[-1].abs().mean()),
                            'mean_y_out': float(rgb_to_ycbcr(auto['output'].clamp(0, 1))[:, :1].mean())})

                t = m.global_targets(x, y)
                pred_chroma = {'chroma_matrix': auto['chroma_matrix'], 'chroma_offset': auto['chroma_offset']}
                score('oracle_full', m(x, teacher=t)['output'])
                score('oracle_lum', m(x, teacher={'target_dist': t['target_dist'], **pred_chroma})['output'])
                score('chroma_off', m(x, teacher={'target_dist': auto['target_dist'],
                                                  'chroma_matrix': torch.eye(2)[None],
                                                  'chroma_offset': torch.zeros(1, 2)})['output'])

                ycc, ycc_ref = rgb_to_ycbcr(auto['output'].clamp(0, 1)), rgb_to_ycbcr(y)
                y64 = specify(ycc[:, :1], normalised_hist(ycc_ref[:, :1], 64))
                score('post_hist64', ycbcr_to_rgb(torch.cat([y64, ycc[:, 1:]], 1)))
                score('post_hist_exact', ycbcr_to_rgb(torch.cat([match_exact(ycc[:, :1], ycc_ref[:, :1]), ycc[:, 1:]], 1)))
                c = chroma_fit(ycc[:, 1:] - 0.5, ycc_ref[:, 1:] - 0.5)
                score('post_hist64_chroma', ycbcr_to_rgb(torch.cat([y64, c + 0.5], 1)))

                # resolution of the target distribution
                pad = (0, -w % 4, 0, -h % 4)
                base = m.split(rgb_to_ycbcr(F.pad(x, pad, mode='replicate'))[:, :1])[-1]
                gt_base = m.split(rgb_to_ycbcr(F.pad(y, pad, mode='replicate'))[:, :1])[-1]
                for k in BINS:
                    target = normalised_hist(gt_base, k)
                    row[f'base_psnr_bins{k}'] = psnr(specify(base, target), gt_base.clamp(0, 1))
                    if k != 64:
                        score(f'oracle_bins{k}', m(x, teacher={'target_dist': target,
                                                                'chroma_matrix': t['chroma_matrix'],
                                                                'chroma_offset': t['chroma_offset']})['output'])
                rows.append(row)
            summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != 'file'}
            result.append({'set': name, 'checkpoint': ckpt, 'summary': summary, 'rows': rows})
            print(name, ckpt, {k: round(v, 3) for k, v in summary.items() if k.endswith('psnr') or 'delta_y' in k
                                or k.startswith('base_psnr')}, flush=True)
            with open(args.output, 'w') as fh:
                json.dump(result, fh, indent=1)


if __name__ == '__main__':
    main()
