#!/usr/bin/env python
"""Share of each method's squared error that the global fits of audit/error_decomposition_rgb.py remove, as a
fraction of the squared error rather than in dB: brightness (one scale, GT-mean), brightness and colour (affine) and
all global (curves+affine); the rest is local restoration error. Two summaries over the test images: the share of the
pooled (arithmetic-mean) squared error, in which the worst images weigh most, and the share of the geometric mean of
the per-image squared errors, which is what a gain in mean PSNR measures (a gain of d dB removes 1 - 10^(-d/10)).

    LLIE_DATA=<LLIE_DATASETS> python audit/global_error_share.py <baseline outputs dir> [kaggle_runs] [--output audit/global_error_share.json]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ddalfnet.data import find_pairs, load_rgb  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from error_decomposition_rgb import METHODS, OURS, R, SETS, fits  # noqa: E402

STAGES = ['output', 'GT-mean', 'gains', 'affine', 'curves+affine']


def per_image(pred_dir, pairs):
    files = {pair_key(f): f for f in list_images(pred_dir)}
    res = []
    for l, h in pairs:
        y = np.asarray(load_rgb(h), np.float32).reshape(-1, 3) / 255.
        o = np.asarray(load_rgb(os.path.join(pred_dir, files[pair_key(os.path.basename(l))])), np.float32).reshape(-1, 3) / 255.
        res.append(fits(o, y))
    return 10 ** (-np.array(res) / 10)                      # per-image MSE after each stage, (images, stages)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    output = sys.argv[sys.argv.index('--output') + 1] if '--output' in sys.argv else None
    if output in args:
        args.remove(output)
    base, runs = args[0], (args[1] if len(args) > 1 else 'kaggle_runs')
    out = {}
    for ds, (root, lo, hi) in SETS.items():
        pairs = find_pairs(os.path.join(R, root), lo, hi)
        for name, stem in METHODS:
            s = stem[ds] if isinstance(stem, dict) else stem
            out.setdefault(name, {})[ds] = per_image(os.path.join(base, s, ds), pairs)
        out.setdefault('DDA-LFNet', {})[ds] = np.mean([per_image(os.path.join(runs, r, 'results', f'{ds}_seed{sd}'), pairs)
                                                       for r, sd in OURS[ds]], 0)
    res = {}
    for name, d in out.items():
        res[name] = {}
        for ds, m in d.items():
            mse = m.mean(0)                                 # mean squared error over images after each stage
            geo = np.exp(np.log(m).mean(0))                 # geometric mean, = 10^(-mean PSNR/10)
            res[name][ds] = {'mse': dict(zip(STAGES, mse.tolist())),
                             'share_brightness': float(1 - mse[1] / mse[0]),
                             'share_brightness_colour': float(1 - mse[3] / mse[0]),
                             'share_global': float(1 - mse[4] / mse[0]),
                             'geometric_share_brightness': float(1 - geo[1] / geo[0]),
                             'geometric_share_global': float(1 - geo[4] / geo[0])}
        print(f"{name:18s} " + '  '.join(
            f"{ds}: brightness {r['share_brightness']:.0%}, +colour {r['share_brightness_colour']:.0%}, global {r['share_global']:.0%}"
            f" (geometric {r['geometric_share_brightness']:.0%}, {r['geometric_share_global']:.0%})"
            for ds, r in res[name].items()), flush=True)
    for ds in SETS:
        for k in ('share_brightness', 'share_global', 'geometric_share_brightness', 'geometric_share_global'):
            v = [r[ds][k] for n, r in res.items() if n != 'DDA-LFNet']
            print(f'{ds} {k}: supervised baselines {min(v):.0%}-{max(v):.0%}')
    if output:
        json.dump(res, open(output, 'w'), indent=1)


if __name__ == '__main__':
    main()
