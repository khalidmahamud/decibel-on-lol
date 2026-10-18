#!/usr/bin/env python
"""LOLv2-Real: mean brightness of the training and test references, and of each method's outputs on the test set
(median output/reference ratio, share of images rendered >1.3x too bright).

    python audit/lolv2_brightness.py <baseline outputs dir> [kaggle_runs] [NAME=<output folder> ...]

NAME=folder adds outputs of other models, e.g. the baselines retrained under our protocol:
    rf_val=<outputs>/retinexformer/lolv2_real
    hvi_val_raw=kaggle_runs/run24protocol/retrained/outputs/val/hvi_cidnet_raw/lolv2_real
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddalfnet.data import find_pairs, load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402

R = os.path.join(os.environ.get('LLIE_DATA', './data'), 'LOL-v2/Real_captured')
lum = lambda p: (lambda t: float((0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]).mean()))(to_tensor(load_rgb(p)))


def main(base, runs='kaggle_runs', *extra):
    test, train = find_pairs(R, 'Test/Low', 'Test/Normal'), find_pairs(R, 'Train/Low', 'Train/Normal')
    g = np.array([lum(h) for _, h in test]); keys = [pair_key(os.path.basename(l)) for l, _ in test]
    print(f'reference brightness: train {np.mean([lum(h) for _, h in train]):.3f}, test {g.mean():.3f}')
    dirs = {m: os.path.join(base, m, 'lolv2_real') for m in
            ['retinexformer', 'iat', 'multinex', 'mobileie', 'hvi_cidnet_bestPSNR_official', 'hvi_cidnet_bestPSNR_raw',
             'snr_aware', 'glare', 'gsad', 'llflow']}
    for s, r in [(42, 'run7a'), (123, 'run7b'), (456, 'run7b')]:
        dirs[f'ours_seed{s}'] = os.path.join(runs, r, 'results', f'lolv2_real_seed{s}')
    dirs.update(e.split('=', 1) for e in extra)
    for m, d in dirs.items():
        fs = {pair_key(f): f for f in list_images(d)}
        o = np.array([lum(os.path.join(d, fs[k])) for k in keys])
        print(f'{m:30s} mean output {o.mean():.3f}  median out/ref {np.median(o / g):.2f}  >1.3x {np.mean(o / g > 1.3) * 100:.0f}%')


if __name__ == '__main__':
    main(*sys.argv[1:])
