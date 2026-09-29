#!/usr/bin/env python
"""How well does each method's output brightness track the reference brightness?
R^2 and error std of log mean luminance, output vs reference, on a paired test set.

    python audit/exposure_tracking.py --pairs <low_dir> <high_dir> --method NAME DIR [--method NAME DIR ...]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402


def lum(path):
    t = to_tensor(load_rgb(path))
    return float((0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2]).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--pairs', nargs=2, required=True, metavar=('LOW', 'HIGH'))
    p.add_argument('--method', nargs=2, action='append', required=True, metavar=('NAME', 'DIR'))
    args = p.parse_args()
    gts = {pair_key(f): os.path.join(args.pairs[1], f) for f in list_images(args.pairs[1])}
    keys = sorted(gts)
    y = np.log([lum(gts[k]) for k in keys])
    print(f'{len(keys)} pairs; reference log-luminance std {y.std():.3f}')
    for name, d in args.method:
        preds = {pair_key(f): os.path.join(d, f) for f in list_images(d)}
        o = np.log([lum(preds[k]) for k in keys])
        r2 = 1 - ((o - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f'  {name:28s} R^2 {r2:+.2f}   corr {np.corrcoef(o, y)[0, 1]:+.2f}   error std {np.std(y - o):.3f}   mean error {np.mean(y - o):+.3f}')


if __name__ == '__main__':
    main()
