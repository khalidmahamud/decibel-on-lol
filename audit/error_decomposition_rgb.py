#!/usr/bin/env python
"""Global vs local error of every method (LaTeX rows): PSNR as output, after GT-mean (one brightness scale),
after per-channel gains, after a full 3x3+bias affine colour fit, and after per-channel monotone tone curves
followed by an affine fit -- all fitted per image to the reference (analysis only). The last column is error no
global operator can remove. Ours: mean over three seeds.

    python audit/error_decomposition_rgb.py <baseline outputs dir> [kaggle_runs]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddalfnet.data import find_pairs, load_rgb  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402

R = os.environ.get('LLIE_DATA', '/home/khalid/Downloads/Research/Datasets/LLIE_DATASETS')
SETS = {'lolv1': ('LOLdataset', 'eval15/low', 'eval15/high'), 'lolv2_real': ('LOL-v2/Real_captured', 'Test/Low', 'Test/Normal')}
METHODS = [('IAT', 'iat'), ('MobileIE', 'mobileie'), ('Multinex', 'multinex'), ('Retinexformer', 'retinexformer'),
           ('HVI-CIDNet (raw)', {'lolv1': 'hvi_cidnet_wperc_raw', 'lolv2_real': 'hvi_cidnet_bestPSNR_raw'}),
           ('SNR-Aware', 'snr_aware'), ('LLFlow', 'llflow'), ('GLARE', 'glare'), ('GSAD', 'gsad')]
OURS = {'lolv1': [('run4', 42), ('run7a', 123), ('run7a', 456)], 'lolv2_real': [('run7a', 42), ('run7b', 123), ('run7b', 456)]}
psnr = lambda o, y: -10 * np.log10(float(np.mean((np.clip(o, 0, 1) - y) ** 2)))


def fits(o, y):
    g = lambda a: a @ np.array([0.299, 0.587, 0.114])
    r = [psnr(o, y), psnr(o * g(y).mean() / g(o).mean(), y), psnr(o * (y.mean(0) / o.mean(0)), y)]
    a = np.c_[o, np.ones(len(o))]; r.append(psnr(a @ np.linalg.lstsq(a, y, rcond=None)[0], y))
    q = np.stack([np.interp(o[:, c], np.sort(o[:, c]), np.sort(y[:, c])) for c in range(3)], 1)
    a2 = np.c_[q, np.ones(len(q))]; r.append(psnr(a2 @ np.linalg.lstsq(a2, y, rcond=None)[0], y))
    return r


def method_scores(pred_dir, pairs):
    files = {pair_key(f): f for f in list_images(pred_dir)} if os.path.isdir(pred_dir) else {}
    if not all(pair_key(os.path.basename(l)) in files for l, _ in pairs):
        return None
    res = []
    for l, h in pairs:
        y = np.asarray(load_rgb(h), np.float32).reshape(-1, 3) / 255.
        o = np.asarray(load_rgb(os.path.join(pred_dir, files[pair_key(os.path.basename(l))])), np.float32).reshape(-1, 3) / 255.
        res.append(fits(o, y))
    return np.mean(res, 0)


def main(base, runs='kaggle_runs'):
    out = {}
    for ds, (root, lo, hi) in SETS.items():
        pairs = find_pairs(os.path.join(R, root), lo, hi)
        for name, stem in METHODS:
            s = stem[ds] if isinstance(stem, dict) else stem
            out.setdefault(name, {})[ds] = method_scores(os.path.join(base, s, ds), pairs)
        seeds = [method_scores(os.path.join(runs, r, 'results', f'{ds}_seed{sd}'), pairs) for r, sd in OURS[ds]]
        out.setdefault('DDA-LFNet', {})[ds] = np.mean(seeds, 0)
    for name, d in out.items():
        cells = []
        for ds in SETS:
            v = d.get(ds)
            cells += ['--'] * 5 if v is None else [f'{x:.2f}' for x in v]
        print(f'{name} & ' + ' & '.join(cells) + ' \\\\', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
