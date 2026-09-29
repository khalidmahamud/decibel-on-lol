#!/usr/bin/env python
"""Cross-dataset tables (LaTeX rows) from score summaries.
LSRW: pooled over the 39 size-matched pairs (Huawei + Nikon, weighted by image count), models trained on LOLv1
and on LOLv2-Real. Unpaired: NIQE / BRISQUE per set and pooled over all images (LOLv1 weights).
Ours: mean over three seeds.

    python audit/cross_tables.py <scores dir> [<scores dir> ...]
"""
import json
import os
import sys

import numpy as np

M = [('Zero-DCE++', 'zero_dce_pp', 'zero_dce_pp'), ('SCI', 'sci', 'sci'), ('RUAS', 'ruas', 'ruas'),
     ('IAT', 'iat', 'iat'), ('MobileIE', 'mobileie', 'mobileie'), ('Multinex', 'multinex', 'multinex'),
     ('Retinexformer', 'retinexformer', 'retinexformer'),
     ('HVI-CIDNet (raw)', 'hvi_cidnet_wperc_raw', 'hvi_cidnet_bestPSNR_raw'),
     ('HVI-CIDNet (official)', 'hvi_cidnet_wperc_official', 'hvi_cidnet_bestPSNR_official'),
     ('SNR-Aware', 'snr_aware', 'snr_aware'), ('LLFlow', 'llflow', 'llflow'), ('GLARE', 'glare', 'glare'), ('GSAD', 'gsad', 'gsad')]
OURS = [('DDA-LFNet', 'lolv1', 'lolv2_real'), ('DDA-LFNet-C', 'lolv1_tf_anneal', 'lolv2_real_tf_anneal')]
DIRS = sys.argv[1:]
K = ['psnr', 'ssim', 'lpips', 'psnr_gtmean']


def get(name):
    for d in DIRS:
        f = os.path.join(d, f'{name}_summary.json')
        if os.path.isfile(f):
            return json.load(open(f))
    return None


def lsrw(prefix):
    parts = [get(f'{prefix}_{c}') for c in ('huawei', 'nikon')]
    if None in parts:
        return None
    n = np.array([p['num_images'] for p in parts], float)
    return {k: float((np.array([p[k] for p in parts]) * n).sum() / n.sum()) for k in K}


def unpaired(prefix):
    parts = [get(f'{prefix}_{d}') for d in ('dicm', 'lime', 'mef', 'npe')]
    if None in parts:
        return None
    n = np.array([p['num_images'] for p in parts], float)
    return [(p['niqe'], p['brisque']) for p in parts] + [tuple(float((np.array([p[k] for p in parts]) * n).sum() / n.sum()) for k in ('niqe', 'brisque'))]


num = lambda v, d: '--' if v is None or not np.isfinite(v) else f'{v:.{d}f}'


fmt = lambda v, k: '--' if v is None else (f'{v:.3f}' if k in ('ssim', 'lpips') else f'{v:.2f}')
print('% LSRW: LOLv1-trained | LOLv2-Real-trained')
for label, s1, s2 in M:
    a, b = lsrw(f'{s1}_lsrw'), lsrw(f'{s2}_v2_lsrw')
    print(f'{label} & ' + ' & '.join(fmt(x[k] if x else None, k) for x in (a, b) for k in K) + ' \\\\')
for label, c1, c2 in OURS:
    cells = []
    for pre in [f'ours_{c1}_seed{{}}_lsrw', f'ours_{c2}_seed{{}}_v2_lsrw']:
        rs = [lsrw(pre.format(s)) for s in (42, 123, 456)]
        cells += ['--'] * 4 if None in rs else [fmt(np.mean([r[k] for r in rs]), k) for k in K]
    print(f'{label} & ' + ' & '.join(cells) + ' \\\\')
print('% unpaired (LOLv1 weights): DICM LIME MEF NPE All, NIQE / BRISQUE')
for label, s1, _ in M:
    u = unpaired(s1)
    print(f'{label} & ' + (' & '.join(f'{num(a, 2)} / {num(b, 1)}' for a, b in u) if u else ' & '.join(['--'] * 5)) + ' \\\\')
for label, c1, _ in OURS:
    us = [unpaired(f'ours_{c1}_seed{s}') for s in (42, 123, 456)]
    if None in us:
        print(f'{label} & ' + ' & '.join(['--'] * 5) + ' \\\\'); continue
    m = np.mean(np.array(us), 0)
    print(f'{label} & ' + ' & '.join(f'{num(a, 2)} / {num(b, 1)}' for a, b in m) + ' \\\\')
