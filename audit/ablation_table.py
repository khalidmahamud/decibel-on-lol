#!/usr/bin/env python
"""Ablation table (LaTeX rows) from audit/variants.csv: mean over seeds of validation PSNR, validation PSNR
after GT-mean, after a full affine fit, exposure-conditioned validation PSNR, and test PSNR.
Only 150-epoch runs of the final code line are used (run3 onwards; run3's baseline duplicates run4)."""
import csv
import sys

import numpy as np

ROWS = [  # (group, label, dataset, config, runs to include or None for all)
    ('main', 'DDA-LFNet', 'lolv1', 'lolv1', {'run4', 'run7a'}),
    ('main', 'DDA-LFNet-C (teacher forcing 0.5 $\\to$ 0)', 'lolv1', 'lolv1_tf_anneal', None),
    ('main', 'DDA-LFNet', 'lolv2_real', 'lolv2_real', None),
    ('main', 'DDA-LFNet-C', 'lolv2_real', 'lolv2_real_tf_anneal', None),
    ('component', 'without the target distribution (direct curve)$^\\ast$', 'lolv1', 'lolv1_curve', None),
    ('component', 'without gain transfer ($g$ not applied to $D_k$, $C$)', 'lolv1', 'lolv1_nogain', None),
    ('component', 'without the chroma transform ($\\mathbf{A}=\\mathbf{I}$, $\\mathbf{b}=0$)', 'lolv1', 'lolv1_nochroma', None),
    ('component', 'without the Laplacian split ($K=1$)', 'lolv1', 'lolv1_nosplit', None),
    ('global', 'constant teacher forcing 0.5', 'lolv1', 'lolv1_tf', None),
    ('global', 'constant teacher forcing 0.25', 'lolv1', 'lolv1_tf25', None),
    ('global', '$\\lambda_d=0.1$ (+EMA)', 'lolv1', 'lolv1_ema_dist01', None),
    ('global', '$\\lambda_d=0$ (+EMA)', 'lolv1', 'lolv1_ema_nodist', None),
    ('global', 'exposure refinement by the local stage', 'lolv1', 'lolv1_expref', None),
    ('global', 'photometric alignment loss, affine~\\cite{li2026pal}', 'lolv1', 'lolv1_pal', None),
    ('global', 'photometric alignment loss, monotone', 'lolv1', 'lolv1_mpal', None),
    ('local', 'chroma split into bands like luminance', 'lolv1', 'lolv1_chroma', None),
    ('local', 'local stage sees the brightened image', 'lolv1', 'lolv1_lit', None),
    ('local', 'EMA of weights', 'lolv1', 'lolv1_ema', None),
    ('local', 'exposure refinement + EMA', 'lolv1', 'lolv1_expref_ema', None),
    ('local', 'exposure refinement + EMA + width 40 (1.63\\,M)', 'lolv1', 'lolv1_expref_ema_w40', None),
]
COLS = ['val_psnr', 'val_gtmean', 'val_affine', 'val_oracle', 'test_psnr']


def main(path='audit/variants.csv'):
    data = list(csv.DictReader(open(path)))
    last = None
    for group, label, ds, cfg, runs in ROWS:
        sel = [r for r in data if r['dataset'] == ds and r['config'] == cfg and r['run'] not in ('run1', 'run2')
               and not (r['run'] == 'run3' and cfg == 'lolv1') and (runs is None or r['run'] in runs)]
        if not sel:
            print(f'% missing {cfg}', file=sys.stderr); continue
        if last is not None and group != last:
            print('\\midrule')
        last = group
        vals = [np.mean([float(r[c]) for r in sel]) for c in COLS]
        if cfg.endswith('_curve'):
            vals[3] = None     # a directly regressed curve cannot follow a supplied target distribution
        dsl = 'v1' if ds == 'lolv1' else 'v2'
        print(f"{label} & {dsl} & {len(sel)} & " + ' & '.join('--' if v is None else f'{v:.2f}' for v in vals) + ' \\\\')


if __name__ == '__main__':
    main(*sys.argv[1:])
