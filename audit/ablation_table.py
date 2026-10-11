#!/usr/bin/env python
"""Ablation table (LaTeX rows) from audit/variants.csv: mean over seeds of validation PSNR, validation PSNR
after GT-mean, after a full affine fit, exposure-conditioned validation PSNR (all on the selection set, at the
selected checkpoint), exposure-conditioned test PSNR and test PSNR of the selected checkpoint, and test PSNR of the
final-epoch checkpoint (no selection; audit/variants_final.csv). Only 150-epoch runs of the final code line are used (run3 onwards; run3's
baseline duplicates run4).

    python audit/ablation_table.py [--variants]    # rows of tab:ablation, or of tab:variants (designs not adopted)
"""
import csv
import os
import sys

import numpy as np

ROWS = [  # (group, label, dataset, config, runs to include or None for all)
    ('main', 'DDA-LFNet', 'lolv1', 'lolv1', {'run4', 'run7a'}),
    ('main', 'DDA-LFNet-C (teacher forcing 0.5 $\\to$ 0)', 'lolv1', 'lolv1_tf_anneal', None),
    ('main', 'DDA-LFNet', 'lolv2_real', 'lolv2_real', None),
    ('main', 'DDA-LFNet-C', 'lolv2_real', 'lolv2_real_tf_anneal', None),
    ('component', 'DDA-LFNet, five seeds (reference for the direct curve and the one-number stage)', 'lolv1', 'lolv1', None),
    ('component', 'without the target distribution (direct curve)$^\\ast$', 'lolv1', 'lolv1_curve', None),
    ('component', 'without gain transfer ($g$ not applied to $D_k$, $C$)', 'lolv1', 'lolv1_nogain', None),
    ('component', 'without the chroma transform ($\\mathbf{A}=\\mathbf{I}$, $\\mathbf{b}=0$)', 'lolv1', 'lolv1_nochroma', None),
    ('component', 'without the band split ($K=1$)', 'lolv1', 'lolv1_nosplit', None),
    ('component', 'one-number global stage ($B^\\gamma$)', 'lolv1', 'lolv1_gamma', None),
    ('component_v2', 'without the target distribution (direct curve)$^\\ast$', 'lolv2_real', 'lolv2_real_curve', None),
    ('component_v2', 'without gain transfer ($g$ not applied to $D_k$, $C$)', 'lolv2_real', 'lolv2_real_nogain', None),
    ('component_v2', 'without the band split ($K=1$)', 'lolv2_real', 'lolv2_real_nosplit', None),
    ('component_v2', 'one-number global stage ($B^\\gamma$)', 'lolv2_real', 'lolv2_real_gamma', None),
    ('training', 'predictor detached, $\\mathcal{L}_{\\mathrm{chroma}}$ (DDA-LFNet-C without teacher forcing)', 'lolv1', 'lolv1_detach', None),
    ('training', 'constant teacher forcing 0.5', 'lolv1', 'lolv1_tf', None),
    ('training', 'constant teacher forcing 0.25', 'lolv1', 'lolv1_tf25', None),
    ('training', 'EMA of weights', 'lolv1', 'lolv1_ema', None),
    ('training', '$\\lambda_d=0$ (+EMA)', 'lolv1', 'lolv1_ema_nodist', None),
    ('training', 'zero-mean $\\Delta Y$ (DDA-LFNet-C)', 'lolv1', 'lolv1_tf_anneal_zmdy', None),
    ('variants', '$\\lambda_d=0.1$ (+EMA)', 'lolv1', 'lolv1_ema_dist01', None),
    ('variants', 'exposure refinement by the local stage', 'lolv1', 'lolv1_expref', None),
    ('variants', 'photometric alignment loss, affine~\\cite{li2026pal}', 'lolv1', 'lolv1_pal', None),
    ('variants', 'photometric alignment loss, monotone', 'lolv1', 'lolv1_mpal', None),
    ('variants', 'chroma split into bands like luminance', 'lolv1', 'lolv1_chroma', None),
    ('variants', 'local stage sees the brightened image', 'lolv1', 'lolv1_lit', None),
    ('variants', 'exposure refinement + EMA', 'lolv1', 'lolv1_expref_ema', None),
    ('variants', 'exposure refinement + EMA + width 40 (1.63\\,M)', 'lolv1', 'lolv1_expref_ema_w40', None),
]
COLS = ['val_psnr', 'val_gtmean', 'val_affine', 'val_oracle', 'test_oracle_psnr', 'test_psnr']


def main(path='audit/variants.csv', final_path='audit/variants_final.csv', variants=False):
    data = list(csv.DictReader(open(path)))
    final = list(csv.DictReader(open(final_path))) if os.path.isfile(final_path) else []
    last = None
    for group, label, ds, cfg, runs in ROWS:
        if (group == 'variants') != variants:
            continue
        sel = [r for r in data if r['dataset'] == ds and r['config'] == cfg and r['run'] not in ('run1', 'run2')
               and not (r['run'] == 'run3' and cfg == 'lolv1') and (runs is None or r['run'] in runs)]
        if not sel:
            print(f'% missing {cfg}', file=sys.stderr); continue
        if last is not None and group != last:
            print('\\midrule')
        last = group
        vals = [np.mean([float(r[c]) for r in sel]) for c in COLS]
        vals = [None if v is not None and np.isnan(v) else v for v in vals]
        fin = [float(f['test_psnr']) for r in sel for f in final
               if (f['run'], f['config'], f['seed'], f['dataset']) == (r['run'], r['config'], r['seed'], r['dataset'])]
        vals.append(np.mean(fin) if len(fin) == len(sel) else None)
        if cfg.endswith('_curve'):
            vals[3] = vals[4] = None   # a directly regressed curve cannot follow a supplied target distribution
        dsl = 'v1' if ds == 'lolv1' else 'v2'
        print(f"{label} & {dsl} & {len(sel)} & " + ' & '.join('--' if v is None else f'{v:.2f}' for v in vals) + ' \\\\')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--variants']
    main(*args, variants='--variants' in sys.argv[1:])
