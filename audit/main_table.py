#!/usr/bin/env python
"""Main LOLv1 / LOLv2-Real table (LaTeX rows) from score summaries: baselines scored by
scripts/score_outputs.py, ours from the 3-seed evaluation summaries.

    python audit/main_table.py --scores <dir with *_summary.json> [<dir> ...] --runs kaggle_runs \\
        --retrained kaggle_runs/run12c/retrained kaggle_runs/run24protocol/retrained/scores kaggle_runs/run26hvi2/scores
"""
import argparse
import glob
import json
import os

import numpy as np

BASELINES = [  # (label, file stem, params M, GMACs) -- complexity from audit/complexity_all.py
    ('Zero-DCE++', 'zero_dce_pp', 0.010561, 0.0049), ('SCI', 'sci', 0.000258, 0.0159), ('RUAS', 'ruas', 0.003438, 0.2141),
    ('IAT', 'iat', 0.091154, 1.6386), ('MobileIE$^\\dagger$', 'mobileie', 0.004075, 0.2509), ('Multinex', 'multinex', 0.044620, 2.1094),
    ('Retinexformer$^\\dagger$', 'retinexformer', 1.606, 16.66),
    ('HVI-CIDNet (raw)', {'lolv1': 'hvi_cidnet_wperc_raw', 'lolv2_real': 'hvi_cidnet_bestPSNR_raw'}, 1.976, 8.18),
    ('HVI-CIDNet (official)', {'lolv1': 'hvi_cidnet_wperc_official', 'lolv2_real': 'hvi_cidnet_bestPSNR_official'}, 1.976, 8.18),
    ('SNR-Aware', 'snr_aware', 39.124, 24.34), ('LLFlow', 'llflow', 38.859, 398.54),
    ('GLARE', 'glare', 134.623, 1284.81), ('GSAD', 'gsad', 17.434, 1548.09)]
OURS = [('DDA-LFNet', {'lolv1': ('lolv1', {42: 'run4', 123: 'run7a', 456: 'run7a'}),
                       'lolv2_real': ('lolv2_real', {42: 'run7a', 123: 'run7b', 456: 'run7b'})}),
        ('DDA-LFNet-C', {'lolv1': ('lolv1_tf_anneal', {42: 'run5', 123: 'run7a', 456: 'run7a'}),
                         'lolv2_real': ('lolv2_real_tf_anneal', {42: 'run7a', 123: 'run7b', 456: 'run7b'})})]
KEYS = ['psnr', 'ssim', 'lpips', 'psnr_gtmean']
# Baselines retrained by us under our protocol: (label, summary file stem without the dataset, params, GMACs), found
# in the folders given by --retrained
RETRAINED = [('Retinexformer, retrained (val.-selected)', 'retinexformer_retrained', 1.606, 16.66),
             ('Retinexformer, retrained (final, 150k it.)', 'retinexformer_retrained_final150k', 1.606, 16.66),
             ('HVI-CIDNet (raw), retrained (val.-selected)', 'hvi_cidnet_retrained_val_raw', 1.976, 8.18),
             ('HVI-CIDNet (raw), retrained (final, 1000 ep.)', 'hvi_cidnet_retrained_final_raw', 1.976, 8.18)]
# further runs of a retrained baseline (summary stems with the dataset); a row with several runs gives their mean and
# standard deviation over seeds, as for ours: Retinexformer on LOLv2-Real, run 2 (same seed 100 as run 1, so the two are
# averaged into one seed) and run 3 (seed 200)
MORE_RUNS = {('retinexformer_retrained', 'lolv2_real'): ['retinexformer_run2_val_lolv2_real', 'retinexformer_run3_val_lolv2_real'],
             ('retinexformer_retrained_final150k', 'lolv2_real'): ['retinexformer_run2_final_lolv2_real',
                                                                   'retinexformer_run3_final_lolv2_real'],
             **{(f'hvi_cidnet_retrained_{r}_raw', ds): [f'hvi_cidnet_retrained_run2_{r}_raw_{ds}']   # second run, run26hvi2/scores
                for r in ('val', 'final') for ds in ('lolv1', 'lolv2_real')}}


def find(dirs, stem):
    for d in dirs:
        f = os.path.join(d, f'{stem}_summary.json')
        if os.path.isfile(f):
            return json.load(open(f))
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--scores', nargs='+', required=True)
    p.add_argument('--runs', default='kaggle_runs')
    p.add_argument('--retrained', nargs='*', default=[], help='folders with the retrained baselines\' summaries')
    args = p.parse_args()
    fmt = lambda v, k: '--' if v is None else (f'{v:.3f}' if k in ('ssim', 'lpips') else f'{v:.2f}')
    for label, stem, par, mac in BASELINES:
        cells = []
        for ds in ('lolv1', 'lolv2_real'):
            s = find(args.scores, f"{stem[ds] if isinstance(stem, dict) else stem}_{ds}")
            cells += [fmt(s[k] if s else None, k) for k in KEYS]
        num = lambda v: '$<$0.001' if v < 0.001 else (f'{v:.3f}' if v < 1 else (f'{v:.2f}' if v < 100 else f'{v:.0f}'))
        cx = f"{num(par)} & {num(mac)}"
        print(f"{label} & {cx} & " + ' & '.join(cells) + ' \\\\')
    for label, stem, par, mac in RETRAINED if args.retrained else []:
        cells = []
        for ds in ('lolv1', 'lolv2_real'):
            rs = [find(args.retrained, x) for x in [f'{stem}_{ds}'] + MORE_RUNS.get((stem, ds), [])]
            rs = [r for r in rs if r]
            for k in KEYS:
                v = np.array([r[k] for r in rs])
                if len(v) == 3:                     # Retinexformer: runs 1 and 2 share a seed, so mean and sd over the two seeds
                    v = np.array([(v[0] + v[1]) / 2, v[2]])
                cells.append(fmt(v.mean() if len(v) else None, k) +
                             (f"$\\pm${v.std(ddof=1):.{3 if k in ('ssim', 'lpips') else 2}f}" if len(v) > 1 else ''))
        print(f"{label} & {par:.2f} & {mac:.2f} & " + ' & '.join(cells) + ' \\\\')
    for label, spec in OURS:
        cells = []
        for ds in ('lolv1', 'lolv2_real'):
            cfg, runs = spec[ds]
            rows = [json.load(open(os.path.join(args.runs, r, 'results', f'{cfg}_seed{s}_summary.json'))) for s, r in runs.items()]
            for k in KEYS:
                v = np.array([x[k] for x in rows])
                cells.append(f"{fmt(v.mean(), k)}$\\pm${v.std(ddof=1):.{3 if k in ('ssim', 'lpips') else 2}f}")
        print(f"{label} & 1.08 & 7.26 & " + ' & '.join(cells) + ' \\\\')


if __name__ == '__main__':
    main()
