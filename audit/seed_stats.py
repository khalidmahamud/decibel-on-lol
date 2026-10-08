"""Seed statistics of DDA-LFNet and DDA-LFNet-C quoted in the paper: per-seed values, mean, sample standard deviation
(ddof=1) and, for reference, the population standard deviation, from the per-seed result files.

    python audit/seed_stats.py > audit/seed_stats.txt
    python audit/seed_stats.py --latex     # rows of the per-seed table in the paper
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, 'kaggle_runs')
SC = os.path.join(ROOT, 'audit', 'scalar_control')
MODELS = {('lolv1', 'A'): ('lolv1', [('run4', 42), ('run7a', 123), ('run7a', 456)]),
          ('lolv1', 'C'): ('lolv1_tf_anneal', [('run5', 42), ('run7a', 123), ('run7a', 456)]),
          ('lolv2', 'A'): ('lolv2_real', [('run7a', 42), ('run7b', 123), ('run7b', 456)]),
          ('lolv2', 'C'): ('lolv2_real_tf_anneal', [('run7a', 42), ('run7b', 123), ('run7b', 456)])}


def line(name, v):
    v = np.asarray(v, float)
    print(f"{name:52s} per seed {np.round(v, 4).tolist()}  mean {v.mean():.4f}  sd {v.std(ddof=1):.4f}  "
          f"(population {v.std():.4f})")


def main():
    for (ds, model), (cfg, runs) in MODELS.items():
        summ = [json.load(open(f'{RUNS}/{r}/results/{cfg}_seed{s}_summary.json')) for r, s in runs]
        for k in ('psnr', 'ssim', 'lpips', 'psnr_gtmean', 'oracle_psnr'):
            line(f'{ds} {model} selected {k}', [x[k] for x in summ])
        fin = [json.load(open(f'{RUNS}/{r}/results_final/{cfg}_final_seed{s}_summary.json')) for r, s in runs]
        for k in ('psnr', 'ssim', 'lpips', 'psnr_gtmean'):
            line(f'{ds} {model} final {k}', [x[k] for x in fin])
        hist = [json.load(open(f'{RUNS}/{r}/runs/{cfg}_seed{s}/history.json')) for r, s in runs]
        line(f'{ds} {model} test-selected psnr (analysis only)', [max(m['psnr'] for m in h['history']['monitor']) for h in hist])
    for model in ('A', 'C'):
        for label, sets in (('lolv1', ['lolv1']), ('lsrw', ['lsrw_Nikon', 'lsrw_Huawei'])):
            cks = [json.load(open(os.path.join(SC, f'{s}_{model}.json')))['per_checkpoint'] for s in sets]
            for k in ('auto_psnr_gtmean', 'post_gamma_psnr', 'native_psnr'):
                per_seed = [np.mean(np.concatenate([[r[k] for r in ck[i]['rows']] for ck in cks])) for i in range(3)]
                line(f'control {label} {model} {k}', per_seed)


def latex():
    names = {'A': 'DDA-LFNet', 'C': 'DDA-LFNet-C'}
    for (ds, model), (cfg, runs) in MODELS.items():
        for ck, sub, tag in (('selected', 'results', ''), ('final', 'results_final', '_final')):
            summ = [json.load(open(f'{RUNS}/{r}/{sub}/{cfg}{tag}_seed{s}_summary.json')) for r, s in runs]
            cells = [f"{x['psnr']:.2f}" for x in summ] + [f"{x['psnr_gtmean']:.2f}" for x in summ]
            cells += [f"{x['oracle_psnr']:.2f}" if ck == 'selected' else '--' for x in summ]
            dsl = 'LOLv1' if ds == 'lolv1' else 'LOLv2-Real'
            print(f"{names[model]} & {dsl} & {ck} & " + ' & '.join(cells) + ' \\\\')


if __name__ == '__main__':
    latex() if '--latex' in sys.argv else main()
