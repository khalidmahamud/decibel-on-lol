#!/usr/bin/env python
"""An independent perceptual metric for Table 1. DDA-LFNet is trained with an LPIPS (AlexNet) term and LPIPS is also
one of our metrics, which may favour our LPIPS scores; DISTS (Ding et al., VGG16 features; pyiqa implementation) is
computed here for every method's stored test outputs (baselines: run_baselines.py outputs; ours: the images written by
scripts/evaluate.py, three seeds), with the method ranking by DISTS compared with that by LPIPS.

    python audit/dists_scores.py --baselines <baseline_outputs> --scores <dir with *_summary.json> [<dir> ...] \
        --runs kaggle_runs --data <LLIE_DATASETS> [--output audit/dists_scores.json]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402

GT = {'lolv1': 'LOLdataset/eval15/high', 'lolv2_real': 'LOL-v2/Real_captured/Test/Normal'}
BASELINES = [('Zero-DCE++', 'zero_dce_pp', 'zero_dce_pp'), ('SCI', 'sci', 'sci'), ('RUAS', 'ruas', 'ruas'),
             ('IAT', 'iat', 'iat'), ('MobileIE', 'mobileie', 'mobileie'), ('Multinex', 'multinex', 'multinex'),
             ('Retinexformer', 'retinexformer', 'retinexformer'),
             ('HVI-CIDNet (raw)', {'lolv1': 'hvi_cidnet_wperc_raw', 'lolv2_real': 'hvi_cidnet_bestPSNR_raw'}, None),
             ('HVI-CIDNet (official)', {'lolv1': 'hvi_cidnet_wperc_official', 'lolv2_real': 'hvi_cidnet_bestPSNR_official'}, None),
             ('SNR-Aware', 'snr_aware', 'snr_aware'), ('LLFlow', 'llflow', 'llflow'), ('GLARE', 'glare', 'glare'),
             ('GSAD', 'gsad', 'gsad')]
OURS = [('DDA-LFNet', {'lolv1': [('run4', 'lolv1_seed42'), ('run7a', 'lolv1_seed123'), ('run7a', 'lolv1_seed456')],
                       'lolv2_real': [('run7a', 'lolv2_real_seed42'), ('run7b', 'lolv2_real_seed123'), ('run7b', 'lolv2_real_seed456')]}),
        ('DDA-LFNet-C', {'lolv1': [('run5', 'lolv1_tf_anneal_seed42'), ('run7a', 'lolv1_tf_anneal_seed123'), ('run7a', 'lolv1_tf_anneal_seed456')],
                         'lolv2_real': [('run7a', 'lolv2_real_tf_anneal_seed42'), ('run7b', 'lolv2_real_tf_anneal_seed123'), ('run7b', 'lolv2_real_tf_anneal_seed456')]})]


def score_dir(metric, pred_dir, gt_dir):
    gts = {pair_key(f): f for f in list_images(gt_dir)}
    preds = {pair_key(f): f for f in list_images(pred_dir)}
    vals = []
    for k in sorted(gts):
        x = to_tensor(load_rgb(os.path.join(pred_dir, preds[k])))[None]
        y = to_tensor(load_rgb(os.path.join(gt_dir, gts[k])))[None]
        with torch.no_grad():
            vals.append(float(metric(x.clamp(0, 1), y)))
    return float(np.mean(vals))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    import pyiqa
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--baselines', required=True)
    p.add_argument('--scores', nargs='+', required=True)
    p.add_argument('--runs', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--output')
    args = p.parse_args()
    torch.set_num_threads(os.cpu_count())
    metric = pyiqa.create_metric('dists', device='cpu')
    out = {}
    for ds in ('lolv1', 'lolv2_real'):
        gt = os.path.join(args.data, GT[ds])
        rows = []
        for label, stem, _ in BASELINES:
            stem = stem[ds] if isinstance(stem, dict) else stem
            d = os.path.join(args.baselines, stem, ds)
            summ = [f for s in args.scores for f in glob.glob(os.path.join(s, f'{stem}_{ds}_summary.json'))]
            lp = json.load(open(summ[0])).get('lpips') if summ else None
            rows.append({'method': label, 'dists': score_dir(metric, d, gt), 'lpips': lp})
            print(ds, label, round(rows[-1]['dists'], 4), lp, flush=True)
        for label, runs in OURS:
            per = [score_dir(metric, os.path.join(args.runs, r, 'results', name), gt) for r, name in runs[ds]]
            lps = [json.load(open(os.path.join(args.runs, r, 'results', f'{name}_summary.json')))['lpips'] for r, name in runs[ds]]
            rows.append({'method': label, 'dists': float(np.mean(per)), 'dists_sd': float(np.std(per, ddof=1)),
                         'dists_per_seed': per, 'lpips': float(np.mean(lps))})
            print(ds, label, round(rows[-1]['dists'], 4), round(rows[-1]['lpips'], 4), flush=True)
        ok = [r for r in rows if r['lpips'] is not None]
        rho = spearman([r['dists'] for r in ok], [r['lpips'] for r in ok])
        rank = lambda key, m: 1 + sorted(r[key] for r in ok).index(next(r[key] for r in ok if r['method'] == m))
        out[ds] = {'rows': rows, 'spearman_dists_lpips': rho,
                   'rank_of_ours': {m: {'dists': rank('dists', m), 'lpips': rank('lpips', m), 'of': len(ok)}
                                    for m in ('DDA-LFNet', 'DDA-LFNet-C')}}
        print(ds, 'Spearman(DISTS, LPIPS) over methods', round(rho, 3), out[ds]['rank_of_ours'])
    if args.output:
        json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
