#!/usr/bin/env python
"""Which pairwise orderings of the nine released supervised baselines survive scene resampling?

For every pair of methods, the paired difference of the per-image mean, with a 95 % percentile interval resampling
test scenes (LOLv1: 14 scene clusters of audit/scene_clusters_lolv1.json; LOLv2-Real: 43 scenes of identical
references, audit/bootstrap.py), under:
  LOLv1      PSNR, GT-mean PSNR, SSIM, LPIPS against the distributed references (per-image scores of the scorer), and
             the same four against LOLv2-Real's versions of the 15 test references (scored here with ddalfnet.metrics);
  LOLv2-Real PSNR, GT-mean PSNR, SSIM, LPIPS.
A pair is resolved when its interval excludes zero; also the number resolved after Holm's correction over the 36
pairs of each row (two-sided bootstrap p-values). Also Kendall's tau between the method means against the two
versions of the LOLv1 references, per metric (do the reference versions change SSIM or LPIPS orderings?).
HVI-CIDNet enters with its raw output (without its test-set-specific factors), as in the paper's pooled analyses.

    python audit/pairwise_baselines.py --data <LLIE_DATASETS> --scores <eval_state> --output audit/pairwise_baselines.json
"""
import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from bootstrap import lolv1_groups, scene_groups  # noqa: E402
from ddalfnet.metrics import gt_mean_scale, psnr, ssim  # noqa: E402

METHODS = [('IAT', 'iat', 'iat'), ('MobileIE', 'mobileie', 'mobileie'), ('Multinex', 'multinex', 'multinex'),
           ('Retinexformer', 'retinexformer', 'retinexformer'),
           ('HVI-CIDNet (raw)', 'hvi_cidnet_wperc_raw', 'hvi_cidnet_bestPSNR_raw'),
           ('SNR-Aware', 'snr_aware', 'snr_aware'), ('LLFlow', 'llflow', 'llflow'), ('GLARE', 'glare', 'glare'),
           ('GSAD', 'gsad', 'gsad')]
METRICS = ['psnr', 'psnr_gtmean', 'ssim', 'lpips']
LOWER_IS_BETTER = {'lpips'}


def per_image(scores, name, ds):
    for sub in ('scores', 'scores_all'):
        p = os.path.join(scores, sub, f'{name}_{ds}_per_image.csv')
        if os.path.exists(p):
            with open(p) as fh:
                return {r['file'].replace('normal', '').replace('low', ''): {m: float(r[m]) for m in METRICS} for r in csv.DictReader(fh)}
    raise FileNotFoundError(f'{name}_{ds}')


def rgb(path):
    return np.asarray(Image.open(path).convert('RGB'), np.float64) / 255


def kendall(a, b):
    n, s = len(a), 0
    for i, j in itertools.combinations(range(n), 2):
        s += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return float(s / (n * (n - 1) / 2))


def pairwise(X, groups, n=10000, seed=0):
    """X: (methods, images); returns {(i, j): (mean diff i - j, lo, hi)} resampling scene clusters"""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    M = np.empty((n, X.shape[0]))
    for b in range(n):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
        M[b] = X[:, idx].mean(1)
    full = X.mean(1)
    out = {}
    for i, j in itertools.combinations(range(X.shape[0]), 2):
        d = M[:, i] - M[:, j]
        pval = min(1.0, 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0))))
        out[(i, j)] = (float(full[i] - full[j]), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), pval)
    return out


def holm(ps, alpha=0.05):
    """number of hypotheses rejected by Holm's step-down procedure"""
    k = 0
    for r, p in enumerate(sorted(ps)):
        if p > alpha / (len(ps) - r):
            break
        k += 1
    return k


def summarise(X, groups, labels, metric):
    means = X.mean(1)
    sign = -1 if metric in LOWER_IS_BETTER else 1
    order = list(np.argsort(-sign * means))
    pw = pairwise(X, groups)
    resolved = [(labels[i], labels[j]) for (i, j), (d, lo, hi, _) in pw.items() if lo > 0 or hi < 0]
    top, second = order[0], order[1]
    d, lo, hi, _ = pw[(min(top, second), max(top, second))]
    # methods not separable from the best: interval of (best - other) includes zero
    tied_with_best = [labels[k] for k in order[1:]
                      if (lambda r: r[1] <= 0 <= r[2])(pw[(min(top, k), max(top, k))])]
    return {'means': dict(zip(labels, means.round(4).tolist())), 'ranking': [labels[k] for k in order],
            'n_pairs': len(pw), 'n_resolved': len(resolved), 'resolved': resolved,
            'n_resolved_holm': holm([v[3] for v in pw.values()]),
            'top_vs_second': {'top': labels[top], 'second': labels[second], 'difference': abs(d),
                              'ci95': sorted([lo, hi]) if top < second else sorted([-hi, -lo]),
                              'resolved': bool(lo > 0 or hi < 0)},
            'not_separable_from_best': tied_with_best,
            'pairs': {f'{labels[i]} - {labels[j]}': v for (i, j), v in pw.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--scores', required=True, help='eval_state folder (scores, scores_all, baseline_outputs)')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    labels = [m[0] for m in METHODS]
    out = {'methods': labels}

    # LOLv1, distributed references
    v1 = os.path.join(args.data, 'LOLdataset', 'eval15')
    files = sorted(os.listdir(os.path.join(v1, 'high')))
    g1 = lolv1_groups(files)
    S1 = [per_image(args.scores, m[1], 'lolv1') for m in METHODS]
    # LOLv2-Real
    v2low = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test', 'Low')
    f2 = sorted(os.listdir(v2low))
    highs = [f.replace('low', 'normal') for f in f2]
    sc = scene_groups(os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test', 'Normal'), highs)
    g2 = np.array([sc[h] for h in highs])
    S2 = [per_image(args.scores, m[2], 'lolv2_real') for m in METHODS]

    # LOLv1 against LOLv2-Real's versions of the references
    import lpips
    lp = lpips.LPIPS(net='alex', verbose=False).eval()
    rv = {r['file']: r['v2_reference'] for r in json.load(open(os.path.join(ROOT, 'audit', 'reference_versions.json')))['images']}
    v2root = os.path.join(args.data, 'LOL-v2', 'Real_captured')
    outdir = os.path.join(args.scores, 'baseline_outputs')
    alt = []
    for label, name, _ in METHODS:
        rows = {}
        for f in files:
            o = np.clip(rgb(os.path.join(outdir, name, 'lolv1', f)), 0, 1)
            y = rgb(os.path.join(v2root, rv[f]))
            t = lambda a: torch.from_numpy(a).permute(2, 0, 1)[None].float() * 2 - 1
            with torch.no_grad():
                l = float(lp(t(o), t(y)).mean())
            rows[f] = {'psnr': psnr(o, y), 'psnr_gtmean': psnr(gt_mean_scale(o, y), y), 'ssim': ssim(o, y), 'lpips': l}
        alt.append(rows)
        print(f'{label}: scored against LOLv2-Real references', flush=True)
    # check: our recomputation against the distributed references matches the scorer's PSNR
    o = np.clip(rgb(os.path.join(outdir, METHODS[3][1], 'lolv1', files[0])), 0, 1)
    out['check_psnr_recomputed_vs_scorer'] = [psnr(o, rgb(os.path.join(v1, 'high', files[0]))), S1[3][files[0]]['psnr']]

    conds = {}
    for metric in METRICS:
        X = np.array([[s[f][metric] for f in files] for s in S1])
        conds[f'lolv1_{metric}'] = summarise(X, g1, labels, metric)
        Xa = np.array([[s[f][metric] for f in files] for s in alt])
        conds[f'lolv1_v2refs_{metric}'] = summarise(Xa, g1, labels, metric)
        conds[f'lolv1_{metric}']['tau_with_v2refs'] = kendall(X.mean(1), Xa.mean(1))
        X2 = np.array([[s[f.replace('low', '')][metric] for f in f2] for s in S2])
        conds[f'lolv2_{metric}'] = summarise(X2, g2, labels, metric)
    out['conditions'] = conds
    for k, v in conds.items():
        tv = v['top_vs_second']
        print(f"{k:24s} resolved {v['n_resolved']:2d}/36 (Holm {v['n_resolved_holm']:2d}); best {tv['top']} vs {tv['second']} {tv['difference']:.3f} "
              f"[{tv['ci95'][0]:+.3f}, {tv['ci95'][1]:+.3f}]; not separable from best {len(v['not_separable_from_best'])}"
              + (f"; tau with LOLv2-Real refs {v['tau_with_v2refs']:+.2f}" if 'tau_with_v2refs' in v else ''))
    json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
