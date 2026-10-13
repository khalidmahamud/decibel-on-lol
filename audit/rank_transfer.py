#!/usr/bin/env python
"""Does the ranking of LOLv1-trained methods on the LOLv1 test set carry over to LSRW (other cameras), and how much
does the spread between them shrink? With bootstrap intervals.

For the supervised methods trained on LOLv1 (released weights; DDA-LFNet and DDA-LFNet-C as the mean of three seeds),
per-image PSNR (and GT-mean PSNR) on the LOLv1 test set and on the 39 size-matched LSRW pairs. Statistics: Kendall's
tau between the method means on the two test sets, the spread of the method means (max - min) on each, and their
ratio. 95 % intervals resample the 14 LOLv1 test scenes and the 39 LSRW pairs independently, 10000 times. The
statistics are also given with one entry per network (without HVI-CIDNet's official-script outputs and DDA-LFNet-C).

    python audit/rank_transfer.py --scores <eval_state> --output audit/rank_transfer.json
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import kendalltau

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from bootstrap import lolv1_groups  # noqa: E402

SUPERVISED = [('IAT', 'iat'), ('MobileIE', 'mobileie'), ('Multinex', 'multinex'), ('Retinexformer', 'retinexformer'),
              ('HVI-CIDNet (raw)', 'hvi_cidnet_wperc_raw'), ('HVI-CIDNet (official)', 'hvi_cidnet_wperc_official'),
              ('SNR-Aware', 'snr_aware'), ('LLFlow', 'llflow'), ('GLARE', 'glare'), ('GSAD', 'gsad')]
OURS = [('DDA-LFNet', [('run4', 'lolv1', 42), ('run7a', 'lolv1', 123), ('run7a', 'lolv1', 456)]),
        ('DDA-LFNet-C', [('run5', 'lolv1_tf_anneal', 42), ('run7a', 'lolv1_tf_anneal', 123), ('run7a', 'lolv1_tf_anneal', 456)])]
DIRS = ('scores_all', 'scores_lsrw', 'scores_ours', 'scores_x', 'scores')


def read(path, key):
    with open(path) as fh:
        return {r['file']: float(r[key]) for r in csv.DictReader(fh)}


def find(scores, name):
    for d in DIRS:
        f = os.path.join(scores, d, f'{name}_per_image.csv')
        if os.path.isfile(f):
            return f
    raise FileNotFoundError(name)


DUPLICATES = ('HVI-CIDNet (official)', 'DDA-LFNet-C')


def summarise(A, L, names, g):
    """Kendall tau and spreads of the method means, with intervals resampling LOLv1 test scenes and LSRW pairs"""
    ids = np.unique(g); members = [np.flatnonzero(g == i) for i in ids]
    rng = np.random.default_rng(0)

    def stats(a, l):
        ma, ml = a.mean(1), l.mean(1)
        return kendalltau(ma, ml)[0], np.ptp(ma), np.ptp(ml)
    t0, s1, s2 = stats(A, L)
    boots = []
    for _ in range(10000):
        ia = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        il = rng.integers(0, L.shape[1], L.shape[1])
        boots.append(stats(A[:, ia], L[:, il]))
    b = np.array(boots)
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {'methods': names, 'lolv1_means': A.mean(1).tolist(), 'lsrw_means': L.mean(1).tolist(),
            'kendall_tau': float(t0), 'kendall_tau_ci95': ci(b[:, 0]),
            'spread_lolv1': float(s1), 'spread_lolv1_ci95': ci(b[:, 1]),
            'spread_lsrw': float(s2), 'spread_lsrw_ci95': ci(b[:, 2]),
            'spread_ratio': float(s2 / s1), 'spread_ratio_ci95': ci(b[:, 2] / b[:, 1]),
            'rank_lolv1': (np.argsort(np.argsort(-A.mean(1))) + 1).tolist(),
            'rank_lsrw': (np.argsort(np.argsort(-L.mean(1))) + 1).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--scores', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = {}
    for key in ('psnr', 'psnr_gtmean'):
        names, V1, LS = [], [], []
        for label, n in SUPERVISED:
            v1 = read(find(args.scores, f'{n}_lolv1'), key)
            ls = {**read(find(args.scores, f'{n}_lsrw_huawei'), key), **{'n' + k: v for k, v in
                                                                         read(find(args.scores, f'{n}_lsrw_nikon'), key).items()}}
            names.append(label); V1.append(v1); LS.append(ls)
        for label, runs in OURS:
            v1s = [read(os.path.join(ROOT, 'kaggle_runs', r, 'results', f'{c}_seed{s}_per_image.csv'), key) for r, c, s in runs]
            lss = []
            for r, c, s in runs:
                h = read(find(args.scores, f'ours_{c}_seed{s}_lsrw_huawei'), key)
                k_ = read(find(args.scores, f'ours_{c}_seed{s}_lsrw_nikon'), key)
                lss.append({**h, **{'n' + k: v for k, v in k_.items()}})
            names.append(label)
            V1.append({f: np.mean([d[f] for d in v1s]) for f in v1s[0]})
            LS.append({f: np.mean([d[f] for d in lss]) for f in lss[0]})
        f1 = sorted(V1[0]); fl = sorted(LS[0])
        assert all(sorted(d) == f1 for d in V1) and all(sorted(d) == fl for d in LS), 'file sets differ'
        A = np.array([[d[f] for f in f1] for d in V1])        # (methods, 15)
        L = np.array([[d[f] for f in fl] for d in LS])        # (methods, 39)
        g = lolv1_groups([f.replace('low', '') for f in f1])
        out[key] = summarise(A, L, names, g)
        # one entry per network: HVI-CIDNet's official-script outputs and DDA-LFNet-C are left out (two entries of
        # one network are not independent ranks)
        keep = [i for i, n in enumerate(names) if n not in DUPLICATES]
        out[key]['one_per_network'] = summarise(A[keep], L[keep], [names[i] for i in keep], g)
        for tag, o in (('all entries', out[key]), ('one per network', out[key]['one_per_network'])):
            print(f"{key}, {tag} ({len(o['methods'])}): Kendall tau {o['kendall_tau']:+.2f} "
                  f"[{o['kendall_tau_ci95'][0]:+.2f}, {o['kendall_tau_ci95'][1]:+.2f}]; "
                  f"spread LOLv1 {o['spread_lolv1']:.2f} dB [{o['spread_lolv1_ci95'][0]:.2f}, {o['spread_lolv1_ci95'][1]:.2f}], "
                  f"LSRW {o['spread_lsrw']:.2f} dB [{o['spread_lsrw_ci95'][0]:.2f}, {o['spread_lsrw_ci95'][1]:.2f}], "
                  f"ratio {o['spread_ratio']:.2f} [{o['spread_ratio_ci95'][0]:.2f}, {o['spread_ratio_ci95'][1]:.2f}]")
        o = out[key]
        for n, r1, r2, a, l in zip(names, o['rank_lolv1'], o['rank_lsrw'], o['lolv1_means'], o['lsrw_means']):
            print(f'   {n:22s} LOLv1 {a:6.2f} (#{r1:2d})   LSRW {l:6.2f} (#{r2:2d})')
    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
