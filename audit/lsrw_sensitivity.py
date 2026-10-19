#!/usr/bin/env python
"""How sensitive is the rank transfer from LOLv1 to LSRW (audit/rank_transfer.py) to the choice of LSRW pairs?

The main analysis uses the 39 LSRW test pairs whose input and reference have the same size. Here the same statistics
(Kendall's tau between the method means on the LOLv1 test set and on LSRW, the spreads and their ratio, one entry per
network) are computed for each camera separately (23 Huawei, 16 Nikon pairs) and for all 50 pairs. For the 11 pairs
whose sizes differ, the reference is brought to the size of the output (that of the input): the 4 Nikon references
have the input's aspect ratio (960x640 or 600x400 against 600x400 or 960x640) and are resized; the 7 Huawei references
are 960x720 (4:3) against 600x400 inputs (3:2), so they are first centre-cropped to 3:2 and then resized (bicubic).
Their framing may still differ from the input's, so the all-50 result is a sensitivity check, not a replacement.

    python audit/lsrw_sensitivity.py --scores <eval_state> --data <LLIE_DATASETS> --ours <folder with seed*/{Huawei,Nikon}> \
        --output audit/lsrw_sensitivity.json
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from bootstrap import lolv1_groups  # noqa: E402
from rank_transfer import SUPERVISED, DUPLICATES, read, find, summarise  # noqa: E402
from ddalfnet.metrics import psnr, gt_mean_scale  # noqa: E402

OURS = [('run4', 42), ('run7a', 123), ('run7a', 456)]


def reference(path, size):
    """reference as float array of the given (width, height), adjusted as described in the docstring"""
    im = Image.open(path).convert('RGB')
    if im.size != size:
        w, h = im.size
        if abs(w / h - size[0] / size[1]) > 1e-3:          # different aspect ratio: centre crop to the output's
            ar = size[0] / size[1]
            if w / h > ar:
                nw = round(h * ar); im = im.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
            else:
                nh = round(w / ar); im = im.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
        im = im.resize(size, Image.BICUBIC)
    return np.asarray(im, dtype=np.float64) / 255.0


def score_folder(out_dir, ref_dir):
    """per-image PSNR and GT-mean PSNR of every output in out_dir against the references in ref_dir"""
    res = {}
    for f in sorted(os.listdir(ref_dir)):
        stem = os.path.splitext(f)[0]
        o = Image.open(os.path.join(out_dir, stem + '.png')).convert('RGB')
        p = np.asarray(o, dtype=np.float64) / 255.0
        t = reference(os.path.join(ref_dir, f), o.size)
        res[stem] = {'psnr': psnr(p, t), 'psnr_gtmean': psnr(gt_mean_scale(p, t), t)}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--scores', required=True, help='eval_state folder (scores_*/ and baseline_outputs/)')
    ap.add_argument('--data', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    lsrw = os.path.join(a.data, 'LSRW')
    matched = {c: [os.path.splitext(f)[0] for f in sorted(os.listdir(f'{lsrw}/{c}/high'))
                   if Image.open(f'{lsrw}/{c}/high/{f}').size == Image.open(f'{lsrw}/{c}/low/{f}').size]
               for c in ('Huawei', 'Nikon')}
    names, v1, ls = [], [], []
    for label, stem in SUPERVISED:
        if label in DUPLICATES:
            continue
        names.append(label)
        v1.append({k: {'psnr': x, 'psnr_gtmean': y} for (k, x), y in zip(read(find(a.scores, f'{stem}_lolv1'), 'psnr').items(),
                                                                       read(find(a.scores, f'{stem}_lolv1'), 'psnr_gtmean').values())})
        ls.append({c: score_folder(f'{a.scores}/baseline_outputs/{stem}/lsrw_{c.lower()}', f'{lsrw}/{c}/high')
                   for c in ('Huawei', 'Nikon')})
    names.append('DDA-LFNet')
    seeds_v1 = [{k: {'psnr': x, 'psnr_gtmean': y} for (k, x), y in zip(
        read(os.path.join(ROOT, 'kaggle_runs', r, 'results', f'lolv1_seed{s}_per_image.csv'), 'psnr').items(),
        read(os.path.join(ROOT, 'kaggle_runs', r, 'results', f'lolv1_seed{s}_per_image.csv'), 'psnr_gtmean').values())}
        for r, s in OURS]
    v1.append({k: {m: float(np.mean([d[k][m] for d in seeds_v1])) for m in ('psnr', 'psnr_gtmean')} for k in seeds_v1[0]})
    seeds_ls = [{c: score_folder(f'{a.ours}/seed{s}/{c}', f'{lsrw}/{c}/high') for c in ('Huawei', 'Nikon')} for _, s in OURS]
    ls.append({c: {k: {m: float(np.mean([d[c][k][m] for d in seeds_ls])) for m in ('psnr', 'psnr_gtmean')}
                   for k in seeds_ls[0][c]} for c in ('Huawei', 'Nikon')})
    f1 = sorted(v1[0]); g = lolv1_groups([f.replace('low', '') for f in f1])
    subsets = {'matched_39': [(c, k) for c in ('Huawei', 'Nikon') for k in matched[c]],
               'huawei_23': [('Huawei', k) for k in matched['Huawei']],
               'nikon_16': [('Nikon', k) for k in matched['Nikon']],
               'all_50': [(c, k) for c in ('Huawei', 'Nikon') for k in sorted(ls[0][c])]}
    out = {'methods': names, 'n_pairs': {s: len(v) for s, v in subsets.items()}}
    for key in ('psnr', 'psnr_gtmean'):
        A = np.array([[d[f][key] for f in f1] for d in v1])
        for sname, sub in subsets.items():
            L = np.array([[d[c][k][key] for c, k in sub] for d in ls])
            o = summarise(A, L, names, g)
            out[f'{key}_{sname}'] = o
            print(f"{key:11s} {sname:10s} ({len(sub)} pairs): tau {o['kendall_tau']:+.2f} "
                  f"[{o['kendall_tau_ci95'][0]:+.2f}, {o['kendall_tau_ci95'][1]:+.2f}]; spread ratio {o['spread_ratio']:.2f} "
                  f"[{o['spread_ratio_ci95'][0]:.2f}, {o['spread_ratio_ci95'][1]:.2f}]; LSRW ranks "
                  + ' '.join(f"{n.split(' ')[0]}:{r}" for n, r in zip(names, o['rank_lsrw'])))
    json.dump(out, open(a.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
