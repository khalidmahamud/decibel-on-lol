#!/usr/bin/env python
"""Does a LOL-trained model score higher on test images it saw during training? A difference-in-differences test
on the LOLv2-Real test set, which needs no retraining.

86 of the 100 LOLv2-Real test inputs are LOLv1 training inputs (identical thumbnails). A model trained on LOLv1 has
therefore seen those inputs (with LOLv1's references) but not the other 14; a model trained on LOLv2-Real has seen
none of the 100. For each method with released weights for both datasets, the gap between the unseen and the seen
inputs is computed with both sets of weights; the gap of the LOLv2-Real weights measures how much harder the unseen
inputs are, so

    recall effect = (unseen - seen | LOLv1 weights) - (unseen - seen | LOLv2-Real weights)

is negative when having trained on an image helps beyond its difficulty. The unseen inputs are split further into
re-captures of a LOLv1 training scene (same scene, different exposure; audit/scene_recapture.py criterion) and
novel scenes. Metrics: PSNR and PSNR after GT-mean (which removes the darker LOLv2-Real references' brightness offset,
the same for both weights). 95 % intervals resample the 43 LOLv2-Real test scenes (identical references, as in
audit/bootstrap.py), 10000 times; for DDA-LFNet also its three seeds.

    python audit/recall_crossdataset.py --data <LLIE_DATASETS> --scores <eval_state> --output audit/recall_crossdataset.json
    python audit/recall_crossdataset.py --latex audit/recall_crossdataset.json      # table rows of the paper
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from scene_recapture import THRESHOLD, thumbnail  # noqa: E402

# method: (score name with LOLv1 weights on the LOLv2-Real test set, score name with the LOLv2-Real weights)
METHODS = {
    'Retinexformer': ('retinexformer', 'retinexformer'),
    'IAT': ('iat', 'iat'),
    'MobileIE': ('mobileie', 'mobileie'),
    'Multinex': ('multinex', 'multinex'),
    'HVI-CIDNet (raw)': ('hvi_cidnet_wperc_raw', 'hvi_cidnet_bestPSNR_raw'),
    'SNR-Aware': ('snr_aware', 'snr_aware'),
    'LLFlow': ('llflow', 'llflow'),
    'GLARE': ('glare', 'glare'),
    'GSAD': ('gsad', 'gsad'),
}


def grey_thumb(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert('L').resize((64, 64), Image.BILINEAR), np.float32)


def read(path, key):
    with open(path) as fh:
        return {r['file'].replace('normal', '').replace('low', ''): float(r[key]) for r in csv.DictReader(fh)}


def boot(diff_fn, groups, n=10000, seed=0):
    """mean and 95 % interval of a statistic of per-image arrays, resampling scenes"""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in ids]
    vals = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))])
        v = diff_fn(idx)
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--scores', required=True, help='eval_state folder (scores_all, scores, scores_xrecall)')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    v1_train = os.path.join(args.data, 'LOLdataset', 'our485', 'low')
    v2_low = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test', 'Low')
    files = sorted(os.listdir(v2_low))
    keys = [f.replace('low', '') for f in files]

    # which test inputs are LOLv1 training inputs, and which re-capture a LOLv1 training scene
    tr = sorted(os.listdir(v1_train))
    gt_tr = np.stack([grey_thumb(os.path.join(v1_train, f)) for f in tr])
    th_tr = np.stack([thumbnail(os.path.join(v1_train, f)) for f in tr])
    exact, scene_seen, nearest = [], [], []
    for f in files:
        g = grey_thumb(os.path.join(v2_low, f))
        d_exact = np.abs(gt_tr - g).mean(axis=(1, 2)).min()
        d_scene = ((th_tr - thumbnail(os.path.join(v2_low, f))) ** 2).mean(1).min()
        exact.append(d_exact < 0.05)
        scene_seen.append(d_scene < THRESHOLD)
        nearest.append((float(d_exact), float(d_scene)))
    exact, scene_seen = np.array(exact), np.array(scene_seen)
    cat = np.where(exact, 'seen', np.where(scene_seen, 'recapture', 'novel'))
    # scenes as in audit/bootstrap.py: test pairs whose references are identical are one scene (43)
    from bootstrap import scene_groups
    v2_high = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test', 'Normal')
    highs = [f.replace('low', 'normal') for f in files]
    sc = scene_groups(v2_high, highs)
    groups = np.array([sc[h] for h in highs])
    out = {'n_seen': int(exact.sum()), 'n_unseen_recapture': int((cat == 'recapture').sum()),
           'n_unseen_novel': int((cat == 'novel').sum()),
           'unseen_files': [f for f, c in zip(files, cat) if c != 'seen'],
           'categories': dict(zip(files, cat.tolist())), 'nearest_distances': dict(zip(files, nearest)),
           'n_scenes': int(len(np.unique(groups))), 'methods': {}}
    print(f"seen {out['n_seen']}, unseen {100 - out['n_seen']} (re-captures of a LOLv1 training scene "
          f"{out['n_unseen_recapture']}, novel scenes {out['n_unseen_novel']}); {out['n_scenes']} scenes")

    def scores(name, folder, suffix):
        path = os.path.join(args.scores, folder, f'{name}_{suffix}_per_image.csv')
        return path if os.path.isfile(path) else None

    entries = {}
    for label, (n1, n2) in METHODS.items():
        a = scores(n1, 'scores_xrecall', 'lolv2_real_v1w')
        b = scores(n2, 'scores_all', 'lolv2_real') or scores(n2, 'scores', 'lolv2_real')
        if a and b:
            entries[label] = ([a], [b])
        else:
            print(f'skip {label}: missing {"LOLv1-weight" if not a else "LOLv2-weight"} scores')
    ours1 = [os.path.join(args.scores, 'scores_xrecall', f'lolv1w_lolv2test_seed{s}_per_image.csv') for s in (42, 123, 456)]
    ours2 = [os.path.join(ROOT, 'kaggle_runs', r, 'results', f'lolv2_real_seed{s}_per_image.csv')
             for r, s in (('run7a', 42), ('run7b', 123), ('run7b', 456))]
    if all(os.path.isfile(f) for f in ours1 + ours2):
        entries['DDA-LFNet'] = (ours1, ours2)

    seen, unseen = cat == 'seen', cat != 'seen'
    rng = np.random.default_rng(1)
    pooled = {}
    for label, (f1, f2) in entries.items():
        res = {}
        for key in ('psnr', 'psnr_gtmean'):
            A = np.array([[read(f, key)[k] for k in keys] for f in f1])     # (seeds, images), LOLv1 weights
            B = np.array([[read(f, key)[k] for k in keys] for f in f2])     # LOLv2-Real weights

            def stat(idx, A=A, B=B, mask_u=unseen):
                s, u = idx[seen[idx]], idx[mask_u[idx]]
                if len(s) == 0 or len(u) == 0:
                    return None
                a, b = A[rng.integers(0, len(A), len(A))], B[rng.integers(0, len(B), len(B))]
                return float((a[:, u].mean() - a[:, s].mean()) - (b[:, u].mean() - b[:, s].mean()))
            full = np.arange(len(keys))
            res[key] = {
                'gap_lolv1_weights': float(A[:, unseen].mean() - A[:, seen].mean()),
                'gap_lolv2_weights': float(B[:, unseen].mean() - B[:, seen].mean()),
                'recall_effect': float((A[:, unseen].mean() - A[:, seen].mean()) - (B[:, unseen].mean() - B[:, seen].mean())),
                'ci95': boot(stat, groups),
                'recall_effect_novel_only': float((A[:, cat == 'novel'].mean() - A[:, seen].mean())
                                                  - (B[:, cat == 'novel'].mean() - B[:, seen].mean())),
                'recall_effect_recapture_only': float((A[:, cat == 'recapture'].mean() - A[:, seen].mean())
                                                      - (B[:, cat == 'recapture'].mean() - B[:, seen].mean()))
                if (cat == 'recapture').any() else None,
                'n_seeds': [len(A), len(B)]}
            pooled.setdefault(key, []).append((A.mean(0), B.mean(0)))
        out['methods'][label] = res
        r, g = res['psnr'], res['psnr_gtmean']
        print(f"{label:18s} recall effect PSNR {r['recall_effect']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  "
              f"GT-mean {g['recall_effect']:+.2f} [{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]  "
              f"(gaps {r['gap_lolv1_weights']:+.2f} / {r['gap_lolv2_weights']:+.2f} dB)")
    # all methods together (equal weight per method): is there a recall effect on average?
    for key, pairs in pooled.items():
        A = np.stack([a for a, _ in pairs]); B = np.stack([b for _, b in pairs])
        D = (A - B)                                                          # (methods, images)
        stat = lambda idx: float(D[:, idx[unseen[idx]]].mean() - D[:, idx[seen[idx]]].mean()) \
            if unseen[idx].any() and seen[idx].any() else None
        out[f'pooled_{key}'] = {'recall_effect': float(D[:, unseen].mean() - D[:, seen].mean()),
                                'ci95': boot(stat, groups), 'n_methods': len(pairs)}
        print(f"pooled over {len(pairs)} methods, {key}: {out[f'pooled_{key}']['recall_effect']:+.2f} "
              f"[{out[f'pooled_{key}']['ci95'][0]:+.2f}, {out[f'pooled_{key}']['ci95'][1]:+.2f}]")
    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=1)


def latex(path):
    """rows of the paper's recall table from a saved result, as the advantage on the trained-on pairs (minus the
    recall effect: positive when a model scores higher on test pairs it was trained on)"""
    d = json.load(open(path))
    f = lambda r: f"${-r['recall_effect']:+.2f}$ & $[{-r['ci95'][1]:+.2f}, {-r['ci95'][0]:+.2f}]$"
    for m, r in d['methods'].items():
        seeds = ' (3 seeds)' if r['psnr']['n_seeds'][0] > 1 else ''
        print(f"{m}{seeds} & {f(r['psnr'])} & {f(r['psnr_gtmean'])} \\\\")
    print('\\midrule')
    print(f"Pooled ({d['pooled_psnr']['n_methods']} methods) & {f(d['pooled_psnr'])} & {f(d['pooled_psnr_gtmean'])} \\\\")


if __name__ == '__main__':
    if '--latex' in sys.argv:
        latex(sys.argv[sys.argv.index('--latex') + 1])
    else:
        main()
