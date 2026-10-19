#!/usr/bin/env python
"""Does a LOL-trained model score higher on test images it saw during training? A difference-in-differences test
on the LOLv2-Real test set, which needs no retraining.

86 of the 100 LOLv2-Real test inputs are LOLv1 training inputs (identical thumbnails). A model trained on LOLv1 has
therefore seen those inputs (with LOLv1's references) but not the other 14; a model trained on LOLv2-Real has seen
none of the 100. For each method with released weights for both datasets, the gap between the unseen and the seen
inputs is computed with both sets of weights; the gap of the LOLv2-Real weights measures how much harder the unseen
inputs are, so

    recall effect = (unseen - seen | LOLv1 weights) - (unseen - seen | LOLv2-Real weights)

is negative when having trained on an image helps beyond its difficulty. The unseen pairs are split further by their
reference: re-captures, whose reference is identical to a LOLv1 training reference (same scene, another input
exposure; 5), and novel scenes, whose reference is not (9). Three of the unseen inputs are LOLv1 test inputs, on which
released LOLv1 checkpoints may have been selected; the effect is also given without them. DDA-LFNet held 4 of the 86
pairs out for validation, so they are left out of its seen set (and of the pooled estimate for DDA-LFNet). Metrics: PSNR and PSNR after GT-mean (which removes the darker LOLv2-Real references' brightness offset,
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
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))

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
    v2_low = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test', 'Low')
    files = sorted(os.listdir(v2_low))
    keys = [f.replace('low', '') for f in files]

    # which test pairs are LOLv1 training pairs (identical inputs), and which share a LOLv1 training reference
    # (audit/recall_split.py: identical 64 x 64 grey thumbnails)
    split = json.load(open(os.path.join(ROOT, 'audit', 'recall_split_lolv1.json')))
    exact = np.array([f in split['lolv2_test_input_identical'] for f in files])
    ref_seen = np.array([f in split['lolv2_test_reference_identical'] for f in files])
    cat = np.where(exact, 'seen', np.where(ref_seen, 'recapture', 'novel'))
    lolv1_test = np.array([f in split['lolv2_test_input_is_lolv1_test'] for f in files])
    held_out = {f for f, m in split['lolv2_test_input_identical'].items() if set(m) & set(split['standard_validation_in_removed'])}
    ours_val = np.array([f in held_out for f in files])          # DDA-LFNet's validation pairs (not trained on)
    # scenes as in audit/bootstrap.py: test pairs whose references are identical are one scene (43)
    from bootstrap import scene_groups
    v2_high = os.path.join(args.data, 'LOL-v2', 'Real_captured', 'Test', 'Normal')
    highs = [f.replace('low', 'normal') for f in files]
    sc = scene_groups(v2_high, highs)
    groups = np.array([sc[h] for h in highs])
    out = {'n_seen': int(exact.sum()), 'n_unseen_recapture': int((cat == 'recapture').sum()),
           'n_unseen_novel': int((cat == 'novel').sum()),
           'unseen_files': [f for f, c in zip(files, cat) if c != 'seen'],
           'categories': dict(zip(files, cat.tolist())), 'unseen_lolv1_test': [f for f, t in zip(files, lolv1_test) if t],
           'ddalfnet_validation_pairs': sorted(held_out),
           'n_scenes': int(len(np.unique(groups))), 'methods': {}}
    print(f"seen {out['n_seen']}, unseen {100 - out['n_seen']} (re-captures of a LOLv1 training scene "
          f"{out['n_unseen_recapture']}, novel scenes {out['n_unseen_novel']}); {out['n_scenes']} scenes")
    out['n_scenes_unseen'] = int(len(np.unique(groups[cat != 'seen'])))
    out['n_scenes_novel'] = int(len(np.unique(groups[cat == 'novel'])))

    # an exposure prior instead of recall? mean reference luminance (Rec. 601 luma, as audit/lolv2_brightness.py)
    # of each group, against the mean over the LOLv1 training references
    from PIL import Image
    lum = lambda path: float((np.asarray(Image.open(path).convert('RGB'), np.float64) / 255 @ [0.299, 0.587, 0.114]).mean())
    v1_high = os.path.join(args.data, 'LOLdataset', 'our485', 'high')
    m1 = float(np.mean([lum(os.path.join(v1_high, f)) for f in sorted(os.listdir(v1_high))]))
    ref = np.array([lum(os.path.join(v2_high, h)) for h in highs])
    out['reference_luminance'] = {'lolv1_train_mean': m1, **{
        c: {'mean': float(ref[cat == c].mean()), 'mean_abs_from_lolv1_mean': float(np.abs(ref[cat == c] - m1).mean())}
        for c in ('seen', 'recapture', 'novel')}}
    out['reference_luminance']['unseen'] = {'mean': float(ref[cat != 'seen'].mean()),
                                            'mean_abs_from_lolv1_mean': float(np.abs(ref[cat != 'seen'] - m1).mean())}
    print(f"unseen pairs in {out['n_scenes_unseen']} scenes (novel {out['n_scenes_novel']}); reference luminance: LOLv1 "
          f"training mean {m1:.3f}; " + ', '.join(f"{c} {v['mean']:.3f} (|diff| {v['mean_abs_from_lolv1_mean']:.3f})"
                                                   for c, v in out['reference_luminance'].items() if c != 'lolv1_train_mean'))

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

    def did(A, B, u, s):
        """(unseen - seen | LOLv1 weights) - (unseen - seen | LOLv2-Real weights); NaN entries are not used"""
        return float((np.nanmean(A[:, u]) - np.nanmean(A[:, s])) - (np.nanmean(B[:, u]) - np.nanmean(B[:, s])))
    for label, (f1, f2) in entries.items():
        res = {}
        for key in ('psnr', 'psnr_gtmean'):
            A = np.array([[read(f, key)[k] for k in keys] for f in f1])     # (seeds, images), LOLv1 weights
            B = np.array([[read(f, key)[k] for k in keys] for f in f2])     # LOLv2-Real weights
            if label == 'DDA-LFNet':
                A[:, ours_val] = np.nan
                B[:, ours_val] = np.nan

            def stat(idx, A=A, B=B, mask_u=unseen):
                s, u = idx[seen[idx]], idx[mask_u[idx]]
                if len(s) == 0 or len(u) == 0:
                    return None
                a, b = A[rng.integers(0, len(A), len(A))], B[rng.integers(0, len(B), len(B))]
                return did(a, b, u, s)
            res[key] = {
                'gap_lolv1_weights': float(np.nanmean(A[:, unseen]) - np.nanmean(A[:, seen])),
                'gap_lolv2_weights': float(np.nanmean(B[:, unseen]) - np.nanmean(B[:, seen])),
                'recall_effect': did(A, B, unseen, seen),
                'ci95': boot(stat, groups),
                'recall_effect_novel_only': did(A, B, cat == 'novel', seen),
                'recall_effect_recapture_only': did(A, B, cat == 'recapture', seen),
                'recall_effect_without_lolv1_test': did(A, B, unseen & ~lolv1_test, seen),
                'n_seeds': [len(A), len(B)]}
            with warnings.catch_warnings():   # DDA-LFNet's validation pairs are NaN for every seed
                warnings.simplefilter('ignore', RuntimeWarning)
                pooled.setdefault(key, []).append((np.nanmean(A, 0), np.nanmean(B, 0), label))
        out['methods'][label] = res
        r, g = res['psnr'], res['psnr_gtmean']
        print(f"{label:18s} recall effect PSNR {r['recall_effect']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  "
              f"GT-mean {g['recall_effect']:+.2f} [{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]  "
              f"(gaps {r['gap_lolv1_weights']:+.2f} / {r['gap_lolv2_weights']:+.2f} dB)")
    # all methods together (equal weight per method): is there a recall effect on average?
    for key, pairs in pooled.items():
        A = np.stack([a for a, _, _ in pairs]); B = np.stack([b for _, b, _ in pairs])
        D = (A - B)                                                          # (methods, images)
        # the nine other methods alone: is our model, whose global stage is supervised with each pair's reference
        # histogram, more prone to recall than the rest?
        others = np.array([m != 'DDA-LFNet' for _, _, m in pairs])

        def pooled_stat(u_mask, rows=slice(None)):
            return lambda idx: float(np.nanmean(D[rows][:, idx[u_mask[idx]]]) - np.nanmean(D[rows][:, idx[seen[idx]]])) \
                if u_mask[idx].any() and seen[idx].any() else None
        o = out[f'pooled_{key}'] = {'n_methods': len(pairs)}
        if not others.all():
            o['recall_effect_without_ddalfnet'] = float(np.nanmean(D[others][:, unseen]) - np.nanmean(D[others][:, seen]))
            o['ci95_without_ddalfnet'] = boot(pooled_stat(unseen, others), groups)
            print(f"pooled over the {int(others.sum())} other methods, {key}: {o['recall_effect_without_ddalfnet']:+.2f} "
                  f"[{o['ci95_without_ddalfnet'][0]:+.2f}, {o['ci95_without_ddalfnet'][1]:+.2f}]")
        # without MobileIE, whose LOLv2-Real training configuration is not published (its control weights may have
        # seen LOLv1 pairs) and whose LOLv2-Real output nearly matches the darker test references
        keep = np.array([m != 'MobileIE' for _, _, m in pairs])
        if not keep.all():
            o['recall_effect_without_mobileie'] = float(np.nanmean(D[keep][:, unseen]) - np.nanmean(D[keep][:, seen]))
            o['ci95_without_mobileie'] = boot(pooled_stat(unseen, keep), groups)
            print(f"pooled without MobileIE ({int(keep.sum())} methods), {key}: {o['recall_effect_without_mobileie']:+.2f} "
                  f"[{o['ci95_without_mobileie'][0]:+.2f}, {o['ci95_without_mobileie'][1]:+.2f}]")
        for tag, u in (('', unseen), ('_without_lolv1_test', unseen & ~lolv1_test),
                       ('_recapture_only', cat == 'recapture'), ('_novel_only', cat == 'novel')):
            o['recall_effect' + tag] = float(np.nanmean(D[:, u]) - np.nanmean(D[:, seen]))
            o['ci95' + tag] = boot(pooled_stat(u), groups)
            print(f"pooled over {len(pairs)} methods, {key}{tag}: {o['recall_effect' + tag]:+.2f} "
                  f"[{o['ci95' + tag][0]:+.2f}, {o['ci95' + tag][1]:+.2f}]")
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
