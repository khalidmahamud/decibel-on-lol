#!/usr/bin/env python
"""Scene-bootstrap intervals for the exposure tracking on the 15 LOLv1 test images: R^2 of each method's log mean output
luminance against the reference's (as in audit/exposure_tracking.py), of the nearest training scene's reference
(audit/scene_recapture.json), and the difference of each method from it. 95 % percentile intervals over the 14 scenes.

    python audit/exposure_tracking_intervals.py --data <LLIE_DATASETS> --outputs <baseline_outputs> --output audit/exposure_tracking_intervals.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'audit')]
from bootstrap import lolv1_groups  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from exposure_tracking import lum  # noqa: E402

METHODS = {'Retinexformer': 'retinexformer', 'IAT': 'iat', 'MobileIE': 'mobileie', 'Multinex': 'multinex', 'SNR-Aware': 'snr_aware',
           'LLFlow': 'llflow', 'GSAD': 'gsad', 'GLARE': 'glare', 'HVI-CIDNet (raw)': 'hvi_cidnet_wperc_raw'}
OURS = {'DDA-LFNet seed 42': 'run4/results/lolv1_seed42', 'DDA-LFNet seed 123': 'run7a/results/lolv1_seed123',
        'DDA-LFNet seed 456': 'run7a/results/lolv1_seed456'}


def r2(o, y):
    return 1 - ((o - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--outputs', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--n', type=int, default=10000)
    args = p.parse_args()
    high = os.path.join(args.data, 'LOLdataset/eval15/high')
    gts = {pair_key(f): os.path.join(high, f) for f in list_images(high)}
    keys = sorted(gts)
    y = np.log([lum(gts[k]) for k in keys])
    groups = lolv1_groups([os.path.basename(gts[k]) for k in keys])
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == i) for i in ids]
    rng = np.random.default_rng(0)
    picks = [np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(args.n)]
    rows = {r['file']: r['nearest_reference_luminance'] for r in json.load(open(os.path.join(ROOT, 'audit', 'scene_recapture.json')))['test']['rows']}
    near = np.log([rows[os.path.basename(gts[k])] for k in keys])
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    b_near = np.array([r2(near[q], y[q]) for q in picks])
    out = {'nearest_training_scene': {'r2_log': float(r2(near, y)), 'ci95': ci(b_near)}}
    dirs = {m: os.path.join(args.outputs, d, 'lolv1') for m, d in METHODS.items()}
    dirs.update({m: os.path.join(ROOT, 'kaggle_runs', d) for m, d in OURS.items()})
    for m, d in dirs.items():
        pred = {pair_key(f): os.path.join(d, f) for f in list_images(d)}
        o = np.log([lum(pred[k]) for k in keys])
        b = np.array([r2(o[q], y[q]) for q in picks])
        out[m] = {'r2_log': float(r2(o, y)), 'ci95': ci(b), 'minus_nearest_ci95': ci(b - b_near)}
        print(f"{m:20s} {r2(o, y):+.2f} [{out[m]['ci95'][0]:+.2f}, {out[m]['ci95'][1]:+.2f}]; minus nearest [{out[m]['minus_nearest_ci95'][0]:+.2f}, {out[m]['minus_nearest_ci95'][1]:+.2f}]")
    print('nearest', out['nearest_training_scene'])
    json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
