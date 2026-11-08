#!/usr/bin/env python
"""DDA-LFNet trained on the released approximately scene-disjoint splits (configs/lolv1_released.yaml,
configs/lolv2_real_released.yaml; viewpoint clusters, audit/scene_clusters_lolv1_viewpoint.json and its LOLv2-Real
counterpart), three seeds each, against the earlier runs: the standard split, scene-disjoint validation by thumbnails
(sdval) and, on LOLv1, training without the 21 pairs re-capturing test scenes by thumbnails (sdtrain). The released
LOLv1 training split also drops these, plus the 3 the feature criterion adds (437 training pairs, 24 validation).

Differences of the test-set means with 95 % intervals resampling test scenes and seeds (audit/bootstrap.py, boot),
for the validation-selected and the final checkpoint, PSNR and GT-mean PSNR.

    python audit/released_splits.py --lolv2_high <LOL-v2/Real_captured/Test/Normal> --output audit/released_splits.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from bootstrap import RUNS, boot, lolv1_groups, per_image_csv, scene_groups  # noqa: E402

THREE = lambda run: [(run, 42), (run, 123), (run, 456)]
ARMS = {
    'lolv1': {'standard': ([('run4', 42), ('run7a', 123), ('run7a', 456)], 'lolv1'),
              'sdval': (THREE('run21g1'), 'lolv1_sdval'), 'sdtrain': (THREE('run21g1'), 'lolv1_sdtrain'),
              'released': (THREE('run27released/g5a'), 'lolv1_released')},
    'lolv2': {'standard': ([('run7a', 42), ('run7b', 123), ('run7b', 456)], 'lolv2_real'),
              'sdval': (THREE('run21g2'), 'lolv2_real_sdval'),
              'released': (THREE('run27released/g5b'), 'lolv2_real_released')},
}


def load(runs, cfg, tag, key, files=None):
    sub, mid = ('results', '') if tag == 'selected' else ('results_final', '_final')
    sets = [per_image_csv(f'{RUNS}/{r}/{sub}/{cfg}{mid}_seed{s}_per_image.csv', key) for r, s in runs]
    files = files or sorted(sets[0])
    return np.array([[p[f] for f in files] for p in sets]), files


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--lolv2_high', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    out = {}
    for ds, arms in ARMS.items():
        runs, cfg = arms['released']
        if not os.path.isfile(f'{RUNS}/{runs[0][0]}/results_final/{cfg}_final_seed42_per_image.csv'):
            print(f'{ds}: released runs not available, skipped')
            continue
        _, files = load(*arms['standard'], 'selected', 'psnr')
        if ds == 'lolv1':
            groups = lolv1_groups(files)
        else:
            highs = {h.replace('normal', ''): h for h in os.listdir(args.lolv2_high)}
            sc = scene_groups(args.lolv2_high, [highs[f] for f in files])
            groups = [sc[highs[f]] for f in files]
        for tag in ('selected', 'final'):
            for key in ('psnr', 'psnr_gtmean'):
                x = {a: load(r, c, tag, key, files)[0] for a, (r, c) in arms.items()}
                for a, v in x.items():
                    out[f'{ds}_{a}_{tag}_{key}_per_seed'] = v.mean(1).round(3).tolist()
                parts = {'': np.ones(len(files), bool)}
                if ds == 'lolv1':
                    # LOLv1 test images that re-capture a training scene (viewpoint clusters; all but 179), the novel
                    # one, and 79 and 493, whose re-captures (training 81, 82 and 494) only the released split removes
                    with open(os.path.join(ROOT, 'audit', 'scene_clusters_lolv1_viewpoint.json')) as fh:
                        vp = json.load(fh)['scene']
                    trs = {v for k, v in vp.items() if k.startswith('train/')}
                    rec = np.array([vp[f'test/{f}'] in trs for f in files])
                    extra = np.array([os.path.splitext(f)[0] in ('79', '493') for f in files])
                    parts.update({'_recaptured': rec, '_novel': ~rec, '_79_493': extra})
                for other in [a for a in x if a != 'released']:
                    for part, m in parts.items():
                        k = f'{ds}_released_minus_{other}_{tag}_{key}{part}'
                        out[k] = boot(x['released'][:, m], x[other][:, m], np.asarray(groups)[m])
                        print(f"{k:58s} {out[k]['mean']:+.2f} [{out[k]['ci95'][0]:+.2f}, {out[k]['ci95'][1]:+.2f}]")
    json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
