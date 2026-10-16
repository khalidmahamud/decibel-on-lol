#!/usr/bin/env python
"""A size-matched arm for the recall test with retraining (notebook part G4).

The arms of audit/recall_split.py differ in the 86 LOLv1 training pairs that are LOLv2-Real test pairs, and so also in
size (465 against 379 training pairs). The size-matched arm keeps the 86 and instead leaves out 86 other training
pairs, chosen as whole scenes (audit/scene_clusters_lolv1_viewpoint.json, so that no re-capture of a removed image
stays) whose reference luminance matches that of the 86 (Rec. 601 luma; smallest Kolmogorov-Smirnov distance
between the two sets of 86, found by a local search over whole scenes from 20 random starts, seed 0). It has the 379 pairs and, nearly, the
reference exposure of the arm without the 86 (configs/lolv1_nov2test.yaml), and the same validation split; the two
differ only in which 86 pairs were removed, so

    recall effect = (seen - unseen | size-matched arm) - (seen - unseen | without the 86)

is free of the difference in training-set size.

    python audit/recall_split_sizematched.py --data <LLIE_DATASETS> --output audit/recall_split_sizematched.json
"""
import argparse
import json
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def luma(path):
    return float((np.asarray(Image.open(path).convert('RGB'), np.float64) / 255 @ [0.299, 0.587, 0.114]).mean())


def ks(a, b):
    grid = np.sort(np.concatenate([a, b]))
    return float(np.max(np.abs(np.searchsorted(np.sort(a), grid, 'right') / len(a)
                               - np.searchsorted(np.sort(b), grid, 'right') / len(b))))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--draws', type=int, default=200000)
    p.add_argument('--starts', type=int, default=20)
    args = p.parse_args()
    split = json.load(open(os.path.join(ROOT, 'audit', 'recall_split_lolv1.json')))
    scene = json.load(open(os.path.join(ROOT, 'audit', 'scene_clusters_lolv1_viewpoint.json')))['scene']
    high = os.path.join(args.data, 'LOLdataset', 'our485', 'high')
    recall = sorted(split['removed'])
    others = split['train_without_v2test']
    lum = {f: luma(os.path.join(high, f)) for f in recall + others}
    target = np.array([lum[f] for f in recall])
    by_scene = {}
    for f in others:
        by_scene.setdefault(scene[f'train/{f}'], []).append(f)
    # scenes of the 379 that also hold a validation pair or another split's image stay whole: only scenes all of whose
    # training images are among the 379 can be removed
    blocked = {scene[f'train/{f}'] for f in split['validation'] + recall}
    pool = [s for s in by_scene if s not in blocked]
    rng = np.random.default_rng(0)
    n = len(recall)
    imgs = lambda chosen: np.array([lum[f] for s in chosen for f in by_scene[s]])

    def fill(chosen):
        """add random scenes of the pool until the chosen scenes hold exactly n images (None if that fails)"""
        chosen, total = list(chosen), sum(len(by_scene[s]) for s in chosen)
        for s in rng.permutation([s for s in pool if s not in chosen]):
            if total + len(by_scene[s]) <= n:
                chosen.append(s)
                total += len(by_scene[s])
            if total == n:
                return chosen
        return None
    # local search: from random starts, drop one or two chosen scenes and refill at random, keeping the change when the
    # Kolmogorov-Smirnov distance to the 86 does not grow
    best = (np.inf, None)
    for start in range(args.starts):
        cur = None
        while cur is None:
            cur = fill([])
        d_cur = ks(imgs(cur), target)
        for _ in range(args.draws // args.starts):
            drop = set(rng.choice(len(cur), size=min(len(cur), rng.integers(1, 3)), replace=False))
            cand = fill([s for i, s in enumerate(cur) if i not in drop])
            if cand is None:
                continue
            d = ks(imgs(cand), target)
            if d <= d_cur:
                cur, d_cur = cand, d
        if d_cur < best[0]:
            best = (d_cur, sorted(cur))
    removed = sorted((f for s in best[1] for f in by_scene[s]), key=lambda f: int(f.split('.')[0]))
    train = sorted(set(others) - set(removed) | set(recall), key=lambda f: int(f.split('.')[0]))
    without = np.array([lum[f] for f in others])
    matched = np.array([lum[f] for f in train])
    out = {'description': __doc__.split('\n\n')[0], 'removed_instead': removed, 'n_removed_scenes': len(best[1]),
           'train_with_v2test_size_matched': train, 'validation': split['validation'], 'ks_distance': best[0],
           'reference_luminance': {'recall_86': [float(target.mean()), float(target.std())],
                                   'removed_instead_86': [float(np.mean([lum[f] for f in removed])),
                                                          float(np.std([lum[f] for f in removed]))],
                                   'arm_without_86': [float(without.mean()), float(without.std())],
                                   'size_matched_arm': [float(matched.mean()), float(matched.std())]}}
    assert len(train) == len(others) and not set(train) & set(split['validation'])
    print(f"size-matched arm: {len(train)} training pairs; removed instead {len(removed)} pairs in {len(best[1])} scenes, "
          f"KS distance {best[0]:.3f}; reference luminance (mean, sd): " +
          ', '.join(f'{k} {v[0]:.3f} {v[1]:.3f}' for k, v in out['reference_luminance'].items()))
    json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
