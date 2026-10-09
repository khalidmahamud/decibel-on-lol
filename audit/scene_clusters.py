#!/usr/bin/env python
"""Scene clusters of LOLv1 and LOLv2-Real, and scene-disjoint splits derived from them.

Two inputs show the same scene when their brightness-normalised 24 x 36 RGB thumbnails differ by less than 0.01 in
mean squared difference (the re-capture criterion of audit/scene_recapture.py); scenes are the connected components
of that relation over the training and test inputs together. From them:

* scene_disjoint_train: the official training set without the images whose scene occurs in the official test set, so
  that the official test set can be kept while no test scene is seen in training;
* scene_disjoint_validation: about 5 % of the remaining training images, chosen as whole scenes (seed 0), for
  checkpoint selection without scenes shared with training.

    python audit/scene_clusters.py --data <LLIE_DATASETS> --dataset lolv1 --output audit/scene_clusters_lolv1.json
    python audit/scene_clusters.py --data <LLIE_DATASETS> --dataset lolv2_real --output audit/scene_clusters_lolv2.json
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from ddalfnet.data import find_pairs  # noqa: E402
from scene_recapture import THRESHOLD, thumbnail  # noqa: E402

LAYOUT = {'lolv1': ('LOLdataset', 'our485/low', 'our485/high', 'eval15/low', 'eval15/high'),
          'lolv2_real': ('LOL-v2/Real_captured', 'Train/Low', 'Train/Normal', 'Test/Low', 'Test/Normal')}


def components(close):
    parent = list(range(len(close)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(close, 1))):
        parent[find(i)] = find(j)
    roots = [find(i) for i in range(len(close))]
    ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [ids[r] for r in roots]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--dataset', required=True, choices=list(LAYOUT))
    p.add_argument('--val_fraction', type=float, default=0.05)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    sub, trl, trh, tel, teh = LAYOUT[args.dataset]
    root = os.path.join(args.data, sub)
    train, test = find_pairs(root, trl, trh), find_pairs(root, tel, teh)
    pairs = [('train', lo) for lo, _ in train] + [('test', lo) for lo, _ in test]
    t = np.stack([thumbnail(lo) for _, lo in pairs])
    d = ((t[:, None] - t[None]) ** 2).mean(-1)
    scene = components(d < THRESHOLD)
    names = [os.path.basename(lo) for _, lo in pairs]
    split = [s for s, _ in pairs]
    test_scenes = {scene[i] for i in range(len(pairs)) if split[i] == 'test'}
    train_idx = [i for i in range(len(pairs)) if split[i] == 'train']
    disjoint = [i for i in train_idx if scene[i] not in test_scenes]
    # scene-disjoint validation: whole scenes, in random order, until the fraction is reached
    rng = np.random.RandomState(0)
    scenes = sorted({scene[i] for i in disjoint})
    rng.shuffle(scenes)
    target, val = args.val_fraction * len(disjoint), []
    for s in scenes:
        if len(val) >= target:
            break
        val += [i for i in disjoint if scene[i] == s]
    val_set = set(val)
    sizes = np.bincount(scene)
    out = {
        'criterion': f'brightness-normalised 24x36 thumbnails, mean squared difference < {THRESHOLD}, connected components',
        'n_train': len(train), 'n_test': len(test), 'n_scenes': int(len(sizes)),
        'n_test_scenes': len(test_scenes),
        'n_train_images_in_test_scenes': len(train_idx) - len(disjoint),
        'largest_scene': int(sizes.max()),
        'scene': {f'{split[i]}/{names[i]}': int(scene[i]) for i in range(len(pairs))},
        'scene_disjoint_train': [names[i] for i in disjoint if i not in val_set],
        'scene_disjoint_validation': [names[i] for i in val],
    }
    print(f"{args.dataset}: {out['n_scenes']} scenes over {len(pairs)} inputs (largest {out['largest_scene']}); "
          f"test: {len(test)} inputs in {len(test_scenes)} scenes; {out['n_train_images_in_test_scenes']} training "
          f"images share a scene with the test set; scene-disjoint split: {len(out['scene_disjoint_train'])} train / "
          f"{len(val)} validation")
    with open(args.output, 'w') as fh:
        json.dump(out, fh, indent=1)


if __name__ == '__main__':
    main()
