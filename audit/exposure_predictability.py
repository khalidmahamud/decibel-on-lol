#!/usr/bin/env python
"""Is the reference exposure predictable from the low-light input?

Ridge regression with 5-fold cross-validation over the LOLv1 training pairs:
target = mean luminance (and 10/50/90% quantiles) of the reference image;
features = 64-bin input histogram and/or ImageNet ResNet-18 features of the
brightness-normalised input.

    python audit/exposure_predictability.py --root <LOLdataset>/our485 [--grouped]

--grouped: folds made of whole scenes (audit/scene_clusters_lolv1.json), so that no re-capture of a scene is in the
training and the held-out fold at the same time; the default folds are random over pairs.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torchvision

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddalfnet.data import find_pairs, load_rgb, to_tensor  # noqa: E402
from ddalfnet.models import histogram, rgb_to_ycbcr  # noqa: E402


def scene_folds(names, k=5, seed=0):
    """k folds of whole scenes: scenes in random order, each added to the currently smallest fold"""
    # SCENE_CLUSTERS: another cluster file, e.g. scene_clusters_lolv1_viewpoint.json (re-captures with a small change
    # of viewpoint merged; audit/scene_clusters.py --deep)
    name = os.environ.get('SCENE_CLUSTERS', 'scene_clusters_lolv1.json')
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name)) as fh:
        scene = json.load(fh)['scene']
    ids = np.array([scene[f'train/{n}'] for n in names])
    order = np.random.RandomState(seed).permutation(np.unique(ids))
    folds = [[] for _ in range(k)]
    for s in order:
        min(folds, key=len).extend(np.nonzero(ids == s)[0].tolist())
    return [np.array(sorted(f)) for f in folds]


def cv_r2(X, t, lam, folds):
    pred = np.zeros_like(t)
    for f in folds:
        tr = np.setdiff1d(np.arange(len(t)), f)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        Xs = (X - mu) / sd
        A = np.c_[Xs[tr], np.ones(len(tr))]
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ t[tr])
        pred[f] = np.c_[Xs[f], np.ones(len(f))] @ w
    return 1 - ((pred - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--root', required=True, help='folder with low/ and high/ (e.g. LOLdataset/our485)')
    p.add_argument('--grouped', action='store_true', help='folds of whole scenes')
    args = p.parse_args()
    torch.set_grad_enabled(False)

    net = torchvision.models.resnet18(weights='IMAGENET1K_V1').eval()
    net.fc = torch.nn.Identity()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    H, F, Y, Q = [], [], [], []
    pairs = find_pairs(args.root, 'low', 'high')
    for lo, hi in pairs:
        x, y = to_tensor(load_rgb(lo))[None], to_tensor(load_rgb(hi))[None]
        H.append(histogram(rgb_to_ycbcr(x)[:, :1], 64)[0].numpy())
        xn = (x / x.mean().clamp_min(1e-3) * 0.45).clamp(0, 1)
        xn = torch.nn.functional.interpolate(xn, size=(224, 224), mode='bilinear', align_corners=False)
        F.append(net((xn - mean) / std)[0].numpy())
        yy = rgb_to_ycbcr(y)[:, :1].flatten().numpy()
        Y.append(yy.mean())
        Q.append(np.quantile(yy, [0.1, 0.5, 0.9]))
    H, F, Y, Q = map(np.array, (H, F, Y, Q))

    if args.grouped:
        folds = scene_folds([os.path.basename(lo) for lo, _ in pairs])
    else:
        folds = np.array_split(np.random.RandomState(0).permutation(len(Y)), 5)
    print(f'{len(Y)} pairs; reference mean luminance std {Y.std():.3f}; 5-fold CV R^2 (0 = predicting the mean); '
          f'folds {"of whole scenes" if args.grouped else "random"}')
    for name, X in [('input histogram', H), ('ResNet-18 features', F), ('both', np.c_[H, F])]:
        r2, lam = max(((cv_r2(X, Y, lam, folds), lam) for lam in [1, 10, 100, 1000, 10000]), key=lambda z: z[0])
        q = cv_r2(X, Q, lam, folds)
        print(f'  {name:20s} mean luminance R^2 {r2:+.3f}   quantiles 10/50/90% {np.round(q, 3).tolist()}')


if __name__ == '__main__':
    main()
