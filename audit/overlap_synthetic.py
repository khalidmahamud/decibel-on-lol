#!/usr/bin/env python
"""Overlap check of LOLv2-Synthetic, which the audit does not evaluate: within its own training and test sets, and
against LOLv1 and LOLv2-Real.

Images are compared with the criteria of the main overlap and scene analyses: exact identity of the decoded pixels
(SHA-256 of the RGB uint8 array); 64 x 64 grayscale thumbnails differing by less than 0.05 on a 0-255 scale
(scripts/check_overlap.py), within LOLv2-Synthetic only, as its images are 384 x 384 and those of LOLv1 and
LOLv2-Real 600 x 400; brightness-normalised 24 x 36 thumbnails within the re-capture threshold
(audit/scene_recapture.py), within LOLv2-Synthetic; and, across all three datasets, ImageNet ResNet-18 features of
the references (audit/scene_clusters.py), whose cosine similarity is insensitive to the different sizes, counted at
the scene threshold 0.95. The pairs of highest similarity are listed for a visual check.

    python audit/overlap_synthetic.py --data <LLIE_DATASETS> --output audit/overlap_synthetic.json
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'audit'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from check_overlap import list_images, thumbnail as gray_thumbnail  # noqa: E402
from scene_recapture import THRESHOLD, thumbnail as scene_thumbnail  # noqa: E402
from scene_clusters import reference_features  # noqa: E402

COSINE = 0.95


def pixel_hash(path):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(Image.open(path).convert('RGB'))).tobytes()).hexdigest()


def nearest(q, r, dist):
    """for each row of q, the smallest distance to a row of r and its index"""
    d = dist(q, r)
    return d.min(1), d.argmin(1)


def mad(q, r):
    return np.stack([np.abs(r - x).mean((1, 2)) for x in q])


def msd(q, r):
    return np.stack([((r - x) ** 2).mean(1) for x in q])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    syn = os.path.join(a.data, 'LOL-v2', 'Synthetic')
    real = os.path.join(a.data, 'LOL-v2', 'Real_captured')
    v1 = os.path.join(a.data, 'LOLdataset')
    d = {'syn train low': f'{syn}/Train/Low', 'syn train high': f'{syn}/Train/Normal',
         'syn test low': f'{syn}/Test/Low', 'syn test high': f'{syn}/Test/Normal',
         'v1 low': [f'{v1}/our485/low', f'{v1}/eval15/low'], 'v1 high': [f'{v1}/our485/high', f'{v1}/eval15/high'],
         'real low': [f'{real}/Train/Low', f'{real}/Test/Low'], 'real high': [f'{real}/Train/Normal', f'{real}/Test/Normal']}
    files = {k: list_images(v if isinstance(v, list) else [v]) for k, v in d.items()}
    px = {k: [pixel_hash(f) for f in v] for k, v in files.items()}
    out = {'n': {k: len(v) for k, v in files.items()}, 'pixel_identical': {}, 'thumbnail': {}, 'features': {}}
    for q, refs in [('syn test low', ['syn train low']), ('syn test high', ['syn train high']),
                    ('syn test low', ['syn test high', 'syn train high']),
                    ('syn train low', ['v1 low', 'real low']), ('syn test low', ['v1 low', 'real low']),
                    ('syn train high', ['v1 high', 'real high']), ('syn test high', ['v1 high', 'real high'])]:
        rp = set().union(*[px[r] for r in refs])
        out['pixel_identical'][q + ' | ' + ', '.join(refs)] = sum(h in rp for h in px[q])
    # duplicates inside each set
    for k in ('syn train low', 'syn train high', 'syn test low', 'syn test high'):
        out['pixel_identical'][k + ' | itself (duplicates)'] = len(px[k]) - len(set(px[k]))
    for k, v in out['pixel_identical'].items():
        print(f'pixels  {k:50s} {v}')
    # thumbnails within LOLv2-Synthetic: test against training
    for kind in ('low', 'high'):
        g = {s: np.stack([gray_thumbnail(f) for f in files[f'syn {s} {kind}']]) for s in ('train', 'test')}
        m, _ = nearest(g['test'], g['train'], mad)
        t = {s: np.stack([scene_thumbnail(f) for f in files[f'syn {s} {kind}']]) for s in ('train', 'test')}
        n, _ = nearest(t['test'], t['train'], msd)
        out['thumbnail'][f'syn test {kind} | syn train {kind}'] = {
            'gray64_identical': int((m < 0.05).sum()), 'gray64_min': float(m.min()),
            'scene_recapture': int((n < THRESHOLD).sum()), 'scene_min': float(n.min()), 'scene_threshold': THRESHOLD}
        print(f'thumbs  syn test {kind} | syn train {kind}: ', out['thumbnail'][f'syn test {kind} | syn train {kind}'])
    # reference features across datasets
    feats = {k: reference_features(files[k]) for k in ('syn train high', 'syn test high', 'v1 high', 'real high')}
    for q, r in [('syn test high', 'syn train high'), ('syn train high', 'v1 high'), ('syn test high', 'v1 high'),
                 ('syn train high', 'real high'), ('syn test high', 'real high')]:
        c = feats[q] @ feats[r].T
        best = c.max(1)
        top = np.argsort(-best)[:5]
        out['features'][f'{q} | {r}'] = {
            'at_or_above_0.95': int((best >= COSINE).sum()), 'max': float(best.max()),
            'top': [(os.path.basename(files[q][i]), os.path.relpath(files[r][int(c[i].argmax())], a.data), float(best[i]))
                    for i in top]}
        print(f'feature {q} | {r}: >=0.95 {int((best >= COSINE).sum())}, max {best.max():.3f}; top',
              out['features'][f'{q} | {r}']['top'][:3])
    json.dump(out, open(a.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
