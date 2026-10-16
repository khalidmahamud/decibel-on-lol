#!/usr/bin/env python
"""The two references of each LOLv1 test input: LOLv1's (eval15/high) and that of the identical input in LOLv2-Real.
PSNR between them as they are and after the nested global fits of audit/error_decomposition_rgb.py (one brightness
scale, per-channel gains, 3x3+bias affine colour, per-channel monotone curves then affine), fitting each version to
the other, so that what remains is directly comparable with the local-restoration column of the paper's error
decomposition (the PSNR a method reaches after the same fit). The SHA-256 of each reference file, and one digest over
the 15 LOLv1 test reference files, identify the release of the dataset used.

With --outputs (the baseline outputs folder of baselines/run_baselines.py), also the LOLv1 test PSNR of each
supervised method's released LOLv1 checkpoint against either version of the references.

    python audit/reference_versions.py --data <LLIE_DATASETS> [--outputs <baseline_outputs>] [--output audit/reference_versions.json]
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from error_decomposition_rgb import METHODS, fits, psnr  # noqa: E402

STAGES = ['as is', 'GT-mean', 'gains', 'affine', 'curves+affine']


def file_sha(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def rgb(path):
    return (np.asarray(Image.open(path).convert("RGB"), np.float64) / 255).reshape(-1, 3)   # pixels x RGB, as fits() expects


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--outputs')
    p.add_argument('--output')
    args = p.parse_args()
    v1 = os.path.join(args.data, 'LOLdataset', 'eval15')
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured')
    h = lambda path: hashlib.sha256(np.asarray(Image.open(path).convert('RGB')).tobytes()).hexdigest()
    ref_of = {}                                       # LOLv2-Real input (pixel hash) -> its reference
    for part in ('Train', 'Test'):
        for f in os.listdir(os.path.join(v2, part, 'Low')):
            ref_of[h(os.path.join(v2, part, 'Low', f))] = os.path.join(v2, part, 'Normal', f.replace('low', 'normal'))
    rows = []
    for f in sorted(os.listdir(os.path.join(v1, 'low'))):
        a = rgb(os.path.join(v1, 'high', f))
        b = rgb(ref_of[h(os.path.join(v1, 'low', f))])
        r = {'file': f, 'v2_reference': os.path.relpath(ref_of[h(os.path.join(v1, 'low', f))], v2),
             'sha256_v1_reference': file_sha(os.path.join(v1, 'high', f)),
             'sha256_v2_reference': file_sha(ref_of[h(os.path.join(v1, 'low', f))])}
        for tag, (o, y) in (('v2_fitted_to_v1', (b, a)), ('v1_fitted_to_v2', (a, b))):
            r[tag] = dict(zip(STAGES, [float(x) for x in fits(o, y)]))
        rows.append(r)
        print(f, ' '.join(f"{r['v2_fitted_to_v1'][k]:.1f}" for k in STAGES), '|', ' '.join(f"{r['v1_fitted_to_v2'][k]:.1f}" for k in STAGES))
    # one digest over the 15 LOLv1 test reference files (sorted by name), to identify the release of the dataset
    out = {'stages': STAGES, 'images': rows, 'summary': {},
           'sha256_of_lolv1_test_reference_digests': hashlib.sha256(''.join(r['sha256_v1_reference'] for r in rows).encode()).hexdigest()}
    print('digest of the LOLv1 test reference files:', out['sha256_of_lolv1_test_reference_digests'])
    for tag in ('v2_fitted_to_v1', 'v1_fitted_to_v2'):
        out['summary'][tag] = {k: {q: float(np.percentile([r[tag][k] for r in rows], qq)) for q, qq in (('min', 0), ('median', 50), ('max', 100))}
                               | {'mean': float(np.mean([r[tag][k] for r in rows]))} for k in STAGES}
        print(tag, {k: f"{v['min']:.1f}-{v['max']:.1f} (median {v['median']:.1f}, mean {v['mean']:.1f})" for k, v in out['summary'][tag].items()})
    if args.outputs:
        out['methods'] = {}
        for label, name in METHODS:
            name = name['lolv1'] if isinstance(name, dict) else name
            d = os.path.join(args.outputs, name, 'lolv1')
            v = {'v1': [], 'v2': []}
            for r in rows:
                o = rgb(os.path.join(d, r['file']))
                v['v1'].append(psnr(o, rgb(os.path.join(v1, 'high', r['file']))))
                v['v2'].append(psnr(o, rgb(os.path.join(v2, r['v2_reference']))))
            m = out['methods'][label] = {k: float(np.mean(x)) for k, x in v.items()}
            m['difference'] = m['v2'] - m['v1']
            m['max_abs_image_difference'] = float(np.max(np.abs(np.subtract(v['v2'], v['v1']))))
            print(f"{label:18s} LOLv1 test PSNR against LOLv1 references {m['v1']:.2f}, against LOLv2-Real's {m['v2']:.2f} "
                  f"({m['difference']:+.2f}; per image up to {m['max_abs_image_difference']:.2f})")
        order = lambda k: [l for l, _ in sorted(out['methods'].items(), key=lambda kv: -kv[1][k])]
        out['rank_v1'], out['rank_v2'] = order('v1'), order('v2')
        print('order with LOLv1 references:', out['rank_v1']); print('order with LOLv2-Real references:', out['rank_v2'])
    if args.output:
        json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
