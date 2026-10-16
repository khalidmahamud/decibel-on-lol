#!/usr/bin/env python
"""Why methods score higher on the LOLv1 test set against LOLv2-Real's references (audit/reference_versions.py):
the LOLv1 references that differ from the LOLv2-Real reference of the same input (the 15 test references and 2
training references; the other 483 training references are pixel-identical) are more saturated renditions of them.

For each of these 17: mean HSV saturation of both versions, and the PSNR between them as they are and after one
global saturation factor k applied to LOLv2-Real's version (blend with its own luma, x -> Y + k (x - Y), k by least
squares; k = 1.6 corresponds to PIL's ImageEnhance.Color(1.6)). For comparison, the mean saturation of all LOLv1 and
LOLv2-Real references. For the 13 LOLv1 test images with a same-viewpoint re-capture in the training set
(audit/scene_recapture.json), the PSNR of that training reference against either version (as is and after GT-mean)
and whether it is pixel-identical to LOLv2-Real's version. With --outputs, the mean saturation of each supervised
method's LOLv1 test outputs.

    python audit/reference_saturation.py --data <LLIE_DATASETS> [--outputs <baseline_outputs>] [--output audit/reference_saturation.json]
"""
import argparse
import hashlib
import json
import os

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = [('IAT', 'iat'), ('MobileIE', 'mobileie'), ('Multinex', 'multinex'), ('Retinexformer', 'retinexformer'),
           ('HVI-CIDNet (raw)', 'hvi_cidnet_wperc_raw'), ('SNR-Aware', 'snr_aware'), ('LLFlow', 'llflow'),
           ('GLARE', 'glare'), ('GSAD', 'gsad')]                       # as error_decomposition_rgb.py, LOLv1
LUMA = np.array([0.299, 0.587, 0.114])


def load(path):
    return np.asarray(Image.open(path).convert('RGB'), np.float64) / 255


def pixel_hash(path):
    return hashlib.sha256(np.asarray(Image.open(path).convert('RGB')).tobytes()).hexdigest()


def psnr(o, y):
    mse = float(np.mean((np.clip(o, 0, 1) - y) ** 2))
    return float('inf') if mse == 0 else -10 * np.log10(mse)


def saturation(x):
    mx, mn = x.max(2), x.min(2)
    return float(np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-12), 0).mean())


def saturate(b, a):
    """least-squares factor k of x -> Y + k (x - Y) mapping b to a, and the mapped b"""
    y = (b @ LUMA)[..., None]
    d = b - y
    k = float(((a - y) * d).sum() / (d * d).sum())
    return k, np.clip(y + k * d, 0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--outputs')
    p.add_argument('--output')
    args = p.parse_args()
    v1 = os.path.join(args.data, 'LOLdataset')
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured')
    ref_of, v2_refs = {}, {}                       # LOLv2-Real input (pixel hash) -> its reference; reference hashes
    for part in ('Train', 'Test'):
        for f in sorted(os.listdir(os.path.join(v2, part, 'Low'))):
            r = os.path.join(v2, part, 'Normal', f.replace('low', 'normal'))
            ref_of[pixel_hash(os.path.join(v2, part, 'Low', f))] = r
            v2_refs[pixel_hash(r)] = r
    train = sorted(os.listdir(os.path.join(v1, 'our485', 'high')))
    test = sorted(os.listdir(os.path.join(v1, 'eval15', 'high')))
    differ = [('train', f) for f in train if pixel_hash(os.path.join(v1, 'our485', 'high', f)) not in v2_refs]
    folder = {'train': 'our485', 'test': 'eval15'}
    out = {'n_train_identical': len(train) - len(differ), 'n_train': len(train), 'differing': []}
    print(f'{len(train) - len(differ)} of {len(train)} LOLv1 training references are pixel-identical to a LOLv2-Real '
          f'reference; differing: {[f for _, f in differ]}')
    for part, f in [('test', f) for f in test] + differ:
        a = load(os.path.join(v1, folder[part], 'high', f))
        rb = ref_of[pixel_hash(os.path.join(v1, folder[part], 'low', f))]
        b = load(rb)
        k, bk = saturate(b, a)
        row = {'part': part, 'file': f, 'v2_reference': os.path.relpath(rb, v2), 'saturation_v1': saturation(a),
               'saturation_v2': saturation(b), 'psnr_as_is': psnr(b, a), 'k': k, 'psnr_after_k': psnr(bk, a)}
        out['differing'].append(row)
        print(f"{part:5s} {f:8s} saturation LOLv1 {row['saturation_v1']:.3f} / LOLv2-Real {row['saturation_v2']:.3f}; "
              f"PSNR as is {row['psnr_as_is']:.2f}, after k = {k:.2f}: {row['psnr_after_k']:.2f} dB")
    rows = out['differing']
    summ = lambda key, sel: [float(np.min([r[key] for r in sel])), float(np.median([r[key] for r in sel])),
                             float(np.max([r[key] for r in sel]))]
    out['summary'] = {'more_saturated_in_v1': sum(bool(r['saturation_v1'] > r['saturation_v2']) for r in rows),
                      'k_min_median_max': summ('k', rows), 'psnr_as_is_min_median_max': summ('psnr_as_is', rows),
                      'psnr_after_k_min_median_max': summ('psnr_after_k', rows),
                      'test_saturation_v1_mean': float(np.mean([r['saturation_v1'] for r in rows if r['part'] == 'test'])),
                      'test_saturation_v2_mean': float(np.mean([r['saturation_v2'] for r in rows if r['part'] == 'test']))}
    sets = {'LOLv1 training': (os.path.join(v1, 'our485', 'high'), train),
            'LOLv1 test': (os.path.join(v1, 'eval15', 'high'), test)}
    for part in ('Train', 'Test'):
        d = os.path.join(v2, part, 'Normal')
        sets[f'LOLv2-Real {part.lower()}'] = (d, sorted(os.listdir(d)))
    out['mean_saturation'] = {name: float(np.mean([saturation(load(os.path.join(d, f))) for f in fs]))
                              for name, (d, fs) in sets.items()}
    print('summary', out['summary'])
    print('mean saturation of the references:', {k: round(v, 3) for k, v in out['mean_saturation'].items()})
    # same-viewpoint re-captures of the test scenes: which version does the training reference of the scene match?
    rec = [r for r in json.load(open(os.path.join(ROOT, 'audit', 'scene_recapture.json')))['test']['rows'] if r['recapture']]
    out['recaptures'] = []
    for r in rec:
        t = load(os.path.join(v1, 'our485', 'high', r['nearest_training']))
        a = load(os.path.join(v1, 'eval15', 'high', r['file']))
        rb = ref_of[pixel_hash(os.path.join(v1, 'eval15', 'low', r['file']))]
        b = load(rb)
        gm = lambda o, y: o * (y @ LUMA).mean() / (o @ LUMA).mean()
        same = pixel_hash(os.path.join(v1, 'our485', 'high', r['nearest_training'])) == pixel_hash(rb)
        q = {'file': r['file'], 'training': r['nearest_training'], 'psnr_v1': psnr(t, a),
             'psnr_v2': None if same else psnr(t, b), 'gtmean_psnr_v1': psnr(gm(t, a), a),
             'gtmean_psnr_v2': None if same else psnr(gm(t, b), b), 'identical_to_v2': same}
        out['recaptures'].append(q)
        v2s = 'pixel-identical' if same else f"{q['psnr_v2']:.2f} (GT-mean {q['gtmean_psnr_v2']:.2f})"
        print(f"re-capture {q['file']:8s} training {q['training']:8s}: against LOLv1 {q['psnr_v1']:.2f} "
              f"(GT-mean {q['gtmean_psnr_v1']:.2f}), against LOLv2-Real {v2s}")
    rq = out['recaptures']
    out['recapture_summary'] = {'n': len(rq), 'identical_to_v2': sum(q['identical_to_v2'] for q in rq),
                                'closer_to_v2_gtmean': sum(bool(q['identical_to_v2'] or q['gtmean_psnr_v2'] > q['gtmean_psnr_v1']) for q in rq),
                                'closer_to_v2_as_is': sum(bool(q['identical_to_v2'] or q['psnr_v2'] > q['psnr_v1']) for q in rq)}
    print('re-captures:', out['recapture_summary'])
    if args.outputs:
        out['method_output_saturation'] = {
            label: float(np.mean([saturation(load(os.path.join(args.outputs, name, 'lolv1', f))) for f in test]))
            for label, name in METHODS}
        print('mean saturation of the LOLv1 test outputs:', {k: round(v, 3) for k, v in out['method_output_saturation'].items()})
    if args.output:
        json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
