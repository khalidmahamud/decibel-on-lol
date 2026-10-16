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
method's LOLv1 test outputs, and, for HVI-CIDNet, whose official LOLv1 evaluation multiplies the HSV saturation of
its output by 1.3, PSNR and GT-mean PSNR of its released LOLv1 checkpoints with and without that factor against either
version. HSV saturation factor: the same operation applied to LOLv2-Real's version of each test reference (factor 1.3,
and the best factor per image).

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


def hsv_saturate(x, f):
    """HSV saturation times f (clipped to 1), hue and value kept, as HVI-CIDNet's alpha_s on LOLv1"""
    from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
    h = rgb_to_hsv(np.clip(x, 0, 1))
    h[..., 1] = np.clip(h[..., 1] * f, 0, 1)
    return hsv_to_rgb(h)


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
    rows_order = [('test', f) for f in test] + differ
    for part, f in rows_order:
        a = load(os.path.join(v1, folder[part], 'high', f))
        rb = ref_of[pixel_hash(os.path.join(v1, folder[part], 'low', f))]
        b = load(rb)
        k, bk = saturate(b, a)
        grid = np.round(np.arange(1.0, 2.001, 0.02), 2)
        hs = [psnr(hsv_saturate(b, g), a) for g in grid]
        row = {'part': part, 'file': f, 'v2_reference': os.path.relpath(rb, v2), 'saturation_v1': saturation(a),
               'saturation_v2': saturation(b), 'psnr_as_is': psnr(b, a), 'k': k, 'psnr_after_k': psnr(bk, a),
               'psnr_after_hsv_1.3': psnr(hsv_saturate(b, 1.3), a), 'hsv_best_factor': float(grid[int(np.argmax(hs))]),
               'psnr_after_hsv_best': float(max(hs)),
               'v2_reference_is_v1_training_reference': [g for g in train if pixel_hash(os.path.join(v1, 'our485', 'high', g)) == pixel_hash(rb)]}
        out['differing'].append(row)
        print(f"{part:5s} {f:8s} saturation LOLv1 {row['saturation_v1']:.3f} / LOLv2-Real {row['saturation_v2']:.3f}; "
              f"PSNR as is {row['psnr_as_is']:.2f}, after k = {k:.2f}: {row['psnr_after_k']:.2f} dB; HSV x1.3 "
              f"{row['psnr_after_hsv_1.3']:.2f}, best HSV factor {row['hsv_best_factor']:.2f}: {row['psnr_after_hsv_best']:.2f} dB; "
              f"LOLv2-Real's version is LOLv1 training reference {row['v2_reference_is_v1_training_reference']}")
    rows = out['differing']
    summ = lambda key, sel: [float(np.min([r[key] for r in sel])), float(np.median([r[key] for r in sel])),
                             float(np.max([r[key] for r in sel]))]
    out['summary'] = {'more_saturated_in_v1': sum(bool(r['saturation_v1'] > r['saturation_v2']) for r in rows),
                      'k_min_median_max': summ('k', rows), 'psnr_as_is_min_median_max': summ('psnr_as_is', rows),
                      'psnr_after_k_min_median_max': summ('psnr_after_k', rows),
                      'test_psnr_after_hsv_1.3_min_median_max': summ('psnr_after_hsv_1.3', [r for r in rows if r['part'] == 'test']),
                      'test_hsv_best_factor_min_median_max': summ('hsv_best_factor', [r for r in rows if r['part'] == 'test']),
                      'test_psnr_after_hsv_best_min_median_max': summ('psnr_after_hsv_best', [r for r in rows if r['part'] == 'test']),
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
        gm = lambda o, y: o * (y @ LUMA).mean() / (o @ LUMA).mean()
        out['hvi_cidnet'] = {}
        for name in ('hvi_cidnet_wperc_raw', 'hvi_cidnet_wperc_official', 'hvi_cidnet_woperc_raw', 'hvi_cidnet_woperc_official'):
            v = {'psnr_v1': [], 'psnr_v2': [], 'gtmean_psnr_v1': [], 'gtmean_psnr_v2': [], 'saturation': []}
            for f, r in zip(test, rows):
                o = load(os.path.join(args.outputs, name, 'lolv1', f))
                a, b = load(os.path.join(v1, 'eval15', 'high', f)), load(os.path.join(v2, r['v2_reference']))
                v['psnr_v1'].append(psnr(o, a)); v['psnr_v2'].append(psnr(o, b))
                v['gtmean_psnr_v1'].append(psnr(gm(o, a), a)); v['gtmean_psnr_v2'].append(psnr(gm(o, b), b))
                v['saturation'].append(saturation(o))
            m = out['hvi_cidnet'][name] = {k: float(np.mean(x)) for k, x in v.items()}
            print(f"{name:28s} saturation {m['saturation']:.3f}; PSNR against LOLv1 {m['psnr_v1']:.2f}, LOLv2-Real's "
                  f"{m['psnr_v2']:.2f} ({m['psnr_v2'] - m['psnr_v1']:+.2f}); GT-mean {m['gtmean_psnr_v1']:.2f} / "
                  f"{m['gtmean_psnr_v2']:.2f} ({m['gtmean_psnr_v2'] - m['gtmean_psnr_v1']:+.2f})")
        print('mean saturation of the LOLv1 test outputs:', {k: round(v, 3) for k, v in out['method_output_saturation'].items()})
    if args.output:
        json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
