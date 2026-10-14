#!/usr/bin/env python
"""LOLv1 test images with and without a re-captured training scene. The thumbnail criterion of
audit/scene_recapture.py finds no close training counterpart for 179 and 493; the visual check of
audit/scene_check_sheets.py (and audit/scene_clusters.py --deep 0.95) shows that 493 re-captures training image 494
from a slightly shifted viewpoint, so 179 is the only novel scene. For every re-evaluated method and our two models
(mean of three seeds): mean PSNR and GT-mean PSNR on the 13 re-captures at the same viewpoint, on 493 (shifted
viewpoint) and on 179 (novel), and, as a control for darkness (both references are dark), on the two re-captures with
the darkest references. Single images: an observation, not a measurement.

    python audit/novel_scenes.py --scores <dir with <method>_lolv1_per_image.csv> [<dir> ...] --runs kaggle_runs \
        --high <LOLv1 eval15/high> [--output audit/novel_scenes.json]
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from PIL import Image

NOVEL = ['179.png']
SHIFTED = ['493.png']
METHODS = [('zero_dce_pp', 'Zero-DCE++', 'zero-reference'), ('sci', 'SCI', 'zero-reference'),
           ('ruas', 'RUAS', 'zero-reference'), ('iat', 'IAT', 'supervised'), ('mobileie', 'MobileIE', 'supervised'),
           ('multinex', 'Multinex', 'supervised'), ('retinexformer', 'Retinexformer', 'supervised'),
           ('hvi_cidnet_wperc_raw', 'HVI-CIDNet (raw)', 'supervised'),
           ('hvi_cidnet_wperc_official', 'HVI-CIDNet (official)', 'supervised'), ('snr_aware', 'SNR-Aware', 'supervised'),
           ('llflow', 'LLFlow', 'supervised'), ('glare', 'GLARE', 'supervised'), ('gsad', 'GSAD', 'supervised')]
OURS = [('DDA-LFNet', 'lolv1', {42: 'run4', 123: 'run7a', 456: 'run7a'}),
        ('DDA-LFNet-C', 'lolv1_tf_anneal', {42: 'run5', 123: 'run7a', 456: 'run7a'})]


def per_image(path):
    return {r['file']: {k: float(v) for k, v in r.items() if k != 'file'} for r in csv.DictReader(open(path))}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--scores', nargs='+', required=True)
    p.add_argument('--runs', required=True)
    p.add_argument('--high', required=True)
    p.add_argument('--output')
    args = p.parse_args()
    scores = {}
    for stem, label, kind in METHODS:
        path = [f for d in args.scores for f in glob.glob(os.path.join(d, f'{stem}_lolv1_per_image.csv'))][0]
        scores[label] = (kind, per_image(path))
    for label, cfg, runs in OURS:
        per = [per_image(os.path.join(args.runs, r, 'results', f'{cfg}_seed{s}_per_image.csv')) for s, r in runs.items()]
        scores[label] = ('ours', {f: {k: float(np.mean([q[f][k] for q in per])) for k in per[0][f]} for f in per[0]})
    files = sorted(next(iter(scores.values()))[1])
    grey = {f: float(np.asarray(Image.open(os.path.join(args.high, f)).convert('L'), float).mean() / 255) for f in files}
    recap = [f for f in files if f not in NOVEL + SHIFTED]
    dark = sorted(recap, key=grey.get)[:2]
    order = sorted(files, key=grey.get)
    print('reference mean grey level: novel %s, darkest re-captures %s; darkness ranks of the novel images %s' % (
        {f: round(grey[f], 3) for f in NOVEL + SHIFTED}, {f: round(grey[f], 3) for f in dark},
        [order.index(f) + 1 for f in NOVEL + SHIFTED]))
    rows = []
    for label, (kind, d) in scores.items():
        m = {name: {k: float(np.mean([d[f][k] for f in fs])) for k in ('psnr', 'psnr_gtmean')}
             for name, fs in (('recaptured', recap), ('novel', NOVEL), ('shifted', SHIFTED),
                              ('darkest_recaptured', dark))}
        rows.append({'method': label, 'kind': kind, **m})
        d_ = lambda c, k: m[c][k] - m['recaptured'][k]
        print(f"{label:24s} PSNR on the 13 same-viewpoint re-captures {m['recaptured']['psnr']:6.2f}; difference on 493 "
              f"(shifted) {d_('shifted', 'psnr'):+6.2f}, on 179 (novel) {d_('novel', 'psnr'):+6.2f}, on the darkest "
              f"re-captures {d_('darkest_recaptured', 'psnr'):+6.2f} | GT-mean {m['recaptured']['psnr_gtmean']:6.2f}; "
              f"{d_('shifted', 'psnr_gtmean'):+6.2f}, {d_('novel', 'psnr_gtmean'):+6.2f}, "
              f"{d_('darkest_recaptured', 'psnr_gtmean'):+6.2f}")
    if args.output:
        json.dump({'novel': NOVEL, 'shifted_viewpoint': SHIFTED, 'darkest_recaptured': dark, 'reference_mean_grey': grey, 'rows': rows},
                  open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
