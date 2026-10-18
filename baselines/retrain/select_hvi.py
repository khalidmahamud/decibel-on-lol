#!/usr/bin/env python
"""Select the checkpoint of HVI-CIDNet retrained under our protocol (baselines/retrain/prepare_hvi.py) and score it.

HVI-CIDNet's train.py validates with the official test-set-specific factors (saturation x1.3 on LOLv1, output x0.8 on
LOLv2-Real), so its logged validation PSNR is not that of the model. Here every saved checkpoint (epoch_*.pth, every
10 epochs) is scored on our validation pairs without the factor (raw), the one with the highest PSNR is selected, and
the selected and the latest checkpoint are scored on the test set, raw and with the official factor, with the
protocol of scripts/score_outputs.py (outputs quantised to 8 bits, native resolution, per-image mean, LPIPS alex).

    python baselines/retrain/select_hvi.py --dataset lolv1 --data <LLIE_DATASETS> --code_root <repos> \
        --weights <run>/lolv1/weights/train --output <run>_lolv1.json
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'baselines'))
import run_baselines as rb  # noqa: E402
from ddalfnet.data import find_pairs, load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import split_train_val  # noqa: E402
from ddalfnet.metrics import paired_metrics  # noqa: E402

SETS = {'lolv1': ('LOLdataset', 'our485/low', 'our485/high', 'eval15/low', 'eval15/high'),
        'lolv2_real': ('LOL-v2/Real_captured', 'Train/Low', 'Train/Normal', 'Test/Low', 'Test/Normal')}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--dataset', required=True, choices=list(SETS))
    p.add_argument('--data', required=True)
    p.add_argument('--code_root', required=True)
    p.add_argument('--weights', required=True, help='folder with epoch_*.pth')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_grad_enabled(False)
    sub, lo, hi, tlo, thi = SETS[args.dataset]
    root = os.path.join(args.data, sub)
    _, val = split_train_val(find_pairs(root, lo, hi), 0.05, 0)        # our validation pairs, as prepare_hvi.py
    test = find_pairs(root, tlo, thi)
    sys.path.insert(0, os.path.join(args.code_root, 'HVI-CIDNet'))
    from net.CIDNet import CIDNet
    m = CIDNet().eval()

    def run(pairs, official, lp=None):
        if args.dataset == 'lolv1':
            m.trans.gated, m.trans.gated2 = official, False
        else:
            m.trans.gated, m.trans.gated2, m.trans.alpha = False, official, 0.8
        res = []
        for a, b in pairs:
            o = torch.round(rb.pad8(m, to_tensor(load_rgb(a)).unsqueeze(0)).clamp(0, 1) * 255) / 255
            if lp is None:
                res.append({'psnr': float(-10 * np.log10(((o[0].permute(1, 2, 0).numpy() - load_rgb(b) / 255.0) ** 2).mean()))})
            else:
                res.append(paired_metrics(o, to_tensor(load_rgb(b)).unsqueeze(0), lp))
        return {k: float(np.mean([r[k] for r in res])) for k in res[0]}

    ck = sorted(glob.glob(os.path.join(args.weights, 'epoch_*.pth')), key=lambda f: int(re.findall(r'\d+', os.path.basename(f))[0]))
    out = {'dataset': args.dataset, 'n_val': len(val), 'n_test': len(test), 'val_raw_psnr': {}}
    for c in ck:
        m.load_state_dict(torch.load(c, map_location='cpu'))
        out['val_raw_psnr'][os.path.basename(c)] = run(val, False)['psnr']
        print(args.dataset, os.path.basename(c), 'validation, raw: %.2f dB' % out['val_raw_psnr'][os.path.basename(c)], flush=True)
    out['selected'] = max(out['val_raw_psnr'], key=out['val_raw_psnr'].get)
    out['latest'] = os.path.basename(ck[-1])
    import lpips
    lp = lpips.LPIPS(net='alex', verbose=False).eval()
    for tag in ('selected', 'latest'):
        m.load_state_dict(torch.load(os.path.join(args.weights, out[tag]), map_location='cpu'))
        for official in (False, True):
            k = f'test_{tag}_{"official" if official else "raw"}'
            out[k] = run(test, official, lp)
            print(args.dataset, k, out[tag], {x: round(v, 3) for x, v in out[k].items()}, flush=True)
    json.dump(out, open(args.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
