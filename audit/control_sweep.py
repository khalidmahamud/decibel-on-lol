"""Control precision at brightness levels other than the reference's: k times the mean grey level of the reference,
k in {0.7, 0.85, 1, 1.2, 1.4}, on the LOLv1 test set.

CLE Diffusion: its outputs for each k (baselines/control/cle_diffusion.py, conditioned in one pass) are compared with
the requested level. DDA-LFNet: the output brightness over a grid of exponents gamma in [0.2, 5] (the range searched by
audit/scalar_control.py) gives the brightness range of the control and whether it is monotone; a level is reached if
it lies inside that range (bisection then finds it, as in audit/scalar_control.py).

    python audit/control_sweep.py --cle_dirs run15/lolv1 run16/cle_outputs/lolv1_sweep0 run16/cle_outputs/lolv1_sweep1 \
        --checkpoints a/best.pth ... --low <low dir> --high <high dir> --output audit/scalar_control/control_sweep.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from evaluate import load_model  # noqa: E402
from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from ddalfnet.models import histogram  # noqa: E402
from scalar_control import grey_mean  # noqa: E402

LEVELS = [0.7, 0.85, 1.0, 1.2, 1.4]
GAMMAS = np.exp(np.linspace(np.log(0.2), np.log(5.0), 9))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--cle_dirs', nargs='+', required=True, help='folders containing k<k>/ subfolders')
    p.add_argument('--checkpoints', nargs='+', required=True)
    p.add_argument('--low', required=True)
    p.add_argument('--high', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_grad_enabled(False)
    highs = {pair_key(f): f for f in list_images(args.high)}
    lows = {pair_key(f): f for f in list_images(args.low)}
    keys = sorted(highs)
    ref = {k: grey_mean(to_tensor(load_rgb(os.path.join(args.high, highs[k])))[None]) for k in keys}

    cle = {}
    for lvl in LEVELS:
        hits = [d for c in args.cle_dirs for d in glob.glob(os.path.join(c, f'k{lvl:g}'))]
        assert len(hits) == 1, (lvl, hits)
        cle[lvl] = {k: grey_mean(to_tensor(load_rgb(os.path.join(hits[0], os.path.splitext(highs[k])[0] + '.png')))[None])
                    for k in keys}
    rel = {lvl: [cle[lvl][k] / (lvl * ref[k]) - 1 for k in keys] for lvl in LEVELS}
    mono = [all(np.diff([cle[lvl][k] for lvl in LEVELS]) > 0) for k in keys]
    result = {'levels': LEVELS, 'images': keys, 'cle': {
        'per_level': {str(lvl): {'reached': float(np.mean(np.abs(rel[lvl]) <= 0.02)),
                                 'mean_abs_rel_error': float(np.mean(np.abs(rel[lvl]))),
                                 'max_abs_rel_error': float(np.max(np.abs(rel[lvl]))),
                                 'mean_rel_error': float(np.mean(rel[lvl]))} for lvl in LEVELS},
        'monotone_fraction': float(np.mean(mono)), 'output_means': {str(l): cle[l] for l in LEVELS}}}

    ours = []
    for ckpt in args.checkpoints:
        m = load_model(ckpt, 'cpu').eval()
        nb = m.predictor.num_bins
        per = {}
        for k in keys:
            x = to_tensor(load_rgb(os.path.join(args.low, lows[k])))[None]
            auto = m(x)
            means = [grey_mean(m(x, teacher={'target_dist': histogram(auto['base_out'].clamp(0, 1) ** g, nb) + 1e-6,
                                             'chroma_matrix': auto['chroma_matrix'],
                                             'chroma_offset': auto['chroma_offset']})['output'])
                     for g in GAMMAS]
            per[k] = {'means': means, 'monotone': bool(np.all(np.diff(means) < 0))}
        reached = {str(lvl): float(np.mean([min(per[k]['means']) <= lvl * ref[k] <= max(per[k]['means']) for k in keys]))
                   for lvl in LEVELS}
        ours.append({'checkpoint': ckpt, 'reached': reached,
                     'monotone_fraction': float(np.mean([per[k]['monotone'] for k in keys])), 'per_image': per})
        print(os.path.basename(os.path.dirname(ckpt)), reached, 'monotone', ours[-1]['monotone_fraction'], flush=True)
    result['ddalfnet'] = ours
    result['gammas'] = GAMMAS.tolist()
    with open(args.output, 'w') as fh:
        json.dump(result, fh, indent=1)
    for lvl in LEVELS:
        c = result['cle']['per_level'][str(lvl)]
        print(f"k={lvl:g}: CLE reached {c['reached']:.2f}, |rel err| mean {c['mean_abs_rel_error']:.3f} "
              f"max {c['max_abs_rel_error']:.3f}, bias {c['mean_rel_error']:+.3f}; "
              f"DDA-LFNet reached {np.mean([o['reached'][str(lvl)] for o in ours]):.2f}")
    print('CLE monotone in k:', result['cle']['monotone_fraction'])


if __name__ == '__main__':
    main()
