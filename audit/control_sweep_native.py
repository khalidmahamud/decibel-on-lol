"""Brightness reached by DDA-LFNet's control at k times the reference brightness (k in 0.7-1.4) on the LOLv1 test
set: gamma is found by bisection as in audit/scalar_control.py and the output brightness is recorded (no image
metrics, since there is no reference at k != 1). Complements audit/control_sweep.py, which records only whether
each level lies within the range of the control.

    python audit/control_sweep_native.py --checkpoint a/best.pth --low <low dir> --high <high dir> \
        --output audit/scalar_control/control_sweep_native.json
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
from evaluate import load_model  # noqa: E402
from ddalfnet.data import load_rgb, to_tensor  # noqa: E402
from ddalfnet.data.datasets import list_images, pair_key  # noqa: E402
from ddalfnet.models import histogram  # noqa: E402
from scalar_control import bisect_gamma, grey_mean  # noqa: E402

LEVELS = [0.7, 0.85, 1.0, 1.2, 1.4]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--low', required=True)
    p.add_argument('--high', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    torch.set_grad_enabled(False)
    m = load_model(args.checkpoint, 'cpu').eval()
    nb = m.predictor.num_bins
    highs = {pair_key(f): f for f in list_images(args.high)}
    lows = {pair_key(f): f for f in list_images(args.low)}
    rows = []
    for key in sorted(highs):
        x = to_tensor(load_rgb(os.path.join(args.low, lows[key])))[None]
        ref = grey_mean(to_tensor(load_rgb(os.path.join(args.high, highs[key])))[None])
        auto = m(x)

        def native(g):
            dist = histogram(auto['base_out'].clamp(0, 1) ** g, nb) + 1e-6
            return m(x, teacher={'target_dist': dist, 'chroma_matrix': auto['chroma_matrix'],
                                 'chroma_offset': auto['chroma_offset']})['output'].clamp(0, 1)

        for lvl in LEVELS:
            g, out = bisect_gamma(native, lvl * ref)
            rows.append({'file': highs[key], 'k': lvl, 'requested': lvl * ref, 'reached': grey_mean(out), 'gamma': g})
            print(f"{key} k={lvl:g}: requested {lvl * ref:.3f} reached {rows[-1]['reached']:.3f} (gamma {g:.2f})",
                  flush=True)
    with open(args.output, 'w') as fh:
        json.dump({'checkpoint': args.checkpoint, 'levels': LEVELS, 'rows': rows}, fh, indent=1)


if __name__ == '__main__':
    main()
