#!/usr/bin/env python
"""Parameters and MACs of DDA-LFNet, Retinexformer and HVI-CIDNet, counted with one tool.

    python audit/complexity.py --baselines_root ~/Downloads/DDA-LFNet-baselines
"""

import argparse
import importlib.util
import os
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ddalfnet.models import DDALFNet  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--baselines_root', required=True, help='folder containing the Retinexformer and HVI-CIDNet repos')
    p.add_argument('--size', type=int, default=256)
    args = p.parse_args()

    spec = importlib.util.spec_from_file_location(
        'rf', os.path.join(args.baselines_root, 'Retinexformer', 'basicsr', 'models', 'archs', 'RetinexFormer_arch.py'))
    rf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rf)
    sys.path.insert(0, os.path.join(args.baselines_root, 'HVI-CIDNet'))
    from net.CIDNet import CIDNet

    models = {'DDA-LFNet': DDALFNet(),
              'Retinexformer': rf.RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2]),
              'HVI-CIDNet': CIDNet()}
    x = torch.rand(1, 3, args.size, args.size)
    for name, model in models.items():
        model.eval()
        params = sum(q.numel() for q in model.parameters())
        with torch.no_grad(), FlopCounterMode(display=False) as counter:
            model(x)
        print(f'{name:14s} params {params / 1e6:.3f} M   GMACs@{args.size} {counter.get_total_flops() / 2e9:.2f}')


if __name__ == '__main__':
    main()
