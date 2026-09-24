#!/usr/bin/env python
"""Report parameters, FLOPs and latency at a stated resolution.

    python scripts/benchmark.py --height 256 --width 256
    python scripts/benchmark.py --height 400 --width 600 --checkpoint runs/lolv1_seed42/best.pth
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from ddalfnet import DDALFNet  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description='Benchmark DDA-LFNet')
    parser.add_argument('--checkpoint', default=None, help='optional; architecture is read from it')
    parser.add_argument('--height', type=int, default=256)
    parser.add_argument('--width', type=int, default=256)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        model = DDALFNet(**ckpt['config']['model'])
        model.load_state_dict(ckpt['model'])
    else:
        model = DDALFNet()
    model = model.to(device).eval()
    x = torch.rand(1, 3, args.height, args.width, device=device)

    params = sum(p.numel() for p in model.parameters())
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(x)
    # FlopCounterMode counts multiply and add separately; report MACs as GFLOPs
    # to match the convention used by most LLIE papers.
    gmacs = counter.get_total_flops() / 2 / 1e9

    def sync():
        if device.startswith('cuda'):
            torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for i in range(args.warmup + args.runs):
            sync()
            start = time.perf_counter()
            model(x)
            sync()
            if i >= args.warmup:
                times.append((time.perf_counter() - start) * 1000)

    name = torch.cuda.get_device_name(args.gpu) if device.startswith('cuda') else 'CPU'
    print(f"Input {args.height}x{args.width} on {name}")
    print(f"Parameters: {params / 1e6:.3f} M")
    print(f"GFLOPs (MACs): {gmacs:.2f}")
    print(f"Latency: {np.mean(times):.2f} ± {np.std(times):.2f} ms  (median {np.median(times):.2f} ms)")


if __name__ == '__main__':
    main()
