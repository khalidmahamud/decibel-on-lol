#!/usr/bin/env python
"""Parameters and MACs of every re-evaluated method, counted with one tool on one 256x256 input,
through each method's own inference function (baselines/run_baselines.py), including its padding and,
for diffusion models, all sampling steps. Parameters are those of the modules that run during that pass (forward
hooks), so weights loaded but not used at inference are not counted (LLFlow 1.2 M, GLARE 33 M); every parameter of
SNR-Aware (its transformer: 37.8 M) and both parts of LLFlow (encoder 17.5 M, flow network 21.4 M) run at inference.

    python audit/complexity_all.py --baselines_root ~/Downloads/DDA-LFNet-baselines
"""
import argparse
import os
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'baselines'))
import run_baselines as rb  # noqa: E402
from ddalfnet import DDALFNet  # noqa: E402


def modules_of(fn, seen=None):
    """nn.Modules reachable from a function's closure and default arguments."""
    seen = set() if seen is None else seen
    found = []
    objs = [c.cell_contents for c in (getattr(fn, '__closure__', None) or []) if c.cell_contents is not None]
    objs += list(getattr(fn, '__defaults__', None) or [])
    for o in objs:
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, torch.nn.Module):
            found.append(o)
        elif callable(o) and hasattr(o, '__closure__'):
            found += modules_of(o, seen)
        elif hasattr(o, 'netG'):                     # LLFlow / GLARE model wrappers
            found += [m for m in (getattr(o, 'netG', None), getattr(o, 'net_hq', None)) if isinstance(m, torch.nn.Module)]
    return found


def count(fn, x):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(x)
    return fc.get_total_flops() / 2e9


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--baselines_root', required=True)
    p.add_argument('--methods', nargs='+', default=[m for m in rb.METHODS])
    args = p.parse_args()
    torch.set_grad_enabled(False)
    x = torch.rand(1, 3, 256, 256) * 0.2
    ours = DDALFNet().eval()
    print(f"{'ddalfnet':14s} params {sum(q.numel() for q in ours.parameters()) / 1e6:7.3f} M   GMACs {count(lambda z: ours(z)['output'], x):8.2f}")
    for m in args.methods:
        try:
            fn = next(iter(rb.METHODS[m](args.baselines_root, 'lolv1').values()))
            mods = {id(q): q for q in ([fn] if isinstance(fn, torch.nn.Module) else modules_of(fn))}
            called = set()
            hooks = [sub.register_forward_hook(lambda s, i, o: called.add(id(s)))
                     for mod in mods.values() for sub in mod.modules()]
            macs = count(fn, x)
            for h in hooks:
                h.remove()
            subs = {id(sub): sub for mod in mods.values() for sub in mod.modules()}
            own = {id(t): t for i, sub in subs.items() if i in called for t in sub.parameters(recurse=False)}
            n = sum(t.numel() for t in own.values())
            n_all = sum(t.numel() for t in {id(t): t for mod in mods.values() for t in mod.parameters()}.values())
            print(f'{m:14s} params {n:>11,d} (loaded {n_all:,d})   GMACs {macs:10.4f}', flush=True)
        except Exception as e:
            print(f'{m:14s} failed: {type(e).__name__}: {str(e)[:120]}', flush=True)


if __name__ == '__main__':
    main()
