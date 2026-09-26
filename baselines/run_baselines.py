#!/usr/bin/env python
"""Run baselines' official released weights on the LOL test sets and save outputs.

Each method follows its own official test procedure (padding, input range).
Methods whose official evaluation applies test-time adjustments are run both
with them ("official") and without them ("raw"), so the effect is visible.

    python baselines/run_baselines.py --code_root ~/Downloads/DDA-LFNet-baselines \
        --data_root ~/Downloads/Research/Datasets/LLIE_DATASETS --output baseline_outputs

Outputs: <output>/<method>/<dataset>/<low-light filename>.png
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

TEST_SETS = {
    'lolv1': 'LOLdataset/eval15/low',
    'lolv2_real': 'LOL-v2/Real_captured/Test/Low',
    # cross-dataset: evaluated with the LOLv1-trained weights
    'lsrw_huawei': 'LSRW/Huawei/low',
    'lsrw_nikon': 'LSRW/Nikon/low',
    'lsrw_huawei_v2': 'LSRW/Huawei/low',
    'lsrw_nikon_v2': 'LSRW/Nikon/low',
    # unpaired (no reference); LOLv1 weights
    'dicm': 'DICM',
    'lime': 'LIME',
    'mef': 'MEF',
    'npe': '49859913_NPE/NPE',
}
WEIGHTS_FOR = {'lolv1': 'lolv1', 'lolv2_real': 'lolv2_real',
               'lsrw_huawei': 'lolv1', 'lsrw_nikon': 'lolv1',
               'lsrw_huawei_v2': 'lolv2_real', 'lsrw_nikon_v2': 'lolv2_real',
               'dicm': 'lolv1', 'lime': 'lolv1', 'mef': 'lolv1', 'npe': 'lolv1'}


def load_image(path):
    return torch.from_numpy(np.array(Image.open(path).convert('RGB'), np.float32) / 255.).permute(2, 0, 1)[None]


def save_image(t, path):
    arr = (t.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


# ----------------------------------------------------------------------------- Retinexformer
def retinexformer(code_root, dataset):
    """Official: reflect-pad to a multiple of 4, no GT-mean, no self-ensemble."""
    import importlib.util
    repo = os.path.join(code_root, 'Retinexformer')
    # load the architecture file directly; importing the basicsr package pulls in unrelated dependencies
    spec = importlib.util.spec_from_file_location(
        'retinexformer_arch', os.path.join(repo, 'basicsr', 'models', 'archs', 'RetinexFormer_arch.py'))
    arch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch)
    RetinexFormer = arch.RetinexFormer
    weights = {'lolv1': 'LOL_v1.pth', 'lolv2_real': 'LOL_v2_real.pth'}[dataset]
    model = RetinexFormer(in_channels=3, out_channels=3, n_feat=40, stage=1, num_blocks=[1, 2, 2])
    ckpt = torch.load(os.path.join(repo, 'pretrained_weights', weights), map_location='cpu')
    model.load_state_dict(ckpt['params'])
    model.eval()

    def run(x):
        h, w = x.shape[-2:]
        ph, pw = (4 - h % 4) % 4, (4 - w % 4) % 4
        return model(F.pad(x, (0, pw, 0, ph), 'reflect'))[..., :h, :w]
    return {'official': run}


# ----------------------------------------------------------------------------- HVI-CIDNet
def pad8(model, x):
    """Reflect-pad to a multiple of 8 (required by the architecture) and crop back."""
    h, w = x.shape[-2:]
    y = model(F.pad(x, (0, -w % 8, 0, -h % 8), 'reflect'))
    return y[..., :h, :w]


def hvi_cidnet(code_root, dataset):
    """Official eval.py: LOLv1 sets trans.gated (saturation x1.3);
    LOLv2-Real sets trans.gated2 with a per-checkpoint output gain alpha."""
    repo = os.path.join(code_root, 'HVI-CIDNet')
    sys.path.insert(0, repo)
    from net.CIDNet import CIDNet
    variants = {}
    if dataset == 'lolv1':
        for tag, hub in [('wperc', 'Fediory/HVI-CIDNet-LOLv1-wperc'), ('woperc', 'Fediory/HVI-CIDNet-LOLv1-woperc')]:
            model = CIDNet.from_pretrained(hub).eval()

            def official(x, m=model):
                m.trans.gated, m.trans.gated2 = True, False
                return pad8(m, x)

            def raw(x, m=model):
                m.trans.gated, m.trans.gated2 = False, False
                return pad8(m, x)
            variants[f'{tag}_official'] = official
            variants[f'{tag}_raw'] = raw
    else:
        for tag, hub, alpha in [('bestPSNR', 'Fediory/HVI-CIDNet-LOLv2-real-bestPSNR', 0.80),
                                ('bestSSIM', 'Fediory/HVI-CIDNet-LOLv2-real-bestSSIM', 0.82)]:
            model = CIDNet.from_pretrained(hub).eval()

            def official(x, m=model, a=alpha):
                m.trans.gated, m.trans.gated2, m.trans.alpha = False, True, a
                return pad8(m, x)

            def raw(x, m=model):
                m.trans.gated, m.trans.gated2, m.trans.alpha = False, False, 1.0
                return pad8(m, x)
            variants[f'{tag}_official'] = official
            variants[f'{tag}_raw'] = raw
    return variants


METHODS = {'retinexformer': retinexformer, 'hvi_cidnet': hvi_cidnet}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--code_root', required=True)
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--output', default='baseline_outputs')
    parser.add_argument('--methods', nargs='+', default=list(METHODS))
    parser.add_argument('--datasets', nargs='+', default=list(TEST_SETS))
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(os.cpu_count())

    for method in args.methods:
        for dataset in args.datasets:
            variants = METHODS[method](args.code_root, WEIGHTS_FOR[dataset])
            low_dir = os.path.join(args.data_root, TEST_SETS[dataset])
            files = sorted(f for f in os.listdir(low_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
            for tag, fn in variants.items():
                name = method if tag == 'official' else f'{method}_{tag}'
                out_dir = os.path.join(args.output, name, dataset)
                os.makedirs(out_dir, exist_ok=True)
                for f in files:
                    out_path = os.path.join(out_dir, os.path.splitext(f)[0] + '.png')
                    if not os.path.exists(out_path):
                        save_image(fn(load_image(os.path.join(low_dir, f))), out_path)
                print(f'{name} {dataset}: {len(files)} images -> {out_dir}', flush=True)


if __name__ == '__main__':
    main()
