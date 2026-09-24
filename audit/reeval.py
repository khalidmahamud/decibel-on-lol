"""Re-score v11 checkpoints under the paper's protocol and under the standard protocol."""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity

sys.path.insert(0, os.path.dirname(__file__))
import v11_model as m  # noqa: E402
import pyiqa  # noqa: E402
import lpips  # noqa: E402

torch.set_num_threads(int(os.environ.get('NT', '3')))
R = os.path.expanduser('~/Downloads/Research')
SETS = {
    'lolv2_real': (f'{R}/Datasets/LOL-v2/Real_captured/Test/Low', f'{R}/Datasets/LOL-v2/Real_captured/Test/Normal'),
    'lolv1_eval15': (f'{R}/Datasets/LLIE_DATASETS/LOLdataset/eval15/low', f'{R}/Datasets/LLIE_DATASETS/LOLdataset/eval15/high'),
}
CKPTS = {s: f'{R}/Results/v11_seed_{s}_best.pth' for s in (42, 123, 456)}

pyiqa_psnr = pyiqa.create_metric('psnr', device='cpu')
pyiqa_ssim = pyiqa.create_metric('ssim', device='cpu')
lpips_fn = lpips.LPIPS(net='alex', verbose=False)


def load(seed):
    model = m.FrequencyGAN()
    ck = torch.load(CKPTS[seed], map_location='cpu', weights_only=False)
    model.generator.load_state_dict(ck['generator_state_dict'])
    model.eval()
    return model


def enhance(model, low01):
    """low01: (1,3,H,W) in [0,1]. Returns [0,1] output of same size."""
    with torch.no_grad():
        return (model.generate(low01 * 2 - 1)['enhanced'].clamp(-1, 1) + 1) / 2


def to_t(img):
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.).permute(2, 0, 1)[None]


def metrics(out, gt):
    """out, gt: (1,3,H,W) [0,1]."""
    o = out[0].permute(1, 2, 0).numpy()
    g = gt[0].permute(1, 2, 0).numpy()
    mse = np.mean((o - g) ** 2)
    return {
        'psnr': float(10 * np.log10(1 / mse)),
        'ssim_rgb': float(structural_similarity(o, g, channel_axis=2, data_range=1.0)),
        'ssim_pyiqa': float(pyiqa_ssim(out, gt).item()),
        'psnr_pyiqa': float(pyiqa_psnr(out, gt).item()),
        'lpips': float(lpips_fn(out * 2 - 1, gt * 2 - 1).item()),
    }


def gt_mean_additive(out, gt):
    """What the paper's notebook does (per-channel shift, in [-1,1] space == [0,1] space shift)."""
    return (out + (gt.mean(dim=[2, 3], keepdim=True) - out.mean(dim=[2, 3], keepdim=True))).clamp(0, 1)


def gt_mean_standard(out, gt):
    """Common GT-mean protocol (KinD/LLFlow/Retinexformer): scale by grayscale mean ratio."""
    w = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    ratio = (gt * w).sum(1).mean() / ((out * w).sum(1).mean() + 1e-8)
    return (out * ratio).clamp(0, 1)


def run(seed, name):
    model = load(seed)
    low_dir, high_dir = SETS[name]
    files = sorted(os.listdir(low_dir))
    rows = []
    for f in files:
        low = Image.open(os.path.join(low_dir, f)).convert('RGB')
        high = Image.open(os.path.join(high_dir, f)).convert('RGB')

        # Paper protocol: resize both to 512x512, additive GT-mean
        lo512, hi512 = to_t(low.resize((512, 512), Image.BILINEAR)), to_t(high.resize((512, 512), Image.BILINEAR))
        out512 = enhance(model, lo512)

        # Standard protocol: native resolution, reflect-pad to /32, crop back
        lo, hi = to_t(low), to_t(high)
        H, W = lo.shape[2:]
        ph, pw = (32 - H % 32) % 32, (32 - W % 32) % 32
        out = enhance(model, F.pad(lo, (0, pw, 0, ph), mode='reflect'))[:, :, :H, :W]

        rows.append({
            'file': f,
            'paper_protocol': metrics(gt_mean_additive(out512, hi512), hi512),
            'resize512_no_gtmean': metrics(out512, hi512),
            'native_no_gtmean': metrics(out, hi),
            'native_gtmean_standard': metrics(gt_mean_standard(out, hi), hi),
        })
        print(seed, name, f, round(rows[-1]['paper_protocol']['psnr_pyiqa'], 2), round(rows[-1]['native_no_gtmean']['psnr'], 2), flush=True)
    return rows


if __name__ == '__main__':
    seed = int(sys.argv[1])
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'reeval_seed{seed}.json')
    results = {}
    for name in SETS:
        results[name] = run(seed, name)
        json.dump(results, open(out_path, 'w'), indent=1)
    print('saved', out_path)
