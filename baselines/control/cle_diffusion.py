"""CLE Diffusion (ACM MM 2023) at requested brightness levels, with the released LOL checkpoint.

Preprocessing, conditioning and sampling follow the official test.py: the condition is the mean of the reference in
[-1, 1] (their brightness_level), DDIM with 100 steps. A level multiplier k requests k times the reference's mean
RGB value instead (k = 1 is their protocol). The only change is that the attention block is computed
for blocks of queries (the same computation, without materialising the HW x HW matrix), so that 960x720 images fit
on a 16 GB GPU. Outputs are saved as <out>/k<k>/<name>.png at native resolution.

    python baselines/control/cle_diffusion.py --repo CLEDiffusion --ckpt CLEDiffusion/ckpt/lol.pt \
        --low <low dir> --high <high dir> --out outputs/cle_lolv1 --levels 1.0
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


def efficient_attention(self, x, chunk=4096):
    """AttnBlock.forward computed for blocks of queries, so that the HW x HW weight matrix is never held at once."""
    B, C, H, W = x.shape
    h = self.group_norm(x)
    q, k, v = (p(h).flatten(2).transpose(1, 2) for p in (self.proj_q, self.proj_k, self.proj_v))
    out = torch.empty_like(q)
    for i in range(0, H * W, chunk):
        w = torch.bmm(q[:, i:i + chunk], k.transpose(1, 2)) * (int(C) ** (-0.5))
        out[:, i:i + chunk] = torch.bmm(F.softmax(w, dim=-1), v)
    return x + self.proj(out.transpose(1, 2).reshape(B, C, H, W))


def load_pair(low_path, high_path):
    """The official test loader (test.py, load_data_test.__getitem__) without albumentations: low image gamma 1/4,
    standardised, divided by 20; colour map = low / per-channel max; 5x5 box blur; reference in [-1, 1]."""
    import cv2
    low = np.power(cv2.imread(low_path)[:, :, ::-1] / 255.0, 0.25)
    low = torch.from_numpy(low.transpose(2, 0, 1).copy())
    mean, var = torch.tensor([0.4350, 0.4445, 0.4086]), torch.tensor([0.0193, 0.0134, 0.0199])
    low = (low - mean.view(3, 1, 1)) / var.view(3, 1, 1) / 20
    color = low / (low.flatten(1).max(1)[0].view(3, 1, 1) + 1e-6)
    blur = torch.Tensor(cv2.blur(low.permute(1, 2, 0).numpy() * 255.0, (5, 5)) / 255.0).float().permute(2, 0, 1)
    high = torch.from_numpy(cv2.imread(high_path)[:, :, ::-1].transpose(2, 0, 1).copy()) / 255.0 * 2 - 1
    return low, high, color, blur


def snr_map(low, blur):
    """getSnrMap of the official test.py."""
    w = torch.tensor([0.299, 0.587, 0.114], dtype=low.dtype, device=low.device).view(1, 3, 1, 1)
    low, blur = (low * w).sum(1, keepdim=True), (blur.to(low) * w).sum(1, keepdim=True)
    mask = blur / (torch.abs(low - blur) + 0.0001)
    mask = mask / (mask.flatten(1).max(1)[0].view(-1, 1, 1, 1) + 0.0001)
    return mask.clamp(0, 1).float()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--repo', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--low', required=True)
    p.add_argument('--high', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--levels', nargs='+', type=float, default=[1.0], help='multiples of the reference mean')
    p.add_argument('--ddim_step', type=int, default=100)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    sys.path.insert(0, args.repo)
    from Diffusion import GaussianDiffusionSampler
    from Diffusion.Model import UNet, AttnBlock
    AttnBlock.forward = efficient_attention

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    model = UNet(T=1000, ch=128, ch_mult=[1, 2, 3, 4], attn=[2], num_res_blocks=2, dropout=0.)
    ckpt = torch.load(args.ckpt, map_location='cpu')
    model.load_state_dict({k.replace('module.', ''): v for k, v in ckpt.items()})
    model.eval().to(device)
    sampler = GaussianDiffusionSampler(model, 1e-4, 0.02, 1000).to(device)

    def stem(f):
        return os.path.splitext(os.path.basename(f))[0]
    highs = {stem(f): f for f in glob.glob(os.path.join(args.high, '*'))}
    lows = sorted(f for f in glob.glob(os.path.join(args.low, '*')) if stem(f) in highs)
    log = []
    with torch.no_grad():
        for path in lows:
            low, high, color, blur = (t[None].to(device) for t in load_pair(path, highs[stem(path)]))
            cond = torch.cat([color, snr_map(low, blur)], dim=1).float()
            low = low.float()
            ref_mean = float((high.mean() + 1) / 2)
            for k in args.levels:
                level = torch.tensor([2 * min(k * ref_mean, 1.0) - 1], device=device)
                torch.manual_seed(args.seed)
                start = time.time()
                y = sampler(low, cond, level, ddim=True, unconditional_guidance_scale=1, ddim_step=args.ddim_step)
                y = ((y + 1) / 2).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                out_dir = os.path.join(args.out, f'k{k:g}')
                os.makedirs(out_dir, exist_ok=True)
                import cv2
                cv2.imwrite(os.path.join(out_dir, stem(path) + '.png'), (y[:, :, ::-1] * 255).round().astype(np.uint8))
                log.append({'file': stem(path), 'k': k, 'requested_mean_rgb': min(k * ref_mean, 1.0),
                            'output_mean_rgb': float(y.mean()), 'seconds': time.time() - start})
                print(f"{stem(path)} k={k:g}: requested {log[-1]['requested_mean_rgb']:.3f} "
                      f"got {log[-1]['output_mean_rgb']:.3f} ({log[-1]['seconds']:.0f}s)", flush=True)
            with open(os.path.join(args.out, 'log.json'), 'w') as fh:
                json.dump(log, fh, indent=1)


if __name__ == '__main__':
    main()
