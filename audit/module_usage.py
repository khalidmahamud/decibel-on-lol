"""How much does each module of the trained v11 generator actually do?

1. Learned-parameter inspection (all 3 seeds).
2. Inference-time bypass: switch one module off and measure how much the output
   changes (mean |delta| in [0,1] units) and the PSNR change (native res, no GT-mean).
   A module whose removal barely changes the output contributes little at inference.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v11_model as m  # noqa: E402

torch.set_num_threads(os.cpu_count())
R = os.path.expanduser('~/Downloads/Research')
CKPT = R + '/Results/v11_seed_{}_best.pth'


def load(seed):
    model = m.FrequencyGAN()
    ck = torch.load(CKPT.format(seed), map_location='cpu', weights_only=False)
    model.generator.load_state_dict(ck['generator_state_dict'])
    return model.generator.eval()


def forward(g, x, skip=()):
    original = x
    fp = x if 'FD' in skip else g.freq_decomp(x)[0]
    enc1 = g.encoder1(fp)
    enc2 = g.encoder2(enc1)
    mid = g.middle(enc2) + (0 if 'GLOBAL' in skip else g.global_stats(enc2))
    out = g.decoder2(torch.cat([g.decoder1(mid), enc1], 1))
    enh = out if 'PM' in skip else g.perceptual(out, original)[0]
    cc = enh if 'CC' in skip else g.color_correction(enh, original)
    rgb = cc if 'BLEND' in skip else 0.85 * cc + 0.15 * original
    return rgb if 'HA' in skip else g.histogram_alignment(rgb, original)


def psnr(a, b):
    return float(10 * torch.log10(1 / F.mse_loss(a, b)))


print('== Learned parameters')
for s in (42, 123, 456):
    g = load(s)
    ha = g.histogram_alignment
    A = g.color_correction.color_matrix.weight.detach().view(3, 3)
    fd = g.freq_decomp
    print(f'seed {s}: HA alignment_weights(Y,Cb,Cr)={[round(v, 3) for v in ha.alignment_weights.tolist()]}  '
          f'| colour matrix max|A-I|={float((A - torch.eye(3)).abs().max()):.3f}  '
          f'| rgb->ycbcr max drift from BT.601={float((fd.rgb_to_ycbcr.weight.view(3,3) - torch.tensor([[0.299,0.587,0.114],[-0.168,-0.331,0.5],[0.5,-0.419,-0.081]])).abs().max()):.3f}  '
          f'| ycbcr->rgb bias={[round(v, 3) for v in fd.ycbcr_to_rgb.bias.tolist()]}')

sets = [(R + '/Datasets/LLIE_DATASETS/LOLdataset/eval15/low', R + '/Datasets/LLIE_DATASETS/LOLdataset/eval15/high', None),
        (R + '/Datasets/LOL-v2/Real_captured/Test/Low', R + '/Datasets/LOL-v2/Real_captured/Test/Normal',
         ['00705.png', '00706.png', '00707.png', '00753.png', '00754.png', '00767.png', '00768.png'])]
pairs = []
for lo, hi, only in sets:
    for f in sorted(os.listdir(lo)):
        if only is None or f in only:
            pairs.append((os.path.join(lo, f), os.path.join(hi, f)))

variants = [(), ('HA',), ('PM',), ('CC',), ('BLEND',), ('GLOBAL',), ('FD',)]
g = load(42)
stats = {v: {'delta': [], 'dpsnr': [], 'psnr': []} for v in variants}
extra = {'mean_blend_weight': [], 'mean_HA_strength': [], 'band_weight_entropy': []}
with torch.no_grad():
    for lp, hp in pairs:
        t = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert('RGB'), np.float32) / 255).permute(2, 0, 1)[None]
        x, y = t(lp), t(hp)
        H, W = x.shape[2:]
        xp = F.pad(x, (0, (32 - W % 32) % 32, 0, (32 - H % 32) % 32), mode='reflect')
        full = forward(g, xp)[:, :, :H, :W]
        for v in variants:
            o = full if not v else forward(g, xp, v)[:, :, :H, :W]
            stats[v]['delta'].append(float((o - full).abs().mean()))
            stats[v]['psnr'].append(psnr(o.clamp(0, 1), y))
        _, bw, _ = g.freq_decomp(xp)
        ent = -(bw * (bw + 1e-8).log()).sum(1).mean() / np.log(bw.shape[1])
        extra['band_weight_entropy'].append(float(ent))
        cs = g.histogram_alignment.correction_net(forward(g, xp, ('HA',))).mean(dim=[2, 3])
        extra['mean_HA_strength'].append((g.histogram_alignment.alignment_weights * cs[0]).tolist())
        print('.', end='', flush=True)

print(f'\n== Inference-time bypass, seed 42, {len(pairs)} images (native res, no GT-mean)')
base = np.mean(stats[()]['psnr'])
print(f'full model PSNR {base:.2f}')
for v in variants[1:]:
    print(f'  without {v[0]:7s} mean|Δout|={np.mean(stats[v]["delta"]):.4f}  PSNR {np.mean(stats[v]["psnr"]):.2f} ({np.mean(stats[v]["psnr"]) - base:+.2f})')
print('effective HA blend weight per channel (Y,Cb,Cr):', np.round(np.mean(extra['mean_HA_strength'], 0), 3).tolist())
print('band-weight entropy (1 = uniform over 3 bands, 0 = one band):', round(float(np.mean(extra['band_weight_entropy'])), 3))
