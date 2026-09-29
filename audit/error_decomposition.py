"""Finer error decomposition (analysis only). Global fits are per image, to the ground truth, in YCbCr (BT.601):
brightness scale -> + luminance offset (black level) -> + saturation scale -> + chroma 2x2+offset -> full 3x3 affine.
Then the residual after the full affine fit is split into luminance/chroma and frequency bands (Gaussian
sigma 1 and 4): high (< sigma 1), mid, low (> sigma 4). Reported as PSNR-equivalent of each residual part
(higher = smaller error)."""
import sys, os, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.')
from ddalfnet.data import find_pairs, load_rgb
from ddalfnet.models import rgb_to_ycbcr
R = os.environ.get('LLIE_DATA', '/home/khalid/Downloads/Research/Datasets/LLIE_DATASETS')
stem = lambda p: os.path.splitext(os.path.basename(p))[0]
p = lambda mse: -10 * np.log10(max(mse, 1e-12))
def blur(x, s):
    k = int(3 * s) * 2 + 1; t = torch.arange(k) - k // 2; g = torch.exp(-0.5 * (t / s) ** 2); g = (g / g.sum()).float()
    x = F.pad(x, (k // 2,) * 4, mode='reflect')
    x = F.conv2d(x, g.view(1, 1, 1, -1).expand(x.shape[1], 1, 1, -1), groups=x.shape[1])
    return F.conv2d(x, g.view(1, 1, -1, 1).expand(x.shape[1], 1, -1, 1), groups=x.shape[1])
def analyse(o, y):
    O, Y = rgb_to_ycbcr(o), rgb_to_ycbcr(y)                     # (1,3,H,W); chroma centred at 0.5
    oy, yy = O[0, 0].flatten().numpy(), Y[0, 0].flatten().numpy()
    oc, yc = (O[0, 1:] - 0.5).reshape(2, -1).numpy().T, (Y[0, 1:] - 0.5).reshape(2, -1).numpy().T
    mse = lambda ly, lc: (((ly - yy) ** 2).sum() + ((lc - yc) ** 2).sum()) / (3 * len(yy))   # YCbCr MSE
    r = {'raw': mse(oy, oc)}
    s = yy.mean() / oy.mean(); r['scale'] = mse(oy * s, oc * s)
    A = np.c_[oy, np.ones_like(oy)]; w = np.linalg.lstsq(A, yy, rcond=None)[0]; ly = A @ w
    r['+black level'] = mse(ly, oc * s)
    k = (oc * s * yc).sum() / max(((oc * s) ** 2).sum(), 1e-12); r['+saturation'] = mse(ly, oc * s * k)
    Ac = np.c_[oc, np.ones(len(oc))]; wc = np.linalg.lstsq(Ac, yc, rcond=None)[0]; lc = Ac @ wc
    r['+chroma 2x2'] = mse(ly, lc)
    Af = np.c_[oy, oc, np.ones_like(oy)]; W = np.linalg.lstsq(Af, np.c_[yy, yc], rcond=None)[0]; fit = Af @ W
    r['full affine'] = mse(fit[:, 0], fit[:, 1:])
    res = torch.from_numpy((fit - np.c_[yy, yc]).T.reshape(1, 3, *O.shape[-2:]).astype(np.float32))
    b1, b4 = blur(res, 1.0), blur(res, 4.0)
    parts = {'high': res - b1, 'mid': b1 - b4, 'low': b4}
    for n, t in parts.items():
        r[f'Y {n}'] = float((t[:, :1] ** 2).sum() / res.numel()); r[f'C {n}'] = float((t[:, 1:] ** 2).sum() / res.numel())
    return r
sets = {'lolv1': (f'{R}/LOLdataset', 'eval15/low', 'eval15/high'), 'lolv2_real': (f'{R}/LOL-v2/Real_captured', 'Test/Low', 'Test/Normal')}
B = f"{sys.argv[1]}/baseline_outputs"
methods = {'retinexformer': f'{B}/retinexformer/{{ds}}', 'glare': f'{B}/glare/{{ds}}', 'snr_aware': f'{B}/snr_aware/{{ds}}',
           'multinex': f'{B}/multinex/{{ds}}', 'mobileie': f'{B}/mobileie/{{ds}}',
           'OURS s42': 'kaggle_runs/{run42}/results/{ds}_seed42', 'OURS s123': 'kaggle_runs/{run123}/results/{ds}_seed123',
           'OURS s456': 'kaggle_runs/{run456}/results/{ds}_seed456'}
runs = {'lolv1': dict(run42='run4', run123='run7a', run456='run7a'), 'lolv2_real': dict(run42='run7a', run123='run7b', run456='run7b')}
cols = ['raw', 'scale', '+black level', '+saturation', '+chroma 2x2', 'full affine']
for ds, (root, lo, hi) in sets.items():
    pairs = find_pairs(root, lo, hi)
    print(f'\n{ds} (YCbCr PSNR after cumulative per-image global fits | residual after full affine, PSNR-equivalent per part)')
    print(f"{'method':14s}" + ''.join(f'{c:>13s}' for c in cols) + ' |' + ''.join(f'{c:>9s}' for c in ['Y high', 'Y mid', 'Y low', 'C high', 'C mid', 'C low']))
    for name, d in methods.items():
        d = d.format(ds=ds, **runs[ds])
        if not os.path.isdir(d): print(name, 'missing', d); continue
        fs = {stem(f): f for f in os.listdir(d)}
        acc = []
        for l, h in pairs:
            y = torch.from_numpy(np.asarray(load_rgb(h), np.float32) / 255).permute(2, 0, 1)[None]
            o = torch.from_numpy(np.asarray(load_rgb(os.path.join(d, fs[stem(l)])), np.float32) / 255).permute(2, 0, 1)[None]
            acc.append(analyse(o, y))
        m = {k: np.mean([a[k] for a in acc]) for k in acc[0]}
        print(f'{name:14s}' + ''.join(f'{np.mean([p(a[c]) for a in acc]):13.2f}' for c in cols) + ' |' +
              ''.join(f'{p(m[k]):9.2f}' for k in ['Y high', 'Y mid', 'Y low', 'C high', 'C mid', 'C low']), flush=True)
