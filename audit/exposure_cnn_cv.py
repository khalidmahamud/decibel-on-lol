"""Exposure learnability: 5-fold CV on our485 (no test data; --grouped: folds of whole scenes). Does DENSE supervision of a coarse reference-illumination map predict exposure better than
SCALAR supervision (one number per image)? Same backbone, same input, same data; selection on validation.
Exposure = log mean luminance of the reference; dense prediction -> log mean of exp(predicted map)."""
import os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '.')
from ddalfnet.data import find_pairs, load_rgb, to_tensor
from ddalfnet.data.datasets import split_train_val
from ddalfnet.models import rgb_to_ycbcr

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
R = os.path.join(os.environ.get('LLIE_DATA', './data'), 'LOLdataset')
tr, va = split_train_val(find_pairs(R, 'our485/low', 'our485/high'), 0.05, 0)
te = find_pairs(R, 'eval15/low', 'eval15/high')
SIZE = (256, 384)


def load(pairs):
    X, M = [], []
    for lo, hi in pairs:
        x, y = to_tensor(load_rgb(lo))[None], to_tensor(load_rgb(hi))[None]
        x = F.interpolate(torch.cat([x, rgb_to_ycbcr(x)[:, :1]], 1), size=SIZE, mode='area')
        M.append(F.interpolate(rgb_to_ycbcr(y)[:, :1], size=(SIZE[0] // 16, SIZE[1] // 16), mode='area'))
        X.append(x)
    X, M = torch.cat(X), torch.cat(M)
    return X, M, torch.log(M.mean((1, 2, 3)))   # input, coarse reference luminance, log mean luminance


Xtr, Mtr, Ytr = load(tr); Xva, Mva, Yva = load(va); Xte, Mte, Yte = load(te)


class Net(nn.Module):
    def __init__(self, width=32, dense=False):
        super().__init__()
        chans = [4, width // 2, width, 2 * width, 2 * width]
        self.f = nn.Sequential(*[nn.Sequential(nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.GroupNorm(4, b), nn.GELU())
                                 for a, b in zip(chans[:-1], chans[1:])])
        c = chans[-1]
        self.ctx = nn.Sequential(nn.Linear(2 * c, c), nn.GELU())
        self.dense = dense
        self.head = nn.Sequential(nn.Conv2d(2 * c, c, 3, 1, 1), nn.GELU(), nn.Conv2d(c, 1, 1)) if dense else \
            nn.Sequential(nn.Linear(2 * c, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, x):
        f = self.f(x)                                                   # (B, c, H/16, W/16)
        g = self.ctx(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))   # global context
        if not self.dense:
            return None, self.head(torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1))[:, 0]
        m = self.head(torch.cat([f, g[:, :, None, None].expand_as(f)], 1))   # log reference luminance map
        return m, torch.log(m.exp().mean((1, 2, 3)))


def run(dense, seed, epochs=60):
    torch.manual_seed(seed)
    net = Net(dense=dense)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    r2 = lambda p, y: float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    best = (-1e9, None, None)
    rms = lambda p, y: float(((p - y) ** 2).mean().sqrt())
    for ep in range(epochs):
        net.train()
        for idx in torch.randperm(len(Xtr)).split(16):
            x, m, y = Xtr[idx], Mtr[idx], Ytr[idx]
            if torch.rand(1) < 0.5:
                x, m = x.flip(-1), m.flip(-1)
            pm, py = net(x)
            loss = F.l1_loss(pm, torch.log(m + 1e-3)) if dense else F.mse_loss(py, y)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            rv = r2(net(Xva)[1], Yva)
            if rv > best[0]:
                pt = net(Xte)[1]
                best = (rv, r2(pt, Yte), rms(pt, Yte))
    return best   # validation R^2 of the selected epoch, its test R^2 and RMS log error



Xall, Mall, Yall = torch.cat([Xtr, Xva]), torch.cat([Mtr, Mva]), torch.cat([Ytr, Yva])
# --repeat R (R >= 1): another assignment of scenes to folds and other initial weights; R = 0 is the reported run
REPEAT = int(sys.argv[sys.argv.index('--repeat') + 1]) if '--repeat' in sys.argv else 0
if '--grouped' in sys.argv:
    # folds of whole scenes (audit/scene_clusters_lolv1.json): no re-capture in training and held-out fold at once
    sys.path.insert(0, 'audit')
    from exposure_predictability import scene_folds
    folds = [torch.from_numpy(f) for f in scene_folds([os.path.basename(lo) for lo, _ in tr + va], seed=REPEAT)]
else:
    folds = torch.randperm(len(Xall), generator=torch.Generator().manual_seed(0)).chunk(5)

def cv(dense, epochs=40):
    preds = torch.zeros(len(Xall))
    for k, f in enumerate(folds):
        tr_idx = torch.cat([g for j, g in enumerate(folds) if j != k])
        torch.manual_seed(k + 1000 * REPEAT)
        net = Net(dense=dense); opt = torch.optim.Adam(net.parameters(), 1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(epochs):
            net.train()
            for idx in tr_idx[torch.randperm(len(tr_idx))].split(16):
                x, m, y = Xall[idx], Mall[idx], Yall[idx]
                if torch.rand(1) < 0.5: x, m = x.flip(-1), m.flip(-1)
                pm, py = net(x)
                loss = F.l1_loss(pm, torch.log(m + 1e-3)) if dense else F.mse_loss(py, y)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            preds[f] = net(Xall[f])[1]          # final epoch, no selection
    err = preds - Yall
    r2 = float(1 - (err ** 2).sum() / ((Yall - Yall.mean()) ** 2).sum())
    return r2, float(err.abs().mean()), float(err.std()), float(err.pow(2).mean().sqrt())

if '--test' in sys.argv:
    # the scalar predictor trained on the training split and selected on validation, scored on the 15 test images
    # (python audit/exposure_cnn_cv.py --test)
    for seed in range(3):
        rv, rt, et = run(False, seed)
        print(f'scalar predictor, seed {seed}: validation R^2 {rv:+.3f} | LOLv1 test R^2 {rt:+.3f}, RMS log error {et:.3f}',
              flush=True)
    sys.exit()

for name, dense in [('scalar supervision (current design)', False), ('dense map supervision (proposed)', True)]:
    t = time.time(); r2, mae, sd, rms = cv(dense)
    print(f'{name:36s} 5-fold CV on 485 images: R^2 {r2:+.3f}   mean |log error| {mae:.3f}   error std {sd:.3f}   '
          f'RMS log error {rms:.3f}   ({time.time() - t:.0f}s)', flush=True)
