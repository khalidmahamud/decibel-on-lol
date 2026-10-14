#!/usr/bin/env python
"""Contact sheets for a visual check of the scene clusters (re-captures missed by the thumbnail criterion, e.g. with
a large change of viewpoint). Each test scene's reference beside its nearest reference images by ImageNet ResNet-18
features (cosine similarity of the pooled features; robust to moderate viewpoint changes): for LOLv1, the 4 nearest
training references (green frame: same scene by the thumbnail criterion); for LOLv2-Real, one reference per test
scene (identical references, 43 scenes), the nearest other test scene and the 3 nearest training references.

    python audit/scene_check_sheets.py --data <LLIE_DATASETS> --out <folder>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'audit'))
W, H = 150, 100


def features(paths, net, tf):
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = torch.stack([tf(Image.open(p).convert('RGB')) for p in paths[i:i + 32]])
            out.append(torch.nn.functional.normalize(net(x), dim=1))
    return torch.cat(out).numpy()


def sheet(rows, out, labels):
    img = Image.new('RGB', (len(rows[0]) * (W + 6) + 6, len(rows) * (H + 18) + 6), 'white')
    d = ImageDraw.Draw(img)
    for r, row in enumerate(rows):
        for c, (path, text, colour) in enumerate(row):
            x, y = 6 + c * (W + 6), 6 + r * (H + 18)
            img.paste(Image.open(path).convert('RGB').resize((W, H)), (x, y))
            if colour:
                d.rectangle([x - 2, y - 2, x + W + 1, y + H + 1], outline=colour, width=3)
            d.text((x, y + H + 2), text, fill='black')
    img.save(out)
    print(out, len(rows), 'rows;', labels)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    net = torchvision.models.resnet18(weights='IMAGENET1K_V1').eval()
    net.fc = torch.nn.Identity()
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    tf = torchvision.transforms.Compose([torchvision.transforms.Resize(224), torchvision.transforms.ToTensor(),
                                         torchvision.transforms.Normalize(w.transforms().mean, w.transforms().std)])
    # LOLv1
    v1 = os.path.join(args.data, 'LOLdataset')
    sc = json.load(open(os.path.join(ROOT, 'audit', 'scene_clusters_lolv1.json')))['scene']
    tr = sorted(os.listdir(os.path.join(v1, 'our485', 'high')), key=lambda f: int(f[:-4]))
    te = sorted(os.listdir(os.path.join(v1, 'eval15', 'high')), key=lambda f: int(f[:-4]))
    ftr = features([os.path.join(v1, 'our485', 'high', f) for f in tr], net, tf)
    fte = features([os.path.join(v1, 'eval15', 'high', f) for f in te], net, tf)
    rows = []
    for i, f in enumerate(te):
        sim = ftr @ fte[i]
        row = [(os.path.join(v1, 'eval15', 'high', f), f'test {f}', None)]
        for j in np.argsort(-sim)[:4]:
            same = sc[f'train/{tr[j]}'] == sc[f'test/{f}']
            row.append((os.path.join(v1, 'our485', 'high', tr[j]), f'{tr[j]} {sim[j]:.2f}', 'green' if same else None))
        rows.append(row)
    sheet(rows, os.path.join(args.out, 'lolv1_test.png'), 'test | 4 nearest training references')
    # LOLv2-Real
    v2 = os.path.join(args.data, 'LOL-v2', 'Real_captured')
    from bootstrap import scene_groups
    te2 = sorted(os.listdir(os.path.join(v2, 'Test', 'Normal')))
    tr2 = sorted(os.listdir(os.path.join(v2, 'Train', 'Normal')))
    g = scene_groups(os.path.join(v2, 'Test', 'Normal'), te2)
    reps = {}
    for f in te2:
        reps.setdefault(g[f], f)
    reps = list(reps.values())
    fte2 = features([os.path.join(v2, 'Test', 'Normal', f) for f in reps], net, tf)
    ftr2 = features([os.path.join(v2, 'Train', 'Normal', f) for f in tr2], net, tf)
    rows = []
    for i, f in enumerate(reps):
        st = fte2 @ fte2[i]
        st[i] = -1
        k = int(np.argmax(st))
        row = [(os.path.join(v2, 'Test', 'Normal', f), f'test {f[6:-4]}', None),
               (os.path.join(v2, 'Test', 'Normal', reps[k]), f'test {reps[k][6:-4]} {st[k]:.2f}', 'orange')]
        s2 = ftr2 @ fte2[i]
        for j in np.argsort(-s2)[:3]:
            row.append((os.path.join(v2, 'Train', 'Normal', tr2[j]), f'train {tr2[j][6:-4]} {s2[j]:.2f}', None))
        rows.append(row)
    half = (len(rows) + 1) // 2
    sheet(rows[:half], os.path.join(args.out, 'lolv2_test_a.png'), 'test scene | nearest other test scene | 3 nearest training')
    sheet(rows[half:], os.path.join(args.out, 'lolv2_test_b.png'), 'continued')


if __name__ == '__main__':
    main()
