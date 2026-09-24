#!/usr/bin/env python
"""Enhance an image or a folder of images.

    python scripts/inference.py --checkpoint runs/lolv1_seed42/best.pth --input photo.jpg --output out/
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from ddalfnet.data import UnpairedImageDataset, load_rgb, to_tensor  # noqa: E402

from evaluate import load_model, save_image  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description='DDA-LFNet inference')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--input', required=True, help='image file or folder')
    parser.add_argument('--output', default='./output')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    model = load_model(args.checkpoint, device)
    os.makedirs(args.output, exist_ok=True)

    if os.path.isfile(args.input):
        items = [{'low': to_tensor(load_rgb(args.input)), 'name': os.path.basename(args.input)}]
    else:
        items = UnpairedImageDataset(args.input)

    with torch.no_grad():
        for item in items:
            out = model(item['low'].unsqueeze(0).to(device))['output']
            path = os.path.join(args.output, os.path.splitext(item['name'])[0] + '.png')
            save_image(out, path)
            print(path)


if __name__ == '__main__':
    main()
