#!/usr/bin/env python
"""Single image inference script for FrequencyGAN."""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from PIL import Image
import torchvision.transforms as transforms

from freqgan import FrequencyGAN
from freqgan.utils import boost_vibrancy


def parse_args():
    parser = argparse.ArgumentParser(description='FrequencyGAN Inference')
    parser.add_argument(
        '--input', type=str, required=True,
        help='Input image or directory'
    )
    parser.add_argument(
        '--output', type=str, default='./output',
        help='Output directory'
    )
    parser.add_argument(
        '--checkpoint', type=str, required=True,
        help='Model checkpoint path'
    )
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--boost_saturation', type=float, default=1.2)
    parser.add_argument('--boost_contrast', type=float, default=1.1)
    return parser.parse_args()


def process_image(model, image_path, device, sat_factor, contrast_factor):
    """Process a single image."""
    img = Image.open(image_path).convert('RGB')

    # Ensure dimensions are divisible by 32
    w, h = img.size
    new_w = ((w + 31) // 32) * 32
    new_h = ((h + 31) // 32) * 32

    transform = transforms.Compose([
        transforms.Resize((new_h, new_w)),
        transforms.ToTensor(),
    ])

    input_tensor = transform(img).unsqueeze(0).to(device)

    # Normalize to [-1, 1]
    input_normalized = input_tensor * 2.0 - 1.0

    # Generate
    with torch.no_grad():
        result = model.generator((input_normalized + 1.0) / 2.0)
        enhanced = result['histogram_aligned']
        enhanced = boost_vibrancy(enhanced, sat_factor, contrast_factor)

    # Convert back to PIL
    output = enhanced.squeeze(0).cpu()
    output = transforms.ToPILImage()(output)
    output = output.resize((w, h), Image.LANCZOS)

    return output


def main():
    args = parse_args()
    os.makedirs(args.output, exist_ok=True)

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = FrequencyGAN(num_bands=3, lpips_net='alex')
    model.generator.load_state_dict(checkpoint['generator_state_dict'])
    model.eval().to(device)

    # Process input(s)
    if os.path.isfile(args.input):
        images = [args.input]
    else:
        images = [
            os.path.join(args.input, f) for f in os.listdir(args.input)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]

    print(f"Processing {len(images)} image(s)...")

    for img_path in images:
        print(f"  Processing: {os.path.basename(img_path)}")
        output = process_image(
            model, img_path, device,
            args.boost_saturation, args.boost_contrast
        )

        output_path = os.path.join(args.output, os.path.basename(img_path))
        output.save(output_path)

    print(f"\nDone! {len(images)} images saved to {args.output}")


if __name__ == '__main__':
    main()
