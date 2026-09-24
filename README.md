# FreqGAN: Frequency-Aware Generative Adversarial Network for Low-Light Image Enhancement

A PyTorch implementation of FreqGAN for enhancing low-light images using frequency decomposition and adversarial training.

## Features

- **Frequency Decomposition**: Processes images in YCbCr space with learnable frequency band filters
- **Differentiable Histogram Alignment**: CDF-based color matching for accurate color reproduction
- **Multi-Loss Training**: Combines L1, perceptual (LPIPS), histogram, chroma, and saturation losses
- **Adaptive Training**: Dynamic discriminator/generator training ratios for stable training

## Installation

```bash
# Clone the repository
git clone https://github.com/username/FreqGAN.git
cd FreqGAN

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

## Quick Start

### Training

```bash
python scripts/train.py --config configs/lolv1.yaml
```

### Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/best_checkpoint.pth \
    --dataset lolv1 \
    --data_root /path/to/LOLv1/Test
```

### Single Image Inference

```bash
python scripts/inference.py \
    --input /path/to/image.jpg \
    --output ./output \
    --checkpoint checkpoints/best_checkpoint.pth
```

## Pretrained Models

Pretrained checkpoints for all 3 seeds (42, 123, 456) are available on [Google Drive](https://drive.google.com/drive/folders/1Hgcf2dn-KEkMZTH_M_cLSjXBrGC9xXUJ?usp=sharing).

## Project Structure

```
FreqGAN/
├── configs/                    # YAML configuration files
│   ├── default.yaml
│   ├── lolv1.yaml
│   └── lolv2.yaml
├── freqgan/                    # Main package
│   ├── models/                 # Model architectures
│   │   ├── generator.py
│   │   ├── discriminator.py
│   │   ├── frequency_gan.py
│   │   └── modules/            # Sub-modules
│   ├── losses/                 # Loss functions
│   ├── data/                   # Dataset classes
│   ├── engine/                 # Training and validation
│   ├── metrics/                # Quality metrics
│   └── utils/                  # Utilities
├── scripts/                    # Entry point scripts
│   ├── train.py
│   ├── evaluate.py
│   ├── inference.py
│   └── benchmark.py
├── pretrained/                 # Pretrained model weights
├── requirements.txt
├── setup.py
└── README.md
```

## Configuration

Configuration files are in YAML format. Key parameters:

```yaml
model:
  num_bands: 3          # Number of frequency bands
  lpips_net: 'alex'     # LPIPS backbone

training:
  epochs: 1500
  batch_size: 32
  lr_g: 1.0e-4          # Generator learning rate
  lr_d: 2.0e-4          # Discriminator learning rate

data:
  patch_size: 128       # Training patch size
  patches_per_image: 6  # Patches extracted per image
```

## Supported Datasets

- **LOL-v1**: Low-light dataset with paired images
- **LOL-v2**: Extended version with real and synthetic pairs
- **SICE**: Multi-exposure image dataset
- **DICM, LIME, MEF, NPE, VV**: Unpaired evaluation datasets

## Model Architecture

![FreqGAN Architecture](assets/generator_architecture.jpg)

## Results

Results reported as mean ± std over 3 seeds (42, 123, 456). Model: **0.96M params, 6.98 GFLOPs**.

### Full-Reference Metrics (PSNR↑ / SSIM↑ / LPIPS↓)

| Dataset | PSNR | SSIM | LPIPS |
|---------|------|------|-------|
| LOLv1 | 27.43 ± 0.19 | **0.922** ± 0.001 | 0.122 ± 0.007 |
| LOLv2-Real | **30.21** ± 0.09 | **0.924** ± 0.001 | 0.101 ± 0.004 |
| LOLv2-Synthetic | 20.97 ± 0.30 | 0.817 ± 0.010 | 0.255 ± 0.010 |
| SICE | **19.39** | **0.72** | - |
| Sony-Total-Dark | 20.55 | 0.69 | - |

### No-Reference Metrics (BRISQUE↓ / NIQE↓)

| Dataset | BRISQUE | NIQE |
|---------|---------|------|
| DICM | 26.36 | 4.29 |
| LIME | 27.93 | 4.73 |
| MEF | 31.40 | 4.57 |
| NPE | 21.52 | 3.83 |
| VV | **19.56** | 3.72 |

## Datasets

| Dataset | Type | Split | Source |
|---------|------|-------|--------|
| LOLv1 | Paired | 485 train / 15 test | [Chen Wei et al.](https://daooshee.github.io/BMVC2018website/) |
| LOLv2-Real | Paired | 689 train / 100 test | [Wenhan Yang et al.](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) |
| LOLv2-Synthetic | Paired | 900 train / 100 test | [Wenhan Yang et al.](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) |
| SICE | Paired | 589 test | [Jianrui Cai et al.](https://github.com/csjcai/SICE) |
| Sony-Total-Dark | Paired | 93 test | [Chen et al. (SID)](https://github.com/cchen156/Learning-to-See-in-the-Dark) |
| DICM | Unpaired | 64 test | [Chulwoo Lee et al.](https://mcl.korea.ac.kr/projects/LDR/LDR_TEST_IMAGES_DICM.zip) |
| LIME | Unpaired | 10 test | [Xiaojie Guo et al.](https://sites.google.com/view/xjguo/lime) |
| MEF | Unpaired | 17 test | [Kede Ma et al.](https://ece.uwaterloo.ca/~k29ma/papers/15_TIP_MEF.html) |
| NPE | Unpaired | 84 test | [Shuhang Wang et al.](https://blog.sina.com.cn/s/blog_a26c5e2c0102v1bk.html) |
| VV | Unpaired | 24 test | [Vassilios Vonikakis](https://sites.google.com/site/voaborje/natural-images) |

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgements

- [LPIPS](https://github.com/richzhang/PerceptualSimilarity) for perceptual loss
- [pyiqa](https://github.com/chaofengc/IQA-PyTorch) for image quality metrics
- LOL dataset authors for the benchmark data
