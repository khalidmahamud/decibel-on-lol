# What Does a Decibel Mean on LOL?

Code, splits and analysis scripts for *What Does a Decibel Mean on LOL? Auditing Low-Light Enhancement
Benchmarks*: the benchmark audit and its probe model, **ExpoSpec**.

ExpoSpec enhances low-light images by **differentiable distribution alignment** in a decoupled
**luminance-frequency** space. About 1.08M parameters and 7.26 GMACs at 256×256.

![ExpoSpec architecture](assets/architecture.png)

*Status: manuscript in preparation. This repository replaces the code of the SSRN preprint
(FreqGAN); see [Changes from the SSRN preprint](#changes-from-the-ssrn-preprint-freqgan).*

## Method

1. The input is converted to YCbCr with a fixed BT.601 transform, and the luminance Y is
   split exactly into two detail bands and a smooth base (illumination) layer with a
   Laplacian decomposition.
2. A small network predicts the **target luminance distribution** of the enhanced image.
   The base layer is brightened by histogram specification toward that distribution,
   `T(v) = F_target⁻¹(F_input(v))`. The mapping is monotone by construction, and the
   predicted distribution is supervised directly with the ground-truth histogram.
   The same branch predicts a global 2×2 chroma transform (colour balance).
3. The resulting brightening gain is transferred to the detail bands and chroma. A
   lightweight U-Net attenuates it per pixel to limit noise amplification and adds small
   bounded corrections.

Training uses L1 + SSIM + LPIPS losses and a 1-Wasserstein loss on the predicted
distribution. There is no adversarial loss.

## Installation

```bash
git clone https://github.com/khalidmahamud/decibel-on-lol.git
cd decibel-on-lol
pip install -r requirements.txt
```

## Data

Use the official splits:

```
data/LOLdataset/our485/{low,high}      # LOLv1 train (485 pairs)
data/LOLdataset/eval15/{low,high}      # LOLv1 test (15 pairs)
data/LOL-v2/Real_captured/Train/{Low,Normal}   # LOLv2-Real train (689 pairs)
data/LOL-v2/Real_captured/Test/{Low,Normal}    # LOLv2-Real test (100 pairs)
```

Pairs are matched by filename, and any unmatched file is an error. For checkpoint
selection, 5% of the training pairs are held out as a validation set. The test set is
never used during training.

> **LOLv1 and LOLv2-Real overlap.** 93 of the 100 LOLv2-Real test images also appear in
> LOLv1 (`python scripts/check_overlap.py --train <LOLv1>/our485/low --test
> <LOLv2>/Real_captured/Test/Low`). A model trained on LOLv1 must not be reported as
> zero-shot on LOLv2-Real. Train on each dataset's own training split.

## Training

```bash
python scripts/train.py --config configs/lolv1.yaml --seed 42
python scripts/train.py --config configs/lolv2_real.yaml --seed 42 --data_root /path/to/Real_captured
# resume
python scripts/train.py --config configs/lolv1.yaml --seed 42 --resume runs/lolv1_seed42/latest.pth
```

### Controllable variant (ExpoSpec-C)

`configs/*_tf_anneal.yaml` trains with teacher forcing of the global stage. For each
training sample, the global parameters are replaced by their closed-form targets (the
ground truth's base-layer distribution and a least-squares chroma fit,
`ExpoSpec.global_targets`) with a probability that decays linearly from 0.5 to 0 at two
thirds of training; the global head is then trained only against its own targets. The
model runs automatically at test time, and follows a supplied target distribution much
more closely than the default model. `configs/*_tf.yaml` and `*_tf25.yaml` use a constant
probability, and the remaining `configs/lolv1_*.yaml` files are the ablations reported in
the paper.

`--monitor_test` also scores the test set at every validation. It is logged for analysis
only (for example, to measure what test-set checkpoint selection would add) and is never
used to select checkpoints.

## Evaluation

All metrics are computed per image at native resolution and then averaged. Every
full-reference metric is reported both **without** and **with** GT-mean correction
(`*_gtmean`: the output is scaled so that its mean gray level matches the ground truth).
`--oracle` additionally reports `oracle_*` metrics with the global stage conditioned on the
ground truth's closed-form global parameters. Like GT-mean, this uses ground-truth information
and is reported separately.

```bash
python scripts/evaluate.py --checkpoint runs/lolv1_seed42/best.pth \
    --low data/LOLdataset/eval15/low --high data/LOLdataset/eval15/high --name lolv1
python scripts/evaluate.py --checkpoint runs/lolv1_seed42/best.pth --low data/DICM --name dicm  # NIQE/BRISQUE
```

The weights of ExpoSpec and ExpoSpec-C on LOLv1 and LOLv2-Real (seeds 42, 123 and 456), at the validation-selected
epoch (`pretrained/<config>_seed<seed>.pth`) and the final epoch (`pretrained/<config>_seed<seed>_final.pth`, the
"final" rows), are exported by `scripts/export_weights.py` (weights and model configuration only; not tracked by git)
and load with `--checkpoint` in the same way.

## Efficiency

```bash
python scripts/benchmark.py --height 256 --width 256
```

This reports parameters, GMACs and GPU-synchronised latency at the stated resolution.

## Baselines and analyses

`baselines/run_baselines.py` re-evaluates published methods from their released weights
with their official preprocessing; `baselines/retrain/` and
`notebooks/kaggle_retrain_baselines.ipynb` retrain baselines under the same protocol as
this model. `audit/` contains the scripts behind the paper's analyses (error
decomposition, exposure learnability, dataset overlap, complexity).

## Tests

```bash
pytest tests
```

## Changes from the SSRN preprint (FreqGAN)

This version replaces the preprint's implementation. The main differences:

- No GAN, and no histogram alignment toward the low-light input. In the preprint's trained
  models, that alignment's learned weights had gone to about zero.
- The YCbCr transform is fixed and correctly inverted, and the frequency bands are an
  exact Laplacian split.
- Training and test use the official splits, with checkpoints selected on a validation
  split.
- Evaluation is at native resolution, reported with and without GT-mean. The preprint's
  numbers used 512×512 resizing plus GT-mean.

## License

MIT
