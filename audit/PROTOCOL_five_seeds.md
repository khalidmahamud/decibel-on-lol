# Two more seeds for the global-stage comparisons (fixed before the run, 2026-10-08)

## Why

With three seeds (42, 123, 456) and the seed-variance correction of `audit/bootstrap.py` (each model's per-image
seed deviations scaled by sqrt(n / (n - 1)) before seeds are resampled), the LOLv1 test-PSNR difference between the
one-number global stage (`lolv1_gamma`) and the full model is -1.26 dB, 95 % CI [-2.57, +0.06]: borderline. The
difference between the direct curve (`lolv1_curve`) and the full model is -0.75 dB, [-2.47, +0.87]. Two seeds are
added to settle both. The paper states that they were added because the three-seed interval was borderline.

## Runs

Kaggle notebook `notebooks/kaggle_train.ipynb`, `PART = 'D'`: configs `lolv1`, `lolv1_gamma`, `lolv1_curve`, seeds
**789** and **1011**, 150 epochs, code as at the commit that adds this file. Checkpoints are selected on the
validation split exactly as before. In addition, the test exposure error (RMS of the log mean luminance of the output
against the reference) is logged at every validation step and the weights are kept at every validation step; neither
affects training or selection.

## Analysis (whatever the result)

1. All five seeds (42, 123, 456, 789, 1011) of each of the three configurations are reported; no seed is dropped.
2. LOLv1 test set, `lolv1_gamma` minus `lolv1` and `lolv1_curve` minus `lolv1`: PSNR, SSIM, LPIPS, GT-mean PSNR and
   Delta E 2000, at the validation-selected checkpoint and at the final-epoch checkpoint, each with the bootstrap of
   `audit/bootstrap.py` (images resampled, seeds of each model resampled with the correction sqrt(5/4)).
3. The paper's wording follows the five-seed intervals: a difference is called established only when its 95 %
   interval excludes zero; otherwise the paper reports the mean, the interval and the number of seeds with the same
   sign.
4. Indication only (two seeds): for the two new full-model seeds, the test exposure error of the test-selected
   checkpoint (highest logged test PSNR) against that of the validation-selected checkpoint.
