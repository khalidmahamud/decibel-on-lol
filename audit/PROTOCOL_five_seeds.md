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

## Amendment (2026-10-09, before the results of the five-seed run were seen)

A further review pointed out that three to five seeds agreeing in sign is weak evidence (three same-sign seeds
correspond to p = 0.125 one-sided) and that training is cheap enough for more. Before any result of seeds 789 and
1011 was available, the analysis is extended to **ten seeds** per configuration: 42, 123, 456, 789, 1011 and
**1213, 1415, 1617, 1819, 2021** (notebook `PART = 'E1'`, `'E2'`, `'E3'`; same code, settings and logging as part D).

- Primary analysis: all ten seeds of `lolv1`, `lolv1_gamma` and `lolv1_curve`, as in items 2-3 above, with the seed
  correction sqrt(10/9); additionally a sign test over the ten seed pairs (seed-matched differences).
- The five-seed analysis originally registered above is also reported, unchanged.
- The exposure comparison of item 4 uses all seven new full-model seeds (789-2021).
- Part E3 also times DDA-LFNet on the T4 at 600 x 400 (the LOLv1 resolution), so that the comparison with one
  CLE Diffusion sampling (timed at 600 x 400) uses one resolution.

## Second amendment (2026-10-09, after the part-D run finished but before any of its results were opened)

The ten-seed extension (parts E1-E3) is withdrawn; the **five-seed analysis registered above (items 1-4) is the
primary analysis**. Reasons, both known before the part-D results: (a) GPU budget (parts E1-E3 are about 23 GPU
hours); (b) on the three-seed results, the scenes-only intervals (`ci95_scenes_only` in `audit/bootstrap.json`, the
limit for unlimited seeds) are [-2.21, -0.42] and [-1.34, -0.22] dB for the one-number stage (selected, final) and
[-1.66, +0.15] and [-1.30, +0.35] dB for the direct curve, so the 15 LOLv1 test images rather than the number of seeds
limit the intervals, and the direct-curve comparison cannot be settled by more seeds. The decision was made without
knowledge of any part-D result.

- Primary: five seeds (42, 123, 456, 789, 1011) of `lolv1`, `lolv1_gamma`, `lolv1_curve`, items 2-3 above, seed
  correction sqrt(5/4); additionally a sign test over the five seed-matched pairs (reported as a count, one-sided
  p = 1/32 if all five agree).
- Item 4 (exposure of test-selected against validation-selected checkpoints) uses the two new full-model seeds.
- The GPU timing at 600 x 400 planned for part E3 is run separately (timing only, no training).

## Addition after the five-seed results (2026-10-09, not part of the registration)

Seen at this point: the automatic five-seed differences (items 2-3). Not yet seen: the matched-brightness comparison
for the new seeds. The comparison of the one-number stage and the full model with both set to the reference brightness
by the same search (`audit/scalar_control.py`, LOLv1 and LSRW; three seeds so far) is extended to seeds 789 and 1011 of
both, so that every global-stage result in the paper uses the same five seeds. It is reported whatever the result, and
the paper says that it was added after the automatic five-seed results were known.
