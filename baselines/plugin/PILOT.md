# Plug-in pilot: DDA-LFNet's global stage as a front-end for Retinexformer

Question: does the explicit global stage improve a strong backbone trained under the same protocol?

Setup (LOLv2-Real, our 655/34 split): Retinexformer's official LOLv2-Real configuration, unchanged except for the
network (`RetinexFormerDDA` = `GlobalFrontEnd` + Retinexformer) and the added distribution loss (weight 1.0); two T4
GPUs, batch 4 per GPU, manual_seed 100, validation every 1k iterations on the 34 held-out pairs, stopped at 30k
iterations (the learning rate is constant at 3e-4 until 46k in this schedule, so both runs are in the same phase).
Parameters: 1.606M -> 1.700M (+0.095M).

Baseline: the plain Retinexformer retrain (kaggle_runs/run12rf, same configuration and seed): mean validation PSNR over
10k-30k = 20.69 dB (sd 0.30 over the 21 checkpoints), best 21.25 dB at 18k.

Decision rule, fixed before the pilot ran (2026-10-02): PASS if the plug-in's mean validation PSNR over 10k-30k is at
least 21.09 dB (baseline + 0.4 dB, about the seed spread of DDA-LFNet on validation). PASS -> full runs (150k
iterations, 3 seeds, LOLv1 as well) and a module-centred paper. FAIL -> one training-recipe run for DDA-LFNet, then
submit the current paper. The test set is not used for this decision.

## Result (2026-10-03): FAIL

Plug-in run: Kaggle v13 (`kaggle_runs/run13dda`), configuration identical to the baseline apart from the network and
the distribution loss (checked by diff), 30k iterations.

| | mean val PSNR 10k-30k | sd | best |
|---|---|---|---|
| Retinexformer (run12rf) | 20.69 | 0.30 | 21.25 @ 18k |
| + DDA global front-end (run13dda) | 20.34 | 0.32 | 20.94 @ 15k |

The plug-in is 0.35 dB below the baseline on average (paired by checkpoint), and above it at only 3 of 21 checkpoints.
Threshold 21.09 dB not met -> FAIL. Per the rule, the plug-in is not tuned further and the test set was not evaluated.
