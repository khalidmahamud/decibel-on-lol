# Training-recipe run (follows the failed plug-in pilot, baselines/plugin/PILOT.md)

Question: is the frozen model under-trained or held back by the LPIPS term?

Setup: `configs/lolv1_recipe.yaml` = `lolv1.yaml` with the LPIPS weight 0.05 -> 0 and 300 epochs (the frozen models
used 150; the cosine schedule stretches with the epoch count). Architecture, other losses, data split
(461/24, split_seed 0) and selection on validation PSNR every five epochs are unchanged. Seeds 42 and 123, one per T4.

Reference (frozen model, LOLv1, 150 epochs):

| seed | best val PSNR | mean of last 5 validations | run |
|---|---|---|---|
| 42  | 22.79 | 22.20 | kaggle_runs/run4 |
| 123 | 23.17 | 22.28 | kaggle_runs/run7a |
| mean | 22.98 | 22.24 | |

Decision rule, fixed before the run (2026-10-03), validation only:
PASS if the mean best validation PSNR over seeds 42 and 123 is at least 23.28 dB (+0.30, about the seed spread on
validation) AND the mean of the last five validations is above 22.24 dB (guards against the max over twice as many
checkpoints being higher by chance). PASS -> retrain the frozen configurations with this recipe (3 seeds, LOLv1 and
LOLv2-Real) and update the paper. FAIL -> keep the current models and submit. The test set is not used for this
decision (it is logged as monitor PSNR for analysis only).

## Result (2026-10-03): FAIL

Kaggle v14 (`kaggle_runs/run14`), both seeds completed 300 epochs.

| seed | best val (frozen -> recipe) | mean of last 5 validations (frozen -> recipe) |
|---|---|---|
| 42  | 22.79 @ 65 -> 23.01 @ 65  | 22.20 -> 21.41 |
| 123 | 23.17 @ 90 -> 22.79 @ 175 | 22.28 -> 22.28 |
| mean | 22.98 -> 22.90 | 22.24 -> 21.84 |

Neither condition holds (22.90 < 23.28; 21.84 < 22.24). Validation peaks early and then declines or plateaus, as in
the frozen runs: the model is not under-trained, and the longer schedule mainly adds overfitting. For analysis only
(not used for the decision), test PSNR of the selected checkpoints: 20.87 and 22.35 dB against 21.90 and 22.68 dB for
the frozen models. The frozen models are kept.
