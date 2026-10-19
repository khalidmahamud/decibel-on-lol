# How often are LOLv1-trained weights evaluated on the LOLv2-Real test set?

Survey for practice (v) of the paper (never evaluate across LOLv1 and LOLv2-Real without removing the shared pairs;
86 of the 100 LOLv2-Real test inputs are LOLv1 training inputs). Sample: 34 low-light enhancement papers on arXiv
(2020-2026), the widely cited and recent methods we found by title search; this is a convenience sample, not a
systematic review. For each, the text of the arXiv version was searched for how LOL data were used for training and
testing (survey done 2026-10-19; quotes are from the arXiv PDFs).

Columns: **v2-test** = reports results on the LOLv2-Real test set (all or part of it); **cross** = evaluates weights
trained on LOLv1 (its own or baselines') on the LOLv2-Real test set without removing the shared pairs.

| arXiv | Method | v2-test | cross | Where (arXiv PDF) | Evidence |
|---|---|---|---|---|---|
| 2306.00306 | DiffLL (wavelet diffusion) | yes | **yes** | p. 6 (Sec. 4.1, datasets); Table 1, p. 7 (LOLv2-real columns) | "Our network is trained and evaluated on the LOLv1 dataset ... Additionally, we adopt 2 real-world paired datasets, including LOLv2-real ... and LSRW, to evaluate the performance"; "∗ denotes the methods are retrained on the LOLv1 training set" |
| 2401.03788 | CFWD | yes | **yes** | p. 6 (datasets); Table I, p. 7 (LOLv2-Real captured columns) | "Our network is trained and evaluated on the LOLv1 dataset ... In addition, we employ two other real-world pairwise datasets, LOLv2Real captured, and LSRW, to evaluate the performance" |
| 2408.01276 | Wave-Mamba | yes | **yes** | p. 6 (datasets); Table 2, p. 7 | LOL: "485 pairs used for training and 15 pairs set aside for testing. We also used LOLv2-Real to test model performance." |
| 2408.06245 | LDENet | yes | **yes** | Table I, p. 4; Table III caption, p. 6 | "We pre-train on LOL-v1 dataset and test on LOL-v1, LOL-v2 and LDIS dataset" |
| 2403.12933 | QuadPrior | yes | **yes** (baselines) | p. 6 (benchmark settings); Table 1, p. 6--7 | supervised baselines with train set "LOL"; "For LOL, we adopt the official test sets of LOL v1 and LOL v2" |
| 2305.10028 | PyDiff | yes (filtered) | no, overlap removed | p. 6 (LOLV2 REAL PART); Table 2, p. 6 | "Since the test set of LOLV2 REAL PART overlaps with the training set of the LOL dataset, we combine the training set and test set of LOLV2 REAL PART and filter out the overlapping parts with the LOL training set by the ID of the images" |
| 2303.11722 | NeRCo | part (35 images) | no | -- | trained and tested on LSRW; LOL evaluation on the 15 LOLv1 and 35 LOLv2 test images |
| 2205.14871 | IAT | yes | no | -- | separate LOLv1 and LOLv2-Real training |
| 2303.06705 | Retinexformer | yes | no | -- | separate splits 485:15, 689:100 |
| 2304.07039 | SKF | yes | unclear | -- | protocol per dataset not stated |
| 2310.17577 | GSAD | yes | no | -- | "we trained and tested our models on LOLv1 and LOLv2 datasets separately" |
| 2311.11638 | Reti-Diff | yes | no | -- | follows Retinexformer's training |
| 2405.03349 | RetinexMamba | yes | no | -- | separate splits |
| 2406.01028 | LLEMamba | yes | no | -- | separate splits |
| 2407.12431 | GLARE | yes | no | -- | 485/689 training pairs, 15/100 test |
| 2412.13443 | DarkIR | yes | no | -- | trains on LOLv2 (with LOLBlur, LSRW), not LOLv1 |
| 2412.20916 | GPP-LLIE | yes | no | -- | "we train our model using 485, 689, and 900 LL-NL pairs on LOL, LOL-v2-real, and LOL-v2-synthetic" |
| 2502.20272 | HVI-CIDNet | yes | no | -- | separate LOLv1 and LOLv2-Real training |
| 2503.07417 | GM-MoE | yes | no | -- | separate datasets |
| 2503.14535 | (ICLR 2025, unsupervised) | yes | unclear | -- | source of baseline weights not stated |
| 2505.23068 | URWKV | yes | no | -- | LOLv2 only |
| 2507.01838 | MobileIE | yes | no | -- | "the LOLv1 and LOLv2 datasets are used for both training and testing" |
| 2507.06814 | HVI-CIDNet+ | yes | no | -- | separate training |
| 2604.10359 | Multinex | yes | no | -- | separate splits |
| 2608.01886 | CMI-guided network | yes | no | -- | "consistent training and evaluation settings on LOLv1 or LOLv2" |
| 2109.05923 | LLFlow | no (VE-LOL) | -- | -- | cross-dataset test "train ... on the LOL dataset and test ... on the testing set of VE-LOL" (overlap with LOLv1 not checked) |
| 2308.13164 | Diff-Retinex | no (VE-LOL-L) | -- | -- | LOL and VE-LOL-L |
| 2012.05609 | RUAS | no | -- | -- | own split of LOL |
| 2111.15557 | Bread | no | -- | Figure 6 caption, p. 6 | LOLv1 only; notes "The ground truth of training data in the LOL dataset typically has less vivid color than that of evaluation" |
| 2204.10137 | SCI | no | -- | -- | MIT and LSRW |
| 2212.11548 | LLFormer | no | -- | -- | UHD-LOL and LOLv1 |
| 2308.08197 | SR-DACE | no | -- | -- | LOL test, LSRW, SICE |
| 2407.08939 | LightenDiffusion | no | -- | -- | LOL and LSRW |
| 2409.18899 | DPLUT | no | -- | -- | LOL and SICE |

**Count.** Of the 34 papers in the sample, 25 report results on (all or part of) the LOLv2-Real test set. Of these 25, 5 (20 %) evaluate
LOLv1-trained weights on it without removing the shared pairs: 4 for their own model (DiffLL, CFWD, Wave-Mamba,
LDENet) and 1 for its supervised baselines (QuadPrior); 1 (PyDiff) removes the overlap first, 2 are unclear and 17 do not
evaluate across the two datasets. Earlier, FLW-Net (Zhang et al. 2023, cited in the paper) also reports
LOLv1-trained results on the LOLv2 test set while noting that LOLv2 contains most of LOLv1.
