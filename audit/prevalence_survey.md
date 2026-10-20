# How often are LOLv1-trained weights evaluated on the LOLv2-Real test set?

Survey for practice (v) of the paper (never evaluate across LOLv1 and LOLv2-Real without removing the shared pairs;
86 of the 100 LOLv2-Real test inputs are LOLv1 training inputs). Two parts: a systematic survey of four venues, and an
earlier spot check of arXiv papers. Each paper is judged by what its text states (survey done 2026-10-19).

## 1. Systematic survey: CVPR, ICCV, ECCV and NeurIPS, 2023-2025

Scope: every paper in the CVPR 2023-2025, ICCV 2023 and 2025, ECCV 2024 and NeurIPS 2023-2025 proceedings (CVF open
access, ecva.net, papers.nips.cc) whose title matches low-light, low light, underexposed, dark, night, illumination,
exposure, Retinex, LLIE or light enhancement: 177 papers. Their venue PDFs were searched for LOLv2-Real (also written
LOL-v2, LOL-real, Real_captured, VE-LOL); 28 report results on the LOLv2-Real test set (all or part of it). For
these, the training data behind each LOLv2-Real result was read from the text. Machine-readable list:
`audit/prevalence_survey_venues.json`.

| Venue | Method | Category | Evidence (venue PDF) |
|---|---|---|---|
| ICCV2025 | CWNet | cross (own) | p. 6: "For LOLv2-Real evaluation, we use the model trained on LOLv1 to demonstrate cross-dataset generalization" (Table 1, p. 6) |
| ICCV2025 | PASD | cross (own, unsupervised) | p. 5: "Our model is trained on the LOL-v1 dataset"; LOL-v2-real results (Table 1, p. 6); its table also lists 28.86 dB for DiffLL on LOL-v2-real |
| CVPR2024 | QuadPrior | cross (baselines) | p. 6: "For LOL, we adopt the official test sets of LOL v1 and LOL v2, resulting in 115 low-/normal-light image pairs"; supervised baselines "trained on LOL" (Table 1, p. 6) |
| ICCV2025 | SCUF ("From Enhancement to Understanding") | unclear | p. 7: "supervised methods are trained on LOL"; evaluation on LOLv2-real and LSRW; which LOL is not stated |
| CVPR2023 | DAConv | separate | LOLv1 485/15 and LOL-v2-Real 689/100 train/test splits (Table 2) |
| CVPR2023 | SMG | separate | LOL-real and LOL-synthetic used as separate datasets |
| CVPR2023 | SKF | separate | LOL (485/15) and LOL-v2 real (689/100) with their own splits |
| CVPR2024 | Specularity Factorization | separate | "standard train/test splits" |
| CVPR2025 | URWKV | separate | LOLv2 only |
| CVPR2025 | ReDDiT | separate | per-dataset training |
| CVPR2025 | HVI-CIDNet | separate | separate LOLv1 and LOLv2-Real training |
| CVPR2025 | DarkIR | separate | trains on LOLv2 (with LOLBlur, LSRW), not LOLv1 |
| ECCV2024 | LDRM (frequency disentanglement) | separate | LOL-v2 real subset, 689 training samples |
| ECCV2024 | GLARE | separate | 485/689 training, 15/100 test |
| ICCV2023 | IAGC | separate | LOL-v1 485/15, LOL-v2real 689/100 |
| ICCV2023 | RQ-LLIE | separate | separate splits |
| ICCV2023 | Retinexformer | separate | separate splits 485:15, 689:100 |
| ICCV2023 | NeRCo | separate | trained on LSRW; LOL evaluation on 15 LOLv1 and 35 LOLv2 test images |
| ICCV2025 | LFPV | separate | LOL-real and SID; no cross-version training stated |
| ICCV2025 | GM-MoE | separate | separate splits |
| ICCV2025 | GT-Mean Loss | separate | separate splits |
| ICCV2025 | Event-based illumination estimation | separate | splits 485:15, 689:100, 900:100 |
| ICCV2025 | BSCNet | separate | each sub-dataset with its own split |
| NeurIPS2023 | GSAD | separate | "trained and tested our models on LOLv1 and LOLv2 datasets separately" |
| NeurIPS2024 | MambaLLIE | separate | LOL-V2-real 689/100 |
| NeurIPS2024 | ECMamba | separate | "official training and testing data" |
| NeurIPS2024 | P-IEANet | separate | baselines retrained per dataset |
| NeurIPS2025 | Spike-RetinexFormer | separate | follows Retinexformer protocol |

**Count.** Of the 28 venue papers with LOLv2-Real test results, 3 (11 %) evaluate LOLv1-trained weights on that
test set without removing the shared pairs: CWNet (ICCV 2025) and PASD (ICCV 2025, unsupervised, trained on LOLv1
inputs) for their own model, QuadPrior (CVPR 2024) for its supervised baselines; 1 is unclear (SCUF, ICCV 2025, whose
supervised baselines are "trained on LOL") and 24 train and test on each dataset separately. Three further papers
train on LOL and test on VE-LOL, whose overlap with LOLv1 we did not verify: Retinex without priors (CVPR 2023): "train our model on the LOL training set and then evaluate it on the VE-LOL test set"; Diff-Retinex (ICCV 2023): LOL and VE-LOL-L; LMT-GP (ECCV 2024): "we train on the LOL dataset and test on the LOL, VE-LOL, ...".
Cross-version numbers also propagate: PASD's comparison table lists 28.86 dB for DiffLL on LOLv2-real, a result DiffLL
reports for a model whose training it describes on LOLv1 (section 2).

## 2. Earlier spot check: 34 arXiv papers

A convenience sample of widely cited and recent methods found by title search on arXiv (2020-2026), searched in the
arXiv PDFs.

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

**Count (spot check).** Of the 34 papers in the sample, 25 report results on (all or part of) the LOLv2-Real test set. Of these 25, 5 (20 %) evaluate
LOLv1-trained weights on it without removing the shared pairs: 4 for their own model (DiffLL, CFWD, Wave-Mamba,
LDENet) and 1 for its supervised baselines (QuadPrior); 1 (PyDiff) removes the overlap first, 2 are unclear and 17 do not
evaluate across the two datasets. Earlier, FLW-Net (Zhang et al. 2023, cited in the paper) also reports
LOLv1-trained results on the LOLv2 test set while noting that LOLv2 contains most of LOLv1.


## 3. Checkpoint selection in the 28 papers of the systematic survey

Survey for practice (i) (no checkpoint selection on the test set), done 2026-10-20. For each of the 28 papers of
section 1, the official repository (linked in the paper or on its project page, or found by name and checked against
the paper) was cloned at the commit given and its LOLv2-Real training configuration read: the data it validates on
and the checkpoint it keeps. As for the nine baselines (Table 6 of the paper), this describes the released
configuration, not necessarily how a published checkpoint was chosen. Machine-readable list:
`audit/prevalence_selection.json`.

| Venue | Method | Repository | Commit | Category | Kept checkpoint | Evidence (file:lines) |
|---|---|---|---|---|---|---|
| CVPR2023 | SMG | xiaogang00/SMG-LLIE | 5dba3df | validates on the test set | lowest validation loss | datasets/LOL_real.py:44-45 (Real_captured/Test when train=0); training/coach_LOL_real.py:517-521 (validation dataset train=0), 288-290 (best_model.pt at lowest validation loss) |
| CVPR2023 | SKF | langmanbusi/Semantic-Aware-Low-Light-Image-Enhancement | 3d67fa1 | validates on the test set | best validation PSNR | SNR_SKF/options/train/LOLv2_SKF.yml:42-43 (val: Real_captured/Test); SNR_SKF/train.py:387-391 (save best_psnr) |
| CVPR2025 | URWKV | FZU-N/URWKV | e51ddfa | validates on the test set | best validation PSNR | configs/LOL_v2_real.yaml:25 (VAL_DIR Real_captured/Test); tools/train.py:263-269 (model_bestPSNR.pth); test.sh:39 (tests model_bestPSNR) |
| CVPR2025 | ReDDiT | lgz-0713/ReDDiT | ba04649 | validates on the test set | best validation PSNR | data/LoL_dataset.py:94-99 (val split reads Real_captured/Test); train.py:334-340 (save at best PSNR) |
| ICCV2025 | GT-Mean Loss | jingxiLiao/GT-mean-loss | 1a09e2e | validates on the test set | best validation PSNR | Options/RetinexFormer_LOL_v2_real_GTmeanLoss.yml:46-47 (val: Real_captured/Test); basicsr/train.py:341-345 (save_best) |
| ECCV2024 | LDRM (ADF-LLIE) | redrock303/ADF-LLIE | 25e8439 | validates on the test set | best validation PSNR | LoLv2/stage1/config.py:8 (img_val_path Real_captured/Test); LoLv2/stage1/train.py:112, 216-218 (save parameter_best at best PSNR) |
| NeurIPS2024 | MambaLLIE | wengjiangwei/MambaLLIE | 9c77bb5 | validates on the test set | not stated (checkpoints every 1k iterations, validated every 1k) | options/train/LOLv2_real.yml:36-37 (val: Real_captured/Test), 87, 99; basicsr/train.py:194-196 |
| CVPR2025 | HVI-CIDNet | Fediory/HVI-CIDNet | eb43d7d | validates on the test set | best test PSNR with output x0.8 | baseline of the audit, Table 6 |
| ICCV2023 | Retinexformer | caiyuanhao1998/Retinexformer | 1e9a0ef | validates on the test set | best validation PSNR | baseline of the audit, Table 6 |
| NeurIPS2023 | GSAD | jinnh/GSAD | da56971 | validates on the test set | validation PSNR after GT-mean; not stated | baseline of the audit, Table 6 |
| ICCV2025 | CWNet | bywlzts/CWNet-Causal-Wavelet-Network | 5ec4d2d | unclear | saved at each new best validation PSNR or SSIM | options/train/LOL-v2-Real.yml:36-37 (validation paths left blank); train.py:315-334; README.md:17 (the paper's LOLv2-Real results came from LOLv1 training) |
| ICCV2023 | RQ-LLIE | LiuYunlong99/RQ-LLIE | d93e1ba | unclear | checkpoints every 100 iterations, best validation PSNR logged | options/train/LOLv2-Real/stage3.yml:37-38 (val: local folders LOL/stage1/Our_*_test), 81; train.py:283-289, 354 |
| ECCV2024 | GLARE | LowLevelAI/GLARE | e15884d | no validation | final checkpoint | baseline of the audit, Table 6 |
| CVPR2024 | Specularity Factorization (RSFNet) | sophont01/RSFNet | 1d85b29 | no validation | a checkpoint saved every epoch; which one is released is not stated | main_RRNet.py:34 (f_valFromTrain defaults to False); libs/FULL/datasets/datasets.py:22-23; libs/FULL/src/v8/trainer.py:108-111 |
| ICCV2023 | NeRCo | Ysz2022/NeRCo | 6b0e111 | no validation | latest checkpoint (unpaired training) | train.py:59-67 |
| CVPR2024 | QuadPrior | daooshee/QuadPrior | cbdf02f | not trained on LOL | -- | README.md:52 (trained solely on COCO) |
| ICCV2025 | SCUF (GEFU) | wangsen99/GEFU | 5d28e53 | not trained on LOL | -- | README.md:32 (unpaired EnlightenGAN images; tested on LSRW and LOLv2-Real) |
| NeurIPS2024 | P-IEANet | mRobotit/Pixel-level-No-reference-Image-Exposure-Assessment | cdcb4bb | not trained on LOL | -- | P-IEANet/train_wavelet.py (an exposure-assessment network trained on its own dataset) |
| CVPR2025 | DarkIR | cidautai/DarkIR | 0910291 | no training code | -- | testing and inference scripts only |
| NeurIPS2024 | ECMamba | LowlevelAI/ECMamba | 1b6dbcd | no training code | -- | test_lol.py, test_sice.py only |
| ICCV2025 | Event-based illumination estimation (RetinEV) | AHupuJR/RetinEV | 10fdcc6 | no training code | -- | README only |
| ICCV2025 | GM-MoE | Sameenok/gm-moe-lowlight-enhancement | -- | no code found | -- | repository linked in the paper not found (2026-10-20) |
| CVPR2023 | DAConv | -- | -- | no code found | -- | no code link in the paper; none found by name |
| ICCV2023 | IAGC | -- | -- | no code found | -- | no code link in the paper; none found by name |
| ICCV2025 | LFPV | -- | -- | no code found | -- | no code link in the paper; the one repository found by name is not the authors' code |
| ICCV2025 | BSCNet | -- | -- | no code found | -- | no code link in the paper; none found by name |
| ICCV2025 | PASD | -- | -- | no code found | -- | no code link in the paper; none found by name |
| NeurIPS2025 | Spike-RetinexFormer | -- | -- | no code found | -- | no code link in the paper; none found by name |

**Count.** 15 of the 28 papers release code that trains on LOL; 13 of these are supervised, and in 10 of the 13 the
LOLv2-Real training configuration validates on the LOLv2-Real test set (8 keep the best-scoring checkpoint, GSAD's
and MambaLLIE's configurations do not say which is kept); for 2 (CWNet, RQ-LLIE) the validation data cannot be
identified, and GLARE does not validate. Of the other 13 papers, 3 are not trained on LOL (zero-reference or unpaired
training on other data, or an exposure-assessment network), 3 release no training code and for 7 we found no code.
