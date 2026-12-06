# Learning EEG Representations of Reading Pace: Generalisation and Frozen Cross-Task Transfer

**Giuseppe Bonomo, Marco Siino, Pablo Arnau González, and Paolo Rosso**

This repository accompanies a study of reading-pace discrimination from EEG recorded during naturalistic sentence reading. It benchmarks ten neural architectures on held-out readers across five ZuCo task–release settings, tests sensitivity to timing and oculomotor information, and evaluates the original reading-trained score on five clinical EEG cohorts.

The clearest within-release result is on **ZuCo 2.0 task-specific reading (TSR)**. Across ten reader-disjoint holdouts, RatioWaveNet achieved **80.3% balanced accuracy (BA)** and **0.924 ROC AUC** on EEG, compared with **50.0% BA** and **0.496 AUC** on matched Gaussian inputs. Direct transfer between ZuCo releases remained weak. The clinical results describe exploratory case–control ranking using a frozen fast-class score.

## Data and reading-pace target

| Corpus | Task | Readers | Shared sentences | Retained EEG epochs |
|---|---|---:|---:|---:|
| ZuCo 1.0 | Sentiment reading (SR) | 12 | 195 | 2,340 |
| ZuCo 1.0 | Normal reading (NR) | 12 | 131 | 1,572 |
| ZuCo 1.0 | Task-specific reading (TSR) | 12 | 129 | 1,548 |
| ZuCo 2.0 | Normal reading (NR) | 18 | 47 | 846 |
| ZuCo 2.0 | Task-specific reading (TSR) | 18 | 71 | 1,278 |

The two releases contain different readers. Within each task and release, all readers share the same retained text. In TSR, readers search for a prespecified semantic relation.

For each reader, we calculate displayed words per minute (WPM) as `60 × total displayed words / total elapsed EEG epoch seconds`, with each epoch duration given by `(samples − 1) / 500`. The numerator includes skipped words. The denominator can include time spent searching for a relation. Because the displayed text is fixed within a setting, cumulative epoch duration determines the WPM ranking. Each split uses the **median WPM of its training readers** as the fast/slow threshold for both training and test readers.

The benchmark uses released sentence arrays with 105 retained HydroCel scalp channels at 500 Hz. The original acquisition used Cz reference and a 0.1–100 Hz acquisition band-pass. Both releases document EOG-based cleaning and ICA component rejection with MARA. Archived ZuCo 2.0 metadata flag EOG regression and MARA in all 126 TSR blocks. Residual ocular activity may remain. [ZuCo 1.0 data descriptor](https://doi.org/10.1038/sdata.2018.291) · [ZuCo 2.0 data descriptor](https://aclanthology.org/2020.lrec-1.18/)

## Experimental protocol

- **Windows and normalization.** Each sentence supplies `ceil(samples / 250)` evenly spaced 250-sample windows spanning the released epoch. Adjacent windows can overlap. Each window is filtered at 1–45 Hz with a forward–backward Butterworth filter. Channel standardization uses training-reader moments with equal weight across readers and across retained sentences within each reader.
- **Fitting and scoring.** Windows inherit their reader’s class. Weighted cross-entropy balances classes, readers within classes, and sentences within readers. Adam uses microbatches of up to 16 windows with gradient accumulation. At evaluation, fast-class probabilities are averaged within sentences and then across sentences to obtain one score per reader.
- **Reader-disjoint evaluation.** LOSO holds out one reader and pools the resulting decisions for BA. Ten repeated holdouts use 8 train/4 test readers in ZuCo 1.0 and 12 train/6 test readers in ZuCo 2.0. Holdout allocation is stratified by cohort WPM with seed 42. Accepted test splits contain both classes under the corresponding training-set median. BA and AUC are computed within each holdout before averaging.
- **Training schedules.** ZuCo 1.0 schedules are selected on compact two-window inputs or reused from archived compact fits. Repeated-holdout selection compares learning rates of `0.001` and `0.0003` in three inner reader folds using reader-level validation log loss. ZuCo 2.0 uses the modal learning rate and rounded median epoch count at that rate from the corresponding ZuCo 1.0 LOSO selections.
- **Gaussian control.** Gaussian waveforms replace recorded EEG while preserving epoch lengths, window positions, reader labels, and splits. Duration-dependent geometry therefore remains available through the sampling and aggregation process.
- **RatioWaveNet adaptation.** A fixed four-stage db4 rational dilated wavelet transform follows training-only standardization. The dilation factors are `3/2`, `5/3`, `7/4`, and `9/5`, with a detail threshold of 5.5. Each of three internal windows passes through attention followed by a temporal convolutional network. The three resulting logit vectors are averaged. [Implementation](models/ratiowavenet_rdwt.py) · [Original RatioWaveNet paper](https://doi.org/10.1016/j.array.2026.100961)

### Models and computational cost

Recorded EEG on ZuCo 2.0 TSR. Times are seconds per outer fit, reported as median [Q1, Q3]. They describe the recorded training schedules and exclude data preparation, hyperparameter selection, and held-out scoring. The benchmark logs cover 2,440 completed outer fits, 1,220 with EEG and 1,220 with Gaussian inputs.

| Manuscript name | Model ID | Trainable parameters | LOSO (s) | Holdout (s) |
|---|---|---:|---:|---:|
| EEGNet | `EEGNet` | 3,010 | 20.5 [7.2, 20.8] | 4.6 [4.5, 4.6] |
| EEG Conformer | `EEGConformer` | 566,226 | 22.5 [22.1, 25.9] | 15.6 [15.5, 16.0] |
| GCN-Flat | `EEGGCN` | 21,986 | 14.4 [14.1, 16.4] | 2.9 [2.9, 3.0] |
| GCN-Mean | `EEG_GCN` | 26,530 | 21.0 [20.1, 23.5] | 4.5 [4.5, 4.6] |
| GCN-Attn | `EEG_GCN_v2` | 1,443,854 | 4.7 [4.6, 5.3] | 3.3 [3.3, 3.4] |
| Adaptive GCN | `EEG_GCN_v3` | 1,173,723 | 142.9 [135.7, 162.6] | 50.2 [49.9, 51.0] |
| KAN-GCN | `EEG_GCN_v4` | 12,332,975 | 152.0 [140.2, 167.6] | 50.8 [48.8, 51.4] |
| BrainFormer | `BrainFormer` | 320,138 | 49.9 [47.7, 54.4] | 16.7 [16.6, 17.1] |
| TCFormer | `TCFormer` | 129,188 | 97.2 [94.6, 112.4] | 36.8 [35.9, 37.2] |
| RatioWaveNet | `RatioWaveNet_RDWT_ZuCo` | 78,006 | 43.7 [42.8, 48.5] | 30.6 [30.2, 31.6] |

## Reading benchmark

### Recorded EEG across ten repeated holdouts

Cells report mean **BA (%) / AUC**. The strongest setting is ZuCo 2.0 TSR. RatioWaveNet and TCFormer both reached 83.3% LOSO BA in that setting. The manuscript uses repeated-holdout AUC for reader ranking because each LOSO fold contains one held-out reader and a pooled LOSO AUC is sensitive to score shifts between checkpoints.

| Model | ZuCo 1.0 SR | ZuCo 1.0 NR | ZuCo 1.0 TSR | ZuCo 2.0 NR | ZuCo 2.0 TSR |
|---|---:|---:|---:|---:|---:|
| EEGNet | 56.7 / 0.533 | 57.5 / 0.542 | 43.3 / 0.275 | 46.7 / 0.467 | 61.3 / 0.713 |
| EEG Conformer | 49.2 / 0.533 | 53.3 / 0.600 | 53.3 / 0.567 | 45.0 / 0.567 | 66.3 / 0.811 |
| GCN-Flat | 37.5 / 0.375 | 45.8 / 0.475 | 39.2 / 0.367 | 48.3 / 0.578 | 53.3 / 0.511 |
| GCN-Mean | 36.7 / 0.367 | 38.3 / 0.442 | 50.8 / 0.517 | 58.3 / 0.689 | 53.0 / 0.569 |
| GCN-Attn | 44.2 / 0.483 | 45.0 / 0.383 | 47.5 / 0.358 | 48.3 / 0.500 | 48.3 / 0.580 |
| Adaptive GCN | 36.7 / 0.225 | 47.5 / 0.367 | 43.3 / 0.608 | 56.7 / 0.722 | 71.3 / 0.833 |
| KAN-GCN | 45.8 / 0.233 | 52.5 / 0.442 | 47.5 / 0.450 | 48.3 / 0.367 | 55.0 / 0.658 |
| BrainFormer | 53.3 / 0.533 | 50.8 / 0.650 | 45.8 / 0.592 | 46.7 / 0.567 | 74.7 / 0.878 |
| TCFormer | 40.8 / 0.408 | 56.7 / 0.550 | 41.7 / 0.458 | 36.7 / 0.511 | 80.3 / 0.891 |
| RatioWaveNet | 49.2 / 0.608 | 45.8 / 0.475 | 42.5 / 0.350 | 55.0 / 0.544 | **80.3 / 0.924** |

<details>
<summary>Complete LOSO and Gaussian-input results</summary>

**Recorded EEG LOSO BA (%)**

| Model | ZuCo 1.0 SR | ZuCo 1.0 NR | ZuCo 1.0 TSR | ZuCo 2.0 NR | ZuCo 2.0 TSR |
|---|---:|---:|---:|---:|---:|
| EEGNet | 33.3 | 66.7 | 8.3 | 61.1 | 55.6 |
| EEG Conformer | 50.0 | 66.7 | 41.7 | 44.4 | 55.6 |
| GCN-Flat | 25.0 | 50.0 | 41.7 | 61.1 | 44.4 |
| GCN-Mean | 25.0 | 41.7 | 41.7 | 55.6 | 66.7 |
| GCN-Attn | 33.3 | 58.3 | 25.0 | 50.0 | 61.1 |
| Adaptive GCN | 33.3 | 50.0 | 58.3 | 55.6 | 61.1 |
| KAN-GCN | 58.3 | 50.0 | 33.3 | 44.4 | 66.7 |
| BrainFormer | 50.0 | 58.3 | 41.7 | 55.6 | 66.7 |
| TCFormer | 50.0 | 50.0 | 16.7 | 50.0 | 83.3 |
| RatioWaveNet | 58.3 | 50.0 | 33.3 | 61.1 | 83.3 |

**Gaussian-input LOSO BA (%)**

| Model | ZuCo 1.0 SR | ZuCo 1.0 NR | ZuCo 1.0 TSR | ZuCo 2.0 NR | ZuCo 2.0 TSR |
|---|---:|---:|---:|---:|---:|
| EEGNet | 75.0 | 66.7 | 66.7 | 44.4 | 44.4 |
| EEG Conformer | 66.7 | 41.7 | 41.7 | 50.0 | 66.7 |
| GCN-Flat | 50.0 | 50.0 | 66.7 | 61.1 | 44.4 |
| GCN-Mean | 58.3 | 50.0 | 0.0 | 44.4 | 44.4 |
| GCN-Attn | 41.7 | 58.3 | 50.0 | 50.0 | 66.7 |
| Adaptive GCN | 33.3 | 50.0 | 50.0 | 50.0 | 38.9 |
| KAN-GCN | 58.3 | 41.7 | 66.7 | 44.4 | 50.0 |
| BrainFormer | 41.7 | 41.7 | 66.7 | 44.4 | 50.0 |
| TCFormer | 75.0 | 50.0 | 66.7 | 33.3 | 44.4 |
| RatioWaveNet | 41.7 | 58.3 | 50.0 | 66.7 | 27.8 |

**Gaussian-input repeated holdout BA (%) / AUC**

| Model | ZuCo 1.0 SR | ZuCo 1.0 NR | ZuCo 1.0 TSR | ZuCo 2.0 NR | ZuCo 2.0 TSR |
|---|---:|---:|---:|---:|---:|
| EEGNet | 50.0 / 0.558 | 52.5 / 0.458 | 50.0 / 0.442 | 50.0 / 0.344 | 50.0 / 0.467 |
| EEG Conformer | 50.0 / 0.625 | 50.0 / 0.675 | 50.0 / 0.425 | 48.3 / 0.467 | 51.7 / 0.549 |
| GCN-Flat | 47.5 / 0.592 | 52.5 / 0.583 | 52.5 / 0.658 | 55.0 / 0.678 | 51.7 / 0.487 |
| GCN-Mean | 50.0 / 0.592 | 50.0 / 0.617 | 50.0 / 0.475 | 50.0 / 0.578 | 50.0 / 0.789 |
| GCN-Attn | 50.0 / 0.483 | 50.0 / 0.475 | 50.0 / 0.483 | 50.0 / 0.622 | 50.0 / 0.707 |
| Adaptive GCN | 50.0 / 0.725 | 50.0 / 0.742 | 50.0 / 0.467 | 51.7 / 0.600 | 51.7 / 0.602 |
| KAN-GCN | 50.0 / 0.383 | 50.0 / 0.417 | 50.0 / 0.392 | 50.0 / 0.567 | 50.0 / 0.400 |
| BrainFormer | 50.0 / 0.858 | 50.0 / 0.475 | 50.0 / 0.483 | 50.0 / 0.667 | 50.0 / 0.911 |
| TCFormer | 50.0 / 0.725 | 52.5 / 0.592 | 50.0 / 0.575 | 48.3 / 0.389 | 57.3 / 0.667 |
| RatioWaveNet | 50.0 / 0.458 | 52.5 / 0.350 | 51.7 / 0.608 | 50.0 / 0.644 | 50.0 / 0.496 |

</details>

### Continuous scores and controls

In ZuCo 2.0 TSR, the reader-level Spearman correlations between EEG fast-class scores and observed WPM were **0.767 (LOSO) and 0.732 (holdout)** for RatioWaveNet and **0.723 and 0.695** for TCFormer. For holdout, available out-of-sample scores were first averaged within each reader. The corresponding Gaussian-input correlations were −0.141 and 0.129 for RatioWaveNet and −0.214 and −0.098 for TCFormer. These descriptive correlations measure ordering across readers.

- **Reader-label reassignment.** For RatioWaveNet, 1 of 200 reassigned statistics reached the observed AUC of 0.924 in the ten archived holdouts (nominal `p = 0.010`). A separate TCFormer test recomputed five splits per draw and found no reassigned BA at or above the observed 74.0% in 40 draws (nominal `p = 0.024`). These tests condition on the investigated architectures and setting. [Reassignment runner](audit/audit_paper_permutations.py) · [TCFormer permutation runner](exp1_permutation_test.py)
- **Window exposure.** A count-only diagnostic recovered all 72 reader–task LOSO labels. Refitting on 352 windows per reader across three draws and five shared ZuCo 2.0 TSR holdouts yielded mean BA of 72.9% for TCFormer and 78.4% for RatioWaveNet, compared with 74.0% and 77.3% using all windows on those five splits. Matching the count still allows sentence coverage and window position to vary. [Fixed-count runner](exp4_fixed_exposure.py)
- **Alternative reading target.** WPM and eye-tracking total-reading-time-per-word labels agreed for 10/12 readers in ZuCo 1.0 TSR and 16/18 in ZuCo 2.0 TSR, with complete agreement in the other three settings. Across ten architectures, refitting on the alternative labels changed mean BA on that endpoint from 37.5% to 45.8% in ZuCo 1.0 TSR and from 58.9% to 56.1% in ZuCo 2.0 TSR. [TSR refit runner](tests/train_zuco_tsr_trt.py)
- **Cross-release transfer.** Across both TSR directions and both architectures, target-median BA ranged from 45.8% to 50.0%, AUC from 0.451 to 0.488, and score–WPM Spearman correlation from −0.122 to 0.007. Applying the source WPM threshold instead yielded BA of 52.1%–55.8% and AUC of 0.506–0.600. Schedules were derived from ZuCo 1.0 in both directions. [Transfer runner](exp3_cross_dataset_transfer.py)

### Regional and frontopolar ablations

TCFormer and RatioWaveNet were refitted on the same five ZuCo 2.0 TSR holdouts. Input positions outside a mask were set to zero before estimating the training scaler, preserving the 105-channel tensor shape. The archived regional masks are reproduced by template coordinates of `y ≥ 30 mm` (anterior), `−30 < y < 30 mm` (middle), and `y ≤ −30 mm` (posterior). The ten frontopolar electrodes satisfy `y ≥ 75 mm` and `z ≤ 65 mm`.

Cells report mean **BA (%) / AUC**. Random-mask metrics are averaged within each split. The last column gives mask draws for TCFormer / RatioWaveNet.

| Mask | Channels kept | TCFormer | RatioWaveNet | Draws (TC/RW) |
|---|---:|---:|---:|---:|
| Full | 105 | 74.0 / 0.849 | 77.3 / 0.916 | 1/1 |
| Anterior only | 34 | 91.3 / 1.000 | 89.3 / 1.000 | 1/1 |
| Random keep | 34 | 68.7 / 0.812 | 70.7 / 0.871 | 3/1 |
| No anterior | 71 | 64.0 / 0.693 | 57.3 / 0.649 | 1/1 |
| Random drop | 71 | 75.8 / 0.841 | 77.3 / 0.893 | 3/1 |
| Middle only | 34 | 69.3 / 0.716 | 66.0 / 0.804 | 1/1 |
| No middle | 71 | 74.0 / 0.893 | 84.0 / 0.978 | 1/1 |
| Posterior only | 37 | 69.3 / 0.627 | 64.0 / 0.782 | 1/1 |
| No posterior | 68 | 82.7 / 0.938 | 91.3 / 0.978 | 1/1 |
| Frontopolar only | 10 | 89.3 / 1.000 | 86.0 / 1.000 | 1/1 |
| No frontopolar | 95 | 62.7 / 0.693 | 59.3 / 0.738 | 1/1 |
| Random drop | 95 | 69.6 / 0.827 | 76.2 / 0.921 | 3/3 |

Relative to the count-matched random exclusions, excluding the frontopolar subset reduced mean paired AUC by 0.133 for TCFormer and 0.184 for RatioWaveNet. The five holdouts reuse readers. The comparisons are descriptive and the frontopolar-only condition has no corresponding ten-channel random-retention control. [Regional ablation runner](exp2_channel_ablation.py)

### Eye-tracking-only control

The event analysis matches 1,278 reader–sentence pairs from ZuCo 2.0 TSR to the retained EEG epochs. Reader-level features summarise saccade amplitude and peak velocity, individual fixation duration, and relative pupil dynamics. Trial duration, cumulative fixation time, and event/sample counts are excluded. Imputation, zero-variance feature removal, scaling, and hyperparameter selection were performed within the training partitions. Both exposure conditions use the same five archived reader holdouts. [NEMAR ZuCo 2.0 release](https://nemar.org/dataset/nm000279)

| Exposure | Model | BA (%) mean ± SD | AUC mean ± SD |
|---|---|---:|---:|
| Full trial | Logistic regression (L2) | 81.3 ± 8.7 | 0.938 ± 0.091 |
| Full trial | RBF SVM | 72.7 ± 14.4 | 0.938 ± 0.091 |
| First second | Logistic regression (L2) | 62.7 ± 21.0 | 0.782 ± 0.112 |
| First second | RBF SVM | 62.7 ± 21.0 | 0.760 ± 0.095 |

Restricting observation to the first second reduced mean paired AUC by 0.156 and 0.178, respectively. The controls show that oculomotor behaviour carries information about reading pace. The relative ocular and cortical contributions to the EEG scores remain unresolved.

## Frozen cross-task transfer to clinical EEG

Clinical EEG is mapped from 10–20 electrode labels to approximate HydroCel locations, resampled to 500 Hz, and divided into nonoverlapping 250-sample windows within continuous recording spans. The source-fitted normalization, weights, and fast/slow head are frozen during clinical scoring. The participant score is the mean fast-class probability across the selected windows. The matched ADHD analyses and epilepsy refits use 120 windows per person. The epilepsy multiplier is 1.0.

| Clinical cohort | Cases / controls | AUC [95% CI] with the source-selected RatioWaveNet |
|---|---:|---:|
| ADHD | 61 / 60 | 0.517 [0.500, 0.542] |
| Epilepsy | 7 / 7 | 0.959 [0.816, 1.000] |
| Parkinson’s disease | 14 / 14 | 0.582 [0.357, 0.791] |
| Mild cognitive impairment | 11 / 16 | 0.295 [0.108, 0.511] |
| Schizophrenia | 14 / 14 | 0.520 [0.286, 0.740] |

**Historical screening.** The archived screen uses one ZuCo 2.0 TSR LOSO checkpoint per architecture, each holding out reader YAC. The available run records identify the checkpoint but do not document the rationale for choosing that fold. The screen selects the architecture with the highest target-cohort BA at the inherited threshold of 0.5 and evaluates it on the same clinical participants. The selected ADHD result was GCN-Mean at 70.2% BA and 0.767 AUC. The selected epilepsy result was RatioWaveNet at 78.6% BA and 0.959 AUC. [Epilepsy scoring script](tests/test_epilepsy_transfer.py) · [Other clinical cohorts](tests/test_genet_transfer.py)

**Source-selected architecture.** A retrospective reanalysis ranked the ten architectures by mean within-split EEG AUC across the ten ZuCo 2.0 TSR holdouts. RatioWaveNet ranked first at 0.924. Its existing YAC LOSO checkpoint, trained on the other 17 readers, was reused for all five cohorts. The participant-bootstrap intervals in the table are conditional on that checkpoint.

**Matched controls.** For ADHD, matched GCN-Mean refits under shared-average referencing reached mean AUCs of 0.687 and 0.677 for two seeds, compared with approximately 0.535 at initialization. Reassigning source WPM labels (17/200 and 19/200 null statistics reached the observed AUC) leaves the specific contribution of WPM supervision uncertain. For epilepsy, WPM and spectral-power supervision both yielded mean AUC 0.700 under shared-average referencing, and 0.684 and 0.894 under the recorded reference. The recorded-reference paired WPM-minus-power contrast was −0.210 (conditional 95% CI [−0.427, 0.011]). Scalar and channel-masking controls further show that amplitude and scalp/input choices matter when interpreting the frozen score. These experiments assess cross-task ranking in the observed cohorts. Clinical use would require independent validation and calibration. [ADHD matched controls](audit/audit_adhd_transfer_specificity.py) · [Reference and supervision controls](audit/audit_reference_transfer.py)

## Reproducibility

### Results available from the repository

The Git checkout includes selected prediction, evaluation, and split CSVs. The archived checkpoint binaries, original EEG recordings, prepared array caches, and supplementary run exports are stored separately. In a workspace with the study archives restored, the `reports/` directory contains the timing and score–WPM exports, eye-tracking alignment, frontopolar and regional RatioWaveNet results, and clinical audit tables.

| Benchmark output | Files in Git |
|---|---|
| ZuCo 1.0 reader profiles | [SR](runs/three_tasks_SR_v1/reader_profiles.csv), [NR](runs/three_tasks_NR_v1/reader_profiles.csv), [TSR](runs/three_tasks_TSR_v1/reader_profiles.csv) |
| ZuCo 2.0 reader profiles | [NR](runs/zuco2_whole_reading_v2/NR/reader_profiles.csv), [TSR](runs/zuco2_whole_reading_v2/TSR/reader_profiles.csv) |
| Nine-model LOSO predictions | [ZuCo 1.0](runs/whole_sentence_all_models_v1/subjects_PROGRESS.csv), [ZuCo 2.0](runs/zuco2_whole_reading_v2/subjects_PROGRESS.csv) |
| Nine-model repeated-holdout predictions | [ZuCo 1.0](runs/zuco1_random_subject_splits_v1/subjects_PROGRESS.csv), [ZuCo 2.0](runs/zuco2_random_subject_splits_v1/subjects_PROGRESS.csv) |
| RatioWaveNet across releases and protocols | [Predictions](runs/ratiowavenet_rdwt_zuco_v1/subjects_ALL.csv), [summary metrics](runs/ratiowavenet_rdwt_zuco_v1/summary_ALL.csv) |

### Running the code

Run commands from the repository root. The recorded training environment was Ubuntu 22.04.5, Python 3.12.9, PyTorch 2.8.0, CUDA 12.8, and an NVIDIA RTX 6000 Ada GPU. The runners also use NumPy, pandas, SciPy, scikit-learn, and model-specific packages such as PyWavelets for RatioWaveNet. Use the original environment and run artifacts for reproduction. Existing runs bind input and source hashes, so use a separate output directory for changed data or code.

```bash
# Display arguments without downloading data or fitting models.
python download_zuco2.py --help
python run_zuco2_random_subject_splits.py --help
python run_ratiowavenet_rdwt_zuco.py --help
```

| Task | Entry point | Inputs needed |
|---|---|---|
| Acquire ZuCo 2.0 | [`download_zuco2.py`](download_zuco2.py) | [ZuCo 2.0 OSF release](https://osf.io/2urht/) |
| ZuCo 1.0 whole-reading LOSO | [`run_whole_sentence_all_models.py`](run_whole_sentence_all_models.py) | Original `run_whole_sentence_pilot.py` from the experiment environment, archived pilot and compact-run inputs, verified montage |
| ZuCo 1.0 repeated holdout | [`run_zuco1_random_subject_splits.py`](run_zuco1_random_subject_splits.py) | Compact and whole-reading archives, completed LOSO summary, verified montage |
| ZuCo 2.0 whole-reading LOSO and preparation | [`run_zuco2_whole_reading.py`](run_zuco2_whole_reading.py) | Original sentence MATLAB files and preprocessing metadata, ZuCo 1.0 reference selections, verified montage |
| ZuCo 2.0 repeated holdout | [`run_zuco2_random_subject_splits.py`](run_zuco2_random_subject_splits.py) | Complete ZuCo 2.0 whole-reading input archive |
| RatioWaveNet benchmark | [`run_ratiowavenet_rdwt_zuco.py`](run_ratiowavenet_rdwt_zuco.py) | Both releases’ prepared inputs and archived source selections |
| Acquire clinical cohorts | [`download_genet_datasets.py`](download_genet_datasets.py), [`download_epilepsy_dataset.py`](download_epilepsy_dataset.py) | Original public releases or configured mirrors |

[ZuCo 1.0 OSF release](https://osf.io/q3zws/) · [HydroCel retained-channel map](metadata/ZuCo2_channels_HydroCel129_template.csv) · [ADHD release](https://doi.org/10.21227/rzfh-zn36) · [Epilepsy release](https://doi.org/10.17632/6hx2smc7nw.1) · [GENet study](https://doi.org/10.1109/TCDS.2024.3386364) · [Schizophrenia release](https://doi.org/10.18150/repod.0107441)

## Scope and citation

Repeated splits reuse the same readers and clinical refits reuse the same target participants. Window count is linked to the pace target, and scalp and eye-tracking controls leave signal origin unresolved. Cross-release transfer is weak, and the same clinical endpoint can rank differently under different supervision and referencing settings. These dependencies matter when interpreting any individual benchmark or transfer score.

If you use this work, cite the manuscript by Bonomo, Siino, Arnau González, and Rosso, *Learning EEG Representations of Reading Pace: Generalisation and Frozen Cross-Task Transfer*, and the original releases of the datasets you use.
