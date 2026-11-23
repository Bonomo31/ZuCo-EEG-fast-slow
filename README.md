# ZuCo EEG: reading-speed classification

Code, experiment CSVs and results for predicting a **relative slow/fast reader profile from EEG** on ZuCo 1.0 and ZuCo 2.0.

**Main finding:** performance depends on the dataset and reading condition. On ZuCo 2.0 TSR, TCFormer and the adapted RatioWaveNet + RDWT each achieve **83.3% LOSO balanced accuracy** and **80.3% mean balanced accuracy under repeated subject holdout**. Comparable performance does not reproduce consistently on ZuCo 1.0. The evidence is exploratory: it does not establish a universal EEG biomarker, causality, or particular cortical activations.

Repository: https://github.com/Bonomo31/ZuCo-EEG-fast-slow

This README is the manuscript-facing entry point. All result tables, method descriptions, timing summaries and copyable LaTeX tables are included **here**. Linked CSVs are the original numerical sources, not additional derived summaries required to understand this document.

## Evidence and how to read the results

The current checkout contains **5,113 CSV files across nine run directories**. The main whole-reading comparison comprises **200 completed configurations**: ten models × five dataset/task combinations × two signal sources × two evaluation schemes. The earlier nine-model/two-window ZuCo 1.0 experiment is reported separately below.

For the main tables, balanced accuracy and AUC were recomputed from **6,240 held-out participant prediction records** and matched the uploaded summaries. These are repeated evaluations, not 6,240 independent participants. Checks also confirmed training/test participant separation, training-cohort median WPM thresholds, label consistency and the ten-split coverage. This is a CSV consistency audit, **not a rerun of the EEG experiments or proof that all confounds are absent**.

| Results | Primary CSV | Prediction CSV |
|---|---|---|
| Nine-model ZuCo 1.0 LOSO | [comparison_COMPLETE_MODELS.csv](runs/whole_sentence_all_models_v1/comparison_COMPLETE_MODELS.csv) | [subjects_PROGRESS.csv](runs/whole_sentence_all_models_v1/subjects_PROGRESS.csv) |
| Nine-model ZuCo 1.0 holdout | [summary_PROGRESS.csv](runs/zuco1_random_subject_splits_v1/summary_PROGRESS.csv) | [subjects_PROGRESS.csv](runs/zuco1_random_subject_splits_v1/subjects_PROGRESS.csv) |
| Nine-model ZuCo 2.0 LOSO | [metrics_COMPLETE_MODELS.csv](runs/zuco2_whole_reading_v2/metrics_COMPLETE_MODELS.csv) | [subjects_PROGRESS.csv](runs/zuco2_whole_reading_v2/subjects_PROGRESS.csv) |
| Nine-model ZuCo 2.0 holdout | [summary_PROGRESS.csv](runs/zuco2_random_subject_splits_v1/summary_PROGRESS.csv) | [subjects_PROGRESS.csv](runs/zuco2_random_subject_splits_v1/subjects_PROGRESS.csv) |
| RatioWaveNet + RDWT, all four combinations | [summary_ALL.csv](runs/ratiowavenet_rdwt_zuco_v1/summary_ALL.csv) | [subjects_ALL.csv](runs/ratiowavenet_rdwt_zuco_v1/subjects_ALL.csv) |

- `PROGRESS` is a filename convention: the uploaded summaries checked here are complete.
- **Balanced accuracy (BA)** is reported as a percentage below; its chance reference is 50%. It is not interchangeable with ordinary accuracy for imbalanced labels.
- LOSO BA/AUC are computed from one held-out prediction per participant. Holdout BA/AUC are **means of metrics computed separately in ten splits**.
- Main holdout tables use each split's training-median labels. The separate `reference_LOSO` diagnostics must not silently replace them.
- AUC is shown in 0–1 units. Descriptive SD across overlapping splits is not a confidence interval from independent cohorts.
- `noise` means synthetic Gaussian signals **replacing** EEG, not EEG with added noise. Both sources are retained, including unfavorable results.
- An AUC of 1.000 is not 100% classification accuracy at the prespecified probability threshold of 0.5. Do not choose a new threshold from these test results.
- Stored CSVs provide further accuracy, F1, kappa, entropy and per-split fields where recorded; unrecorded metrics should not be invented.

## Main results: whole-reading physical windows

Each table contains all ten architectures. Tables are descriptive; no bold ranking or significance claim is implied.

### ZuCo 1.0 — LOSO

**Balanced accuracy (%)**

| Model | SR EEG | SR noise | NR EEG | NR noise | TSR EEG | TSR noise |
|---|---:|---:|---:|---:|---:|---:|
| EEGNet | 33.3 | 75.0 | 66.7 | 66.7 | 8.3 | 66.7 |
| EEGConformer | 50.0 | 66.7 | 66.7 | 41.7 | 41.7 | 41.7 |
| EEGGCN | 25.0 | 50.0 | 50.0 | 50.0 | 41.7 | 66.7 |
| EEG_GCN | 25.0 | 58.3 | 41.7 | 50.0 | 41.7 | 0.0 |
| EEG_GCN_v2 | 33.3 | 41.7 | 58.3 | 58.3 | 25.0 | 50.0 |
| EEG_GCN_v3 | 33.3 | 33.3 | 50.0 | 50.0 | 58.3 | 50.0 |
| EEG_GCN_v4 | 58.3 | 58.3 | 50.0 | 41.7 | 33.3 | 66.7 |
| BrainFormer | 50.0 | 41.7 | 58.3 | 41.7 | 41.7 | 66.7 |
| TCFormer | 50.0 | 75.0 | 50.0 | 50.0 | 16.7 | 66.7 |
| RatioWaveNet + RDWT | 58.3 | 41.7 | 50.0 | 58.3 | 33.3 | 50.0 |

<details>
<summary>AUC for the same configurations</summary>

| Model | SR EEG | SR noise | NR EEG | NR noise | TSR EEG | TSR noise |
|---|---:|---:|---:|---:|---:|---:|
| EEGNet | 0.278 | 0.778 | 0.889 | 0.694 | 0.056 | 0.528 |
| EEGConformer | 0.472 | 0.639 | 0.833 | 0.333 | 0.500 | 0.361 |
| EEGGCN | 0.194 | 0.417 | 0.389 | 0.500 | 0.333 | 0.611 |
| EEG_GCN | 0.333 | 0.417 | 0.472 | 0.528 | 0.417 | 0.000 |
| EEG_GCN_v2 | 0.333 | 0.500 | 0.556 | 0.583 | 0.167 | 0.500 |
| EEG_GCN_v3 | 0.278 | 0.222 | 0.361 | 0.528 | 0.722 | 0.417 |
| EEG_GCN_v4 | 0.417 | 0.333 | 0.583 | 0.333 | 0.222 | 0.611 |
| BrainFormer | 0.667 | 0.583 | 0.694 | 0.444 | 0.389 | 0.639 |
| TCFormer | 0.528 | 0.806 | 0.694 | 0.528 | 0.194 | 0.639 |
| RatioWaveNet + RDWT | 0.556 | 0.556 | 0.611 | 0.583 | 0.250 | 0.639 |

</details>

<details>
<summary>Copy this balanced-accuracy table to LaTeX</summary>

```latex
\begin{table*}[t]
\centering
\caption{ZuCo 1.0: LOSO balanced accuracy (\%). Whole-reading physical 0.5-s windows; noise replaces EEG. Results are descriptive.}
\label{tab:zuco1_loso_whole}
\small
\begin{tabular}{lrrrrrr}
\hline
 & \multicolumn{2}{c}{SR} & \multicolumn{2}{c}{NR} & \multicolumn{2}{c}{TSR} \\
Model & EEG & Noise & EEG & Noise & EEG & Noise \\
\hline
EEGNet & 33.3 & 75.0 & 66.7 & 66.7 & 8.3 & 66.7 \\
EEGConformer & 50.0 & 66.7 & 66.7 & 41.7 & 41.7 & 41.7 \\
EEGGCN & 25.0 & 50.0 & 50.0 & 50.0 & 41.7 & 66.7 \\
EEG\_GCN & 25.0 & 58.3 & 41.7 & 50.0 & 41.7 & 0.0 \\
EEG\_GCN\_v2 & 33.3 & 41.7 & 58.3 & 58.3 & 25.0 & 50.0 \\
EEG\_GCN\_v3 & 33.3 & 33.3 & 50.0 & 50.0 & 58.3 & 50.0 \\
EEG\_GCN\_v4 & 58.3 & 58.3 & 50.0 & 41.7 & 33.3 & 66.7 \\
BrainFormer & 50.0 & 41.7 & 58.3 & 41.7 & 41.7 & 66.7 \\
TCFormer & 50.0 & 75.0 & 50.0 & 50.0 & 16.7 & 66.7 \\
RatioWaveNet + RDWT & 58.3 & 41.7 & 50.0 & 58.3 & 33.3 & 50.0 \\
\hline
\end{tabular}
\end{table*}
```

</details>

### ZuCo 1.0 — repeated subject holdout

**Balanced accuracy (%)**

| Model | SR EEG | SR noise | NR EEG | NR noise | TSR EEG | TSR noise |
|---|---:|---:|---:|---:|---:|---:|
| EEGNet | 56.7 | 50.0 | 57.5 | 52.5 | 43.3 | 50.0 |
| EEGConformer | 49.2 | 50.0 | 53.3 | 50.0 | 53.3 | 50.0 |
| EEGGCN | 37.5 | 47.5 | 45.8 | 52.5 | 39.2 | 52.5 |
| EEG_GCN | 36.7 | 50.0 | 38.3 | 50.0 | 50.8 | 50.0 |
| EEG_GCN_v2 | 44.2 | 50.0 | 45.0 | 50.0 | 47.5 | 50.0 |
| EEG_GCN_v3 | 36.7 | 50.0 | 47.5 | 50.0 | 43.3 | 50.0 |
| EEG_GCN_v4 | 45.8 | 50.0 | 52.5 | 50.0 | 47.5 | 50.0 |
| BrainFormer | 53.3 | 50.0 | 50.8 | 50.0 | 45.8 | 50.0 |
| TCFormer | 40.8 | 50.0 | 56.7 | 52.5 | 41.7 | 50.0 |
| RatioWaveNet + RDWT | 49.2 | 50.0 | 45.8 | 52.5 | 42.5 | 51.7 |

<details>
<summary>AUC for the same configurations</summary>

| Model | SR EEG | SR noise | NR EEG | NR noise | TSR EEG | TSR noise |
|---|---:|---:|---:|---:|---:|---:|
| EEGNet | 0.533 | 0.558 | 0.542 | 0.458 | 0.275 | 0.442 |
| EEGConformer | 0.533 | 0.625 | 0.600 | 0.675 | 0.567 | 0.425 |
| EEGGCN | 0.375 | 0.592 | 0.475 | 0.583 | 0.367 | 0.658 |
| EEG_GCN | 0.367 | 0.592 | 0.442 | 0.617 | 0.517 | 0.475 |
| EEG_GCN_v2 | 0.483 | 0.483 | 0.383 | 0.475 | 0.358 | 0.483 |
| EEG_GCN_v3 | 0.225 | 0.725 | 0.367 | 0.742 | 0.608 | 0.467 |
| EEG_GCN_v4 | 0.233 | 0.383 | 0.442 | 0.417 | 0.450 | 0.392 |
| BrainFormer | 0.533 | 0.858 | 0.650 | 0.475 | 0.592 | 0.483 |
| TCFormer | 0.408 | 0.725 | 0.550 | 0.592 | 0.458 | 0.575 |
| RatioWaveNet + RDWT | 0.608 | 0.458 | 0.475 | 0.350 | 0.350 | 0.608 |

</details>

<details>
<summary>Copy this balanced-accuracy table to LaTeX</summary>

```latex
\begin{table*}[t]
\centering
\caption{ZuCo 1.0: mean balanced accuracy over ten subject-disjoint holdout splits (\%). Whole-reading physical 0.5-s windows; noise replaces EEG. Results are descriptive.}
\label{tab:zuco1_random_whole}
\small
\begin{tabular}{lrrrrrr}
\hline
 & \multicolumn{2}{c}{SR} & \multicolumn{2}{c}{NR} & \multicolumn{2}{c}{TSR} \\
Model & EEG & Noise & EEG & Noise & EEG & Noise \\
\hline
EEGNet & 56.7 & 50.0 & 57.5 & 52.5 & 43.3 & 50.0 \\
EEGConformer & 49.2 & 50.0 & 53.3 & 50.0 & 53.3 & 50.0 \\
EEGGCN & 37.5 & 47.5 & 45.8 & 52.5 & 39.2 & 52.5 \\
EEG\_GCN & 36.7 & 50.0 & 38.3 & 50.0 & 50.8 & 50.0 \\
EEG\_GCN\_v2 & 44.2 & 50.0 & 45.0 & 50.0 & 47.5 & 50.0 \\
EEG\_GCN\_v3 & 36.7 & 50.0 & 47.5 & 50.0 & 43.3 & 50.0 \\
EEG\_GCN\_v4 & 45.8 & 50.0 & 52.5 & 50.0 & 47.5 & 50.0 \\
BrainFormer & 53.3 & 50.0 & 50.8 & 50.0 & 45.8 & 50.0 \\
TCFormer & 40.8 & 50.0 & 56.7 & 52.5 & 41.7 & 50.0 \\
RatioWaveNet + RDWT & 49.2 & 50.0 & 45.8 & 52.5 & 42.5 & 51.7 \\
\hline
\end{tabular}
\end{table*}
```

</details>

### ZuCo 2.0 — LOSO

**Balanced accuracy (%)**

| Model | NR EEG | NR noise | TSR EEG | TSR noise |
|---|---:|---:|---:|---:|
| EEGNet | 61.1 | 44.4 | 55.6 | 44.4 |
| EEGConformer | 44.4 | 50.0 | 55.6 | 66.7 |
| EEGGCN | 61.1 | 61.1 | 44.4 | 44.4 |
| EEG_GCN | 55.6 | 44.4 | 66.7 | 44.4 |
| EEG_GCN_v2 | 50.0 | 50.0 | 61.1 | 66.7 |
| EEG_GCN_v3 | 55.6 | 50.0 | 61.1 | 38.9 |
| EEG_GCN_v4 | 44.4 | 44.4 | 66.7 | 50.0 |
| BrainFormer | 55.6 | 44.4 | 66.7 | 50.0 |
| TCFormer | 50.0 | 33.3 | 83.3 | 44.4 |
| RatioWaveNet + RDWT | 61.1 | 66.7 | 83.3 | 27.8 |

<details>
<summary>AUC for the same configurations</summary>

| Model | NR EEG | NR noise | TSR EEG | TSR noise |
|---|---:|---:|---:|---:|
| EEGNet | 0.593 | 0.444 | 0.580 | 0.420 |
| EEGConformer | 0.506 | 0.469 | 0.704 | 0.654 |
| EEGGCN | 0.580 | 0.691 | 0.580 | 0.358 |
| EEG_GCN | 0.543 | 0.296 | 0.654 | 0.432 |
| EEG_GCN_v2 | 0.519 | 0.432 | 0.494 | 0.617 |
| EEG_GCN_v3 | 0.679 | 0.617 | 0.802 | 0.457 |
| EEG_GCN_v4 | 0.506 | 0.543 | 0.642 | 0.469 |
| BrainFormer | 0.630 | 0.222 | 0.741 | 0.432 |
| TCFormer | 0.519 | 0.321 | 0.926 | 0.420 |
| RatioWaveNet + RDWT | 0.543 | 0.667 | 1.000 | 0.321 |

</details>

<details>
<summary>Copy this balanced-accuracy table to LaTeX</summary>

```latex
\begin{table*}[t]
\centering
\caption{ZuCo 2.0: LOSO balanced accuracy (\%). Whole-reading physical 0.5-s windows; noise replaces EEG. Results are descriptive.}
\label{tab:zuco2_loso_whole}
\small
\begin{tabular}{lrrrr}
\hline
 & \multicolumn{2}{c}{NR} & \multicolumn{2}{c}{TSR} \\
Model & EEG & Noise & EEG & Noise \\
\hline
EEGNet & 61.1 & 44.4 & 55.6 & 44.4 \\
EEGConformer & 44.4 & 50.0 & 55.6 & 66.7 \\
EEGGCN & 61.1 & 61.1 & 44.4 & 44.4 \\
EEG\_GCN & 55.6 & 44.4 & 66.7 & 44.4 \\
EEG\_GCN\_v2 & 50.0 & 50.0 & 61.1 & 66.7 \\
EEG\_GCN\_v3 & 55.6 & 50.0 & 61.1 & 38.9 \\
EEG\_GCN\_v4 & 44.4 & 44.4 & 66.7 & 50.0 \\
BrainFormer & 55.6 & 44.4 & 66.7 & 50.0 \\
TCFormer & 50.0 & 33.3 & 83.3 & 44.4 \\
RatioWaveNet + RDWT & 61.1 & 66.7 & 83.3 & 27.8 \\
\hline
\end{tabular}
\end{table*}
```

</details>

### ZuCo 2.0 — repeated subject holdout

**Balanced accuracy (%)**

| Model | NR EEG | NR noise | TSR EEG | TSR noise |
|---|---:|---:|---:|---:|
| EEGNet | 46.7 | 50.0 | 61.3 | 50.0 |
| EEGConformer | 45.0 | 48.3 | 66.3 | 51.7 |
| EEGGCN | 48.3 | 55.0 | 53.3 | 51.7 |
| EEG_GCN | 58.3 | 50.0 | 53.0 | 50.0 |
| EEG_GCN_v2 | 48.3 | 50.0 | 48.3 | 50.0 |
| EEG_GCN_v3 | 56.7 | 51.7 | 71.3 | 51.7 |
| EEG_GCN_v4 | 48.3 | 50.0 | 55.0 | 50.0 |
| BrainFormer | 46.7 | 50.0 | 74.7 | 50.0 |
| TCFormer | 36.7 | 48.3 | 80.3 | 57.3 |
| RatioWaveNet + RDWT | 55.0 | 50.0 | 80.3 | 50.0 |

<details>
<summary>AUC for the same configurations</summary>

| Model | NR EEG | NR noise | TSR EEG | TSR noise |
|---|---:|---:|---:|---:|
| EEGNet | 0.467 | 0.344 | 0.713 | 0.467 |
| EEGConformer | 0.567 | 0.467 | 0.811 | 0.549 |
| EEGGCN | 0.578 | 0.678 | 0.511 | 0.487 |
| EEG_GCN | 0.689 | 0.578 | 0.569 | 0.789 |
| EEG_GCN_v2 | 0.500 | 0.622 | 0.580 | 0.707 |
| EEG_GCN_v3 | 0.722 | 0.600 | 0.833 | 0.602 |
| EEG_GCN_v4 | 0.367 | 0.567 | 0.658 | 0.400 |
| BrainFormer | 0.567 | 0.667 | 0.878 | 0.911 |
| TCFormer | 0.511 | 0.389 | 0.891 | 0.667 |
| RatioWaveNet + RDWT | 0.544 | 0.644 | 0.924 | 0.496 |

</details>

<details>
<summary>Copy this balanced-accuracy table to LaTeX</summary>

```latex
\begin{table*}[t]
\centering
\caption{ZuCo 2.0: mean balanced accuracy over ten subject-disjoint holdout splits (\%). Whole-reading physical 0.5-s windows; noise replaces EEG. Results are descriptive.}
\label{tab:zuco2_random_whole}
\small
\begin{tabular}{lrrrr}
\hline
 & \multicolumn{2}{c}{NR} & \multicolumn{2}{c}{TSR} \\
Model & EEG & Noise & EEG & Noise \\
\hline
EEGNet & 46.7 & 50.0 & 61.3 & 50.0 \\
EEGConformer & 45.0 & 48.3 & 66.3 & 51.7 \\
EEGGCN & 48.3 & 55.0 & 53.3 & 51.7 \\
EEG\_GCN & 58.3 & 50.0 & 53.0 & 50.0 \\
EEG\_GCN\_v2 & 48.3 & 50.0 & 48.3 & 50.0 \\
EEG\_GCN\_v3 & 56.7 & 51.7 & 71.3 & 51.7 \\
EEG\_GCN\_v4 & 48.3 & 50.0 & 55.0 & 50.0 \\
BrainFormer & 46.7 & 50.0 & 74.7 & 50.0 \\
TCFormer & 36.7 & 48.3 & 80.3 & 57.3 \\
RatioWaveNet + RDWT & 55.0 & 50.0 & 80.3 & 50.0 \\
\hline
\end{tabular}
\end{table*}
```

</details>

### Interpretation

On ZuCo 2.0 TSR, RatioWaveNet + RDWT has LOSO AUC **1.000** and mean holdout AUC **0.924**; TCFormer has **0.926** and **0.891**, respectively. Their BA values tie at the reported precision. This does not establish a statistically significant advantage for either model. RatioWaveNet was added after inspecting earlier results, so its comparison is an exploratory extension.

NR generally provides weaker discrimination, and the promising TSR result does not reproduce consistently in ZuCo 1.0. High AUCs in some synthetic controls require investigation even when their BA is near 50%. The appropriate claim is **condition-dependent predictive evidence**, not that a general EEG–reading-speed relationship has been proved or disproved.

## Datasets and retained cohorts

The source corpora combine EEG and eye-tracking during self-paced **silent reading**, not speech production or acoustic recording.

- **ZuCo 1.0:** 12 participants; sentiment-related normal reading of movie reviews (SR), normal reading of Wikipedia text for comprehension (NR), and task-specific semantic-relation detection (TSR). Original sentence counts: 400, 300 and 407, respectively.
- **ZuCo 2.0:** 18 participants; NR and TSR, with original sentence counts of 349 and 390.
- ZuCo 1.0 NR/TSR were collected in separate sessions; ZuCo 2.0 alternates conditions within the same session. This matters for task/session confounding, but does not by itself explain better within-task reader classification.
- Original corpus counts are distinct from the common valid text sets actually retained for this benchmark:

| Dataset | Task | Participants | Common texts used | Median WPM | WPM range |
|---|---|---:|---:|---:|---:|
| ZuCo 1.0 | SR | 12 | 195 | 203.9 | 126.5–267.1 |
| ZuCo 1.0 | NR | 12 | 131 | 200.6 | 115.7–310.5 |
| ZuCo 1.0 | TSR | 12 | 129 | 304.5 | 144.1–434.6 |
| ZuCo 2.0 | NR | 18 | 47 | 230.8 | 160.1–413.1 |
| ZuCo 2.0 | TSR | 18 | 71 | 282.3 | 136.9–550.5 |

Source: [retained reading summary](reports/article_times_20261123T173852743326Z/reading_summary.csv). The cohort median here is descriptive; the classifier threshold is recomputed from the training participants in each division. Retained subsets, not the complete original corpus, determine these WPM values. Exclusions and duplicate handling are governed by the preparation code and original manifests.

Official sources: [ZuCo 1.0 paper](https://doi.org/10.1038/sdata.2018.291), [ZuCo 1.0 data](https://osf.io/q3zws/), [ZuCo 2.0 paper](https://aclanthology.org/2020.lrec-1.18/), [ZuCo 2.0 data](https://osf.io/2urht/).

## Prediction target

For each participant and task:

```text
WPM = 60 × sum of words / sum of retained reading-interval durations in seconds
fast (1): WPM >= median WPM of training participants
slow (0): WPM < median WPM of training participants

EEG windows → class probabilities → sentence means → participant mean → binary label
```

The target is a reader profile over multiple texts. It is not an independent speed label for each window/sentence, a diagnosis, or a comprehension score. Duration, word counts, WPM and eye-tracking features are used to construct/verify the reference target, not as explicit classifier inputs. Near-median participants may change label when the training cohort changes.

## EEG representation and training protocol

### Whole-reading representation

- 105 EEG channels, 500 Hz sampling, 1–45 Hz filtering.
- Each retained sentence interval is covered by **physical 0.5-second windows (250 samples)**. Starts are distributed across the interval and windows may overlap. No time warping or interpolation to equalize sentence duration is performed.
- The network processes each window separately. Probabilities are averaged within sentence and then equally across sentences for the reader. Temporal order between windows is not explicitly modeled.
- Channel normalization is estimated from training participants only.
- The outer training loss balances classes, readers and sentences. All whole-reading windows are visited; gradient accumulation matches the update count of the two-window engine.
- Fixed window size and equal averaging reduce direct reliance on recording length but **do not guarantee removal of indirect duration or recording-quality cues**.

### Evaluation schemes

| Scheme | ZuCo 1.0 | ZuCo 2.0 |
|---|---|---|
| LOSO | 11 training / 1 test; 12 outer fits per configuration | 17 training / 1 test; 18 outer fits |
| Repeated subject holdout | 8 training / 4 test; 10 splits | 12 training / 6 test; 10 splits |
| Unique participants appearing in random tests | 11 of 12 per task | 18 of 18 per task |
| Repeated test observations per random configuration | 40 | 60 |

Split generation uses seed 42; training uses reproducible fold-specific seeds. The same participant divisions are used across architectures and signal sources. Repeated holdout evaluates different training compositions and smaller training cohorts than LOSO; differences cannot be attributed solely to the split label.

These are tests on **unseen participants reading the selected known texts**. Unseen-text generalization is not established. LOSO and random holdout reuse the same cohort and are not independent replications. Each dataset is trained separately: comparing their scores is not transfer of trained weights between datasets.

### Hyperparameter selection

- Adam, batch size 16.
- **ZuCo 1.0:** three inner participant folds; LR candidates 0.001 and 0.0003; maximum 100 epochs; patience 15; minimum validation-loss improvement 0.0001.
- The inner representation is the original **two physical windows per sentence**; outer refitting/testing uses the whole-reading representation. LR is selected using mean participant validation loss and refit epochs from the median best inner-fold epochs.
- Nine-model whole-reading LOSO reuses the corresponding earlier EEG inner selections; holdout repeats selection inside its outer training cohort. The added RatioWaveNet runner performs its own ZuCo 1.0 inner selections.
- **ZuCo 2.0:** per-model/task LR is the mode of ZuCo 1.0 EEG LOSO selections (tie: smaller LR); epochs are the rounded median among folds selecting that LR. Parameters are then fixed, without choosing them using ZuCo 2.0 test scores.
- EEG-selected parameters are reused for matched noise fits. There is no single best LR/epoch count shared by every architecture and task.

### Synthetic negative control

Gaussian random signals replace EEG while matching original dimensions, flat-channel mask and window grouping. The same processing/evaluation is applied, including RDWT for the RDWT configuration. Control performance helps reveal pipeline/structural effects but does not prove the absence of all confounds.

### RatioWaveNet + RDWT

The implementation is in [models/ratiowavenet_rdwt.py](models/ratiowavenet_rdwt.py), adapted from [Bonomo31/RatioWaveNet](https://github.com/Bonomo31/RatioWaveNet).

RDWT uses db4, four levels, rational filter factors 3/2, 5/3, 7/4 and 9/5, hard threshold 5.5, and approximation-plus-detail reconstruction. It is fixed and applied after training-only channel scaling to every physical window, including noise windows. Filter resampling does not rescale the EEG time axis. No additional transformed disk cache is required.

The PyTorch CNN/attention/TCN adaptation has **three internal sliding branches instead of five**: the original pool8/pool7 reduces 250 samples to four tokens. It uses the common benchmark Adam/cross-entropy training without the original Keras L2 penalties/max-norm constraints. This is **not an exact reproduction of the motor-imagery experiment**. A matched no-RDWT ablation would be required to isolate RDWT's contribution.

## Earlier two-window benchmark: separate supporting comparison

The earlier ZuCo 1.0 benchmark uses two physical 0.5-second windows per sentence. It is distinct from covering the whole reading interval. These nine-model results must not be substituted into the main whole-reading tables.

<details>
<summary>ZuCo 1.0 two-window LOSO balanced accuracy (%) — nine original models</summary>

| Model | SR EEG | SR noise | NR EEG | NR noise | TSR EEG | TSR noise |
|---|---:|---:|---:|---:|---:|---:|
| EEGNet | 50.0 | 58.3 | 66.7 | 50.0 | 41.7 | 66.7 |
| EEGConformer | 66.7 | 41.7 | 41.7 | 41.7 | 50.0 | 66.7 |
| EEGGCN | 25.0 | 58.3 | 25.0 | 50.0 | 58.3 | 58.3 |
| EEG_GCN | 33.3 | 58.3 | 50.0 | 41.7 | 33.3 | 66.7 |
| EEG_GCN_v2 | 41.7 | 58.3 | 58.3 | 66.7 | 41.7 | 41.7 |
| EEG_GCN_v3 | 33.3 | 58.3 | 50.0 | 25.0 | 66.7 | 58.3 |
| EEG_GCN_v4 | 83.3 | 50.0 | 58.3 | 50.0 | 50.0 | 41.7 |
| BrainFormer | 50.0 | 58.3 | 58.3 | 41.7 | 33.3 | 58.3 |
| TCFormer | 50.0 | 66.7 | 41.7 | 25.0 | 16.7 | 50.0 |

Sources: per-model `metrics_COMPLETE.csv` and `predictions_COMPLETE.csv` in [SR](runs/three_tasks_SR_v1/), [NR](runs/three_tasks_NR_v1/) and [TSR](runs/three_tasks_TSR_v1/). This table contains no RatioWaveNet result; the inner-selection representation does not constitute a separately reported two-window RatioWaveNet benchmark.

</details>

## Computational environment and measured durations

Recorded hardware: Ubuntu 22.04.5 LTS, Intel Xeon w7-3455 (24 physical cores / 48 hardware threads), 187 GiB RAM, NVIDIA RTX 6000 Ada Generation (48 GB nominal VRAM). The captured environment lists Python 3.12.9, PyTorch 2.8.0+cu128, NumPy 2.4.6, SciPy 1.15.3, pandas 2.3.2, scikit-learn 1.6.1, PyWavelets 1.10.0, MNE 1.10.2 and einops 0.8.1. See the [recorded environment](hardware_software_environment.txt); it does not establish identical software in every historical virtual environment.

The [timing summary](reports/article_times_20261123T173852743326Z/training_times_summary.csv) contains **200 complete configurations and 2,440 completed outer fits**, counting EEG and controls. Its recorded durations were checked against the last cumulative elapsed time in all 2,440 uploaded training curves. Below are **median outer-training minutes per EEG fit**, not end-to-end nested runtime.

### ZuCo 1.0 — LOSO

| Model | SR | NR | TSR |
|---|---:|---:|---:|
| EEGNet | 0.146 | 0.271 | 0.086 |
| EEGConformer | 0.768 | 0.714 | 0.365 |
| EEGGCN | 0.947 | 0.435 | 0.330 |
| EEG_GCN | 0.056 | 0.092 | 0.174 |
| EEG_GCN_v2 | 0.280 | 0.389 | 0.243 |
| EEG_GCN_v3 | 0.239 | 0.523 | 1.238 |
| EEG_GCN_v4 | 3.222 | 2.098 | 1.001 |
| BrainFormer | 1.536 | 1.002 | 0.414 |
| TCFormer | 3.553 | 1.103 | 1.005 |
| RatioWaveNet + RDWT | 2.898 | 0.698 | 0.566 |

### ZuCo 1.0 — repeated subject holdout

| Model | SR | NR | TSR |
|---|---:|---:|---:|
| EEGNet | 0.262 | 0.086 | 0.031 |
| EEGConformer | 0.436 | 0.147 | 0.138 |
| EEGGCN | 0.677 | 0.320 | 0.087 |
| EEG_GCN | 0.136 | 0.033 | 0.022 |
| EEG_GCN_v2 | 0.140 | 0.252 | 0.082 |
| EEG_GCN_v3 | 0.619 | 0.601 | 0.214 |
| EEG_GCN_v4 | 1.197 | 1.047 | 1.233 |
| BrainFormer | 0.726 | 0.316 | 0.225 |
| TCFormer | 3.721 | 0.503 | 0.898 |
| RatioWaveNet + RDWT | 0.649 | 0.224 | 0.105 |

### ZuCo 2.0 — LOSO

| Model | NR | TSR |
|---|---:|---:|
| EEGNet | 0.132 | 0.342 |
| EEGConformer | 0.313 | 0.375 |
| EEGGCN | 0.168 | 0.240 |
| EEG_GCN | 0.039 | 0.350 |
| EEG_GCN_v2 | 0.305 | 0.078 |
| EEG_GCN_v3 | 0.217 | 2.381 |
| EEG_GCN_v4 | 0.947 | 2.533 |
| BrainFormer | 0.549 | 0.832 |
| TCFormer | 0.480 | 1.619 |
| RatioWaveNet + RDWT | 0.185 | 0.729 |

### ZuCo 2.0 — repeated subject holdout

| Model | NR | TSR |
|---|---:|---:|
| EEGNet | 0.092 | 0.076 |
| EEGConformer | 0.216 | 0.260 |
| EEGGCN | 0.116 | 0.049 |
| EEG_GCN | 0.027 | 0.075 |
| EEG_GCN_v2 | 0.214 | 0.055 |
| EEG_GCN_v3 | 0.158 | 0.836 |
| EEG_GCN_v4 | 0.645 | 0.847 |
| BrainFormer | 0.382 | 0.279 |
| TCFormer | 0.235 | 0.614 |
| RatioWaveNet + RDWT | 0.131 | 0.510 |

The corresponding noise timings and individual fit records are in the [timing summary](reports/article_times_20261123T173852743326Z/training_times_summary.csv) and [details](reports/article_times_20261123T173852743326Z/training_times_details.csv). Timings exclude inner selection, data preparation, test evaluation and interrupted attempts. Epoch counts/cohort sizes differ, so this is not an architecture-only efficiency ranking. **Inference latency was not separately benchmarked.** Do not reuse training or latency values from the motor-imagery article.

Reading durations are a different measure: [reading_durations_by_subject.csv](reports/article_times_20261123T173852743326Z/reading_durations_by_subject.csv) reports retained reading time, sentence-duration statistics and WPM per participant.

## Run inventory and source layout

| Run directory | CSV files | Role |
|---|---:|---|
| [`ratiowavenet_rdwt_zuco_v1`](runs/ratiowavenet_rdwt_zuco_v1/) | 670 | Additional RDWT architecture; both datasets and evaluation schemes |
| [`three_tasks_NR_v1`](runs/three_tasks_NR_v1/) | 117 | ZuCo 1.0 two-window NR benchmark and retained-input manifests |
| [`three_tasks_SR_v1`](runs/three_tasks_SR_v1/) | 117 | ZuCo 1.0 two-window SR benchmark and retained-input manifests |
| [`three_tasks_TSR_v1`](runs/three_tasks_TSR_v1/) | 118 | ZuCo 1.0 two-window TSR benchmark and retained-input manifests |
| [`whole_sentence_all_models_v1`](runs/whole_sentence_all_models_v1/) | 545 | Nine-model ZuCo 1.0 whole-reading LOSO summary |
| [`whole_sentence_pilot_v1`](runs/whole_sentence_pilot_v1/) | 276 | Whole-reading pilot; original results for EEGGCN, EEG_GCN_v4 and BrainFormer |
| [`zuco1_random_subject_splits_v1`](runs/zuco1_random_subject_splits_v1/) | 2170 | Nine-model ZuCo 1.0 repeated subject holdout |
| [`zuco2_random_subject_splits_v1`](runs/zuco2_random_subject_splits_v1/) | 368 | Nine-model ZuCo 2.0 repeated subject holdout |
| [`zuco2_whole_reading_v2`](runs/zuco2_whole_reading_v2/) | 732 | Nine-model ZuCo 2.0 whole-reading LOSO |

The pilot contributes three architectures to the combined ZuCo 1.0 LOSO summary; it is **not a second independent replication**. Do not count copied/snapshot/aggregated tables as additional experiments.

| Code | Role |
|---|---|
| `models/` | Network implementations; TCFormer now imports from `models/tcformer.py` |
| `analysis/` | Preparation, shared fitting/reporting helpers and separate association analyses |
| `run_whole_sentence_pilot.py` | Whole-reading ZuCo 1.0 engine and original three-model pilot |
| `run_whole_sentence_all_models.py` | Nine-model whole-reading ZuCo 1.0 LOSO extension/aggregation |
| `run_zuco2_whole_reading.py` | ZuCo 2.0 LOSO and shared outer training engine |
| `run_zuco1_random_subject_splits.py`, `run_zuco2_random_subject_splits.py` | Repeated subject holdout |
| `run_ratiowavenet_rdwt_zuco.py` | Added RDWT architecture across the four dataset/protocol combinations |
| `run_all_tasks.py` | Earlier two-window benchmark and shared graph helpers |
| `run_waveform_readers.py` | Shared metric/batch helpers |
| `download_zuco2.py` | Download support and execution lock used by other runners |
| `run_real_association_tasks.py` | Separate EEG–speed statistical analyses, not neural-model significance tests |
| `collect_article_times.py` | Read-only collector of stored outer-training/reading durations |
| `metadata/` | Electrode map; verify channel order and provenance |
| `reports/` | Preserved snapshots, timing records and supporting analyses; older summaries may omit later models |
| `tests/` | Technical tests; synthetic checks are not estimates of EEG performance |

## Using the code

### What Git contains

The published run folders contain **CSV results, selections, curves, profiles and manifests**. Raw ZuCo recordings, EEG arrays, checkpoints and full execution caches are excluded. Current `runs/` uploads do not contain the original JSON completion/protocol records. Preserved JSONs for earlier nine-model experiments exist in `reports/` snapshots; the full RatioWaveNet protocol/checkpoint evidence should also be retained outside Git or added as a small provenance export.

The CSVs suffice to inspect/recompute the reported classification metrics. **A clean clone is not a complete training environment:** reproducing/resuming fits also requires prepared EEG arrays, original checksum/completion metadata, compatible source versions and earlier selections.

Runtime dependencies include PyTorch, NumPy, SciPy, pandas, scikit-learn, h5py, MNE, einops and PyWavelets; TCFormer also imports pytorch-lightning and torchmetrics. Restore a compatible environment with the appropriate PyTorch GPU build. No validated lockfile for every historical run is supplied.

### Prepared-data layout

```text
runs/
  three_tasks_SR_v1/                 # config, manifest, profiles, inputs/*.npz
  three_tasks_NR_v1/
  three_tasks_TSR_v1/
  whole_sentence_pilot_v1/
    SR/windows/                     # full-reading EEG/noise *.npy and groups
    NR/windows/
    TSR/windows/
  whole_sentence_all_models_v1/      # original per-reader reference selections/results
  zuco2_whole_reading_v2/
    NR/windows/                     # plus original config/manifest/completion records
    TSR/windows/
```

Raw ZuCo 1.0 task directories are `task1- SR`, `task2 - NR` and `task3 - TSR`; the usual ZuCo 2.0 root is `../ZuCo2.0`. Downloading raw MAT files alone does not regenerate all frozen preparation outputs. Keep the original manifests, configs, graph bindings and completion files with the arrays.

### Commands with compatible prepared inputs

Run from the repository root. These commands are entry points for the documented prepared-data workflow, not a claim that the CSV-only clone can train immediately.

```bash
# Input and technical checks
python run_zuco1_random_subject_splits.py --check-only --graph-csv metadata/ZuCo2_channels_HydroCel129_template.csv
python run_zuco2_random_subject_splits.py --plan-only
python run_ratiowavenet_rdwt_zuco.py --preflight-only
python run_ratiowavenet_rdwt_zuco.py --check-only

# ZuCo 1.0 nine-model repeated holdout
python -u run_zuco1_random_subject_splits.py --graph-csv metadata/ZuCo2_channels_HydroCel129_template.csv --max-hours 0

# ZuCo 2.0 nine-model LOSO
python -u run_zuco2_whole_reading.py \
  --data-root ../ZuCo2.0 \
  --output runs/zuco2_whole_reading_v2 \
  --graph-csv metadata/ZuCo2_channels_HydroCel129_template.csv \
  --max-hours 0

# ZuCo 2.0 repeated holdout
python -u run_zuco2_random_subject_splits.py --max-hours 0

# RatioWaveNet + RDWT: ZuCo1 LOSO, ZuCo1 holdout, ZuCo2 LOSO, ZuCo2 holdout
python -u run_ratiowavenet_rdwt_zuco.py --max-hours 0

# Collect recorded durations without retraining
python collect_article_times.py
```

The ZuCo 1.0 whole-reading nine-model driver additionally needs the completed pilot, matching electrode graph and original inner-selected per-reader configurations. Inspect `python run_whole_sentence_all_models.py --help` first. Its legacy `--max-hours` requires a **positive** budget; unlike the other runners, 0 does not mean unlimited.

Completed fits can resume only when original data/source hashes match. Cleanup changed source layouts, including TCFormer imports and the added model module. **Do not rewrite saved hashes to force compatibility.** Recover the matching source/input version or prepare a separately versioned run. Code organization changes do not retroactively rerun or invalidate the historical numerical observations.

## Limits relevant to the manuscript

- Small cohorts: 12 and 18 participants; thousands of windows or repeated predictions do not increase the number of independent people.
- No supplied neural-pipeline permutation test establishes selection-corrected significance for the main ten-model comparison.
- Selection among models and the later RDWT extension are exploratory. Report both datasets and all controls, not only the largest score.
- Predictive classification does not identify responsible frequency bands, cortical regions, or causal mechanisms.
- Duration, ocular/recording effects and high synthetic-control AUCs need investigation. AUC=1.000 from one small cohort is not general clinical validation.
- Association analyses in `reports/association_three_tasks_v1/` test separate within-/between-reader hypotheses and representations. Their p-values are not p-values for EEGNet, TCFormer or RatioWaveNet.
- No independent external cohort or direct cross-dataset weight-transfer test is claimed. A matched no-RDWT model is needed to isolate RDWT's effect.
- A CSV audit verifies the reported labels/metrics, not original EEG preprocessing, lack of all possible leakage, source hashes or checkpoint contents.

## Citing and linking the repository

Use an exact commit or archived release corresponding to the manuscript rather than relying only on the mutable default branch.

```bibtex
@misc{bonomo_zuco_eeg_speed_2026,
  author       = {{Bonomo31}},
  title        = {{ZuCo EEG}: Reading-Speed Classification Benchmarks},
  year         = {2026},
  howpublished = {\url{https://github.com/Bonomo31/ZuCo-EEG-fast-slow}},
  note         = {Specify the release or commit used for the manuscript}
}
```

Suggested code-availability statement:

> Code, experiment CSVs and evaluation documentation are available at https://github.com/Bonomo31/ZuCo-EEG-fast-slow. The manuscript should identify the corresponding release or commit. Raw ZuCo recordings are distributed by the original dataset repositories.
