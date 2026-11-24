# Reading-Rate Discrimination from EEG Across Readers, Scalp Regions and Datasets

This study investigates whether EEG recorded during reading can distinguish relatively faster and slower readers. Ten models are evaluated on ZuCo 1.0 and ZuCo 2.0 using leave-one-subject-out (LOSO) and repeated subject-disjoint holdout. Follow-up analyses examine participant-level permutation evidence, scalp-region masking, equal available window counts, cross-dataset transfer and preprocessing metadata.

## Datasets

Both datasets contain simultaneous EEG and eye-tracking during self-paced silent reading.

- **ZuCo 1.0:** 12 participants and three tasks: sentiment-related reading of movie reviews (SR), normal reading of Wikipedia sentences (NR), and task-specific semantic-relation reading (TSR).
- **ZuCo 2.0:** 18 participants and two tasks: NR and TSR.

The experiments use common valid texts available across participants within each task. The table reports the retained subsets, rather than the full original corpora.

| Dataset  | Task | Participants | Common texts used | Median WPM |    WPM range |
| -------- | ---- | -----------: | ----------------: | ---------: | -----------: |
| ZuCo 1.0 | SR   |           12 |               195 |      203.9 | 126.5–267.1 |
| ZuCo 1.0 | NR   |           12 |               131 |      200.6 | 115.7–310.5 |
| ZuCo 1.0 | TSR  |           12 |               129 |      304.5 | 144.1–434.6 |
| ZuCo 2.0 | NR   |           18 |                47 |      230.8 | 160.1–413.1 |
| ZuCo 2.0 | TSR  |           18 |                71 |      282.3 | 136.9–550.5 |

Reading rate is calculated as total displayed words divided by the elapsed duration of the released sentence EEG epochs, expressed in WPM. The epoch span is a proxy for display time and can include response preparation. A participant is labelled **fast** when their WPM is at least the median of the training participants, and **slow** otherwise. The cohort medians above are descriptive; classification thresholds are calculated separately from each training set.

## Experimental approach

- **Input:** 105 EEG channels at 500 Hz, filtered between 1 and 45 Hz.
- **Whole reading:** physical 0.5-second windows (250 samples) cover each sentence interval, with possible overlap and no time warping. Each window is processed independently; probabilities are averaged first per sentence, then per participant. Reading duration and WPM are not explicit model inputs.
- **LOSO:** 11 training / 1 test participant in ZuCo 1.0; 17 / 1 in ZuCo 2.0.
- **Repeated subject holdout:** ten splits, with 8 training / 4 test participants in ZuCo 1.0 and 12 / 6 in ZuCo 2.0. The same divisions serve all models and signal sources.
- **Training:** Adam, batch size 16. ZuCo 1.0 uses three inner participant folds, candidate learning rates 0.001/0.0003, at most 100 epochs and patience 15. Inner selection uses the earlier two-window representation; outer refitting and testing use whole-reading windows. ZuCo 2.0 uses parameters fixed from ZuCo 1.0 selections.
- **RatioWaveNet:** fixed db4 RDWT preprocessing after training-only normalization; the backbone uses three internal branches to accommodate 250-sample inputs. This is a benchmark adaptation of the original architecture.
- **Noise control:** synthetic Gaussian signals replace EEG and undergo the same processing. This is not EEG with added noise.

## Main results

The main tables report **balanced accuracy (%)**, with a chance reference of **50%**. Expand each AUC table for the corresponding ranking metric. LOSO uses one held-out prediction per participant; holdout values are means over ten splits of the same cohort, not independent replications. The target is the reader profile over the retained texts.

### ZuCo 1.0 — LOSO

**Balanced accuracy (%)**

| Model        | SR EEG | SR noise | NR EEG | NR noise | TSR EEG | TSR noise |
| ------------ | -----: | -------: | -----: | -------: | ------: | --------: |
| EEGNet       |   33.3 |     75.0 |   66.7 |     66.7 |     8.3 |      66.7 |
| EEGConformer |   50.0 |     66.7 |   66.7 |     41.7 |    41.7 |      41.7 |
| EEGGCN       |   25.0 |     50.0 |   50.0 |     50.0 |    41.7 |      66.7 |
| EEG_GCN      |   25.0 |     58.3 |   41.7 |     50.0 |    41.7 |       0.0 |
| EEG_GCN_v2   |   33.3 |     41.7 |   58.3 |     58.3 |    25.0 |      50.0 |
| EEG_GCN_v3   |   33.3 |     33.3 |   50.0 |     50.0 |    58.3 |      50.0 |
| EEG_GCN_v4   |   58.3 |     58.3 |   50.0 |     41.7 |    33.3 |      66.7 |
| BrainFormer  |   50.0 |     41.7 |   58.3 |     41.7 |    41.7 |      66.7 |
| TCFormer     |   50.0 |     75.0 |   50.0 |     50.0 |    16.7 |      66.7 |
| RatioWaveNet |   58.3 |     41.7 |   50.0 |     58.3 |    33.3 |      50.0 |

<details>
<summary>AUC for the same configurations</summary>

| Model        | SR EEG | SR noise | NR EEG | NR noise | TSR EEG | TSR noise |
| ------------ | -----: | -------: | -----: | -------: | ------: | --------: |
| EEGNet       |  0.278 |    0.778 |  0.889 |    0.694 |   0.056 |     0.528 |
| EEGConformer |  0.472 |    0.639 |  0.833 |    0.333 |   0.500 |     0.361 |
| EEGGCN       |  0.194 |    0.417 |  0.389 |    0.500 |   0.333 |     0.611 |
| EEG_GCN      |  0.333 |    0.417 |  0.472 |    0.528 |   0.417 |     0.000 |
| EEG_GCN_v2   |  0.333 |    0.500 |  0.556 |    0.583 |   0.167 |     0.500 |
| EEG_GCN_v3   |  0.278 |    0.222 |  0.361 |    0.528 |   0.722 |     0.417 |
| EEG_GCN_v4   |  0.417 |    0.333 |  0.583 |    0.333 |   0.222 |     0.611 |
| BrainFormer  |  0.667 |    0.583 |  0.694 |    0.444 |   0.389 |     0.639 |
| TCFormer     |  0.528 |    0.806 |  0.694 |    0.528 |   0.194 |     0.639 |
| RatioWaveNet |  0.556 |    0.556 |  0.611 |    0.583 |   0.250 |     0.639 |

</details>

### ZuCo 1.0 — repeated subject holdout

**Balanced accuracy (%)**

| Model        | SR EEG | SR noise | NR EEG | NR noise | TSR EEG | TSR noise |
| ------------ | -----: | -------: | -----: | -------: | ------: | --------: |
| EEGNet       |   56.7 |     50.0 |   57.5 |     52.5 |    43.3 |      50.0 |
| EEGConformer |   49.2 |     50.0 |   53.3 |     50.0 |    53.3 |      50.0 |
| EEGGCN       |   37.5 |     47.5 |   45.8 |     52.5 |    39.2 |      52.5 |
| EEG_GCN      |   36.7 |     50.0 |   38.3 |     50.0 |    50.8 |      50.0 |
| EEG_GCN_v2   |   44.2 |     50.0 |   45.0 |     50.0 |    47.5 |      50.0 |
| EEG_GCN_v3   |   36.7 |     50.0 |   47.5 |     50.0 |    43.3 |      50.0 |
| EEG_GCN_v4   |   45.8 |     50.0 |   52.5 |     50.0 |    47.5 |      50.0 |
| BrainFormer  |   53.3 |     50.0 |   50.8 |     50.0 |    45.8 |      50.0 |
| TCFormer     |   40.8 |     50.0 |   56.7 |     52.5 |    41.7 |      50.0 |
| RatioWaveNet |   49.2 |     50.0 |   45.8 |     52.5 |    42.5 |      51.7 |

<details>
<summary>AUC for the same configurations</summary>

| Model        | SR EEG | SR noise | NR EEG | NR noise | TSR EEG | TSR noise |
| ------------ | -----: | -------: | -----: | -------: | ------: | --------: |
| EEGNet       |  0.533 |    0.558 |  0.542 |    0.458 |   0.275 |     0.442 |
| EEGConformer |  0.533 |    0.625 |  0.600 |    0.675 |   0.567 |     0.425 |
| EEGGCN       |  0.375 |    0.592 |  0.475 |    0.583 |   0.367 |     0.658 |
| EEG_GCN      |  0.367 |    0.592 |  0.442 |    0.617 |   0.517 |     0.475 |
| EEG_GCN_v2   |  0.483 |    0.483 |  0.383 |    0.475 |   0.358 |     0.483 |
| EEG_GCN_v3   |  0.225 |    0.725 |  0.367 |    0.742 |   0.608 |     0.467 |
| EEG_GCN_v4   |  0.233 |    0.383 |  0.442 |    0.417 |   0.450 |     0.392 |
| BrainFormer  |  0.533 |    0.858 |  0.650 |    0.475 |   0.592 |     0.483 |
| TCFormer     |  0.408 |    0.725 |  0.550 |    0.592 |   0.458 |     0.575 |
| RatioWaveNet |  0.608 |    0.458 |  0.475 |    0.350 |   0.350 |     0.608 |

</details>

### ZuCo 2.0 — LOSO

**Balanced accuracy (%)**

| Model        | NR EEG | NR noise | TSR EEG | TSR noise |
| ------------ | -----: | -------: | ------: | --------: |
| EEGNet       |   61.1 |     44.4 |    55.6 |      44.4 |
| EEGConformer |   44.4 |     50.0 |    55.6 |      66.7 |
| EEGGCN       |   61.1 |     61.1 |    44.4 |      44.4 |
| EEG_GCN      |   55.6 |     44.4 |    66.7 |      44.4 |
| EEG_GCN_v2   |   50.0 |     50.0 |    61.1 |      66.7 |
| EEG_GCN_v3   |   55.6 |     50.0 |    61.1 |      38.9 |
| EEG_GCN_v4   |   44.4 |     44.4 |    66.7 |      50.0 |
| BrainFormer  |   55.6 |     44.4 |    66.7 |      50.0 |
| TCFormer     |   50.0 |     33.3 |    83.3 |      44.4 |
| RatioWaveNet |   61.1 |     66.7 |    83.3 |      27.8 |

<details>
<summary>AUC for the same configurations</summary>

| Model        | NR EEG | NR noise | TSR EEG | TSR noise |
| ------------ | -----: | -------: | ------: | --------: |
| EEGNet       |  0.593 |    0.444 |   0.580 |     0.420 |
| EEGConformer |  0.506 |    0.469 |   0.704 |     0.654 |
| EEGGCN       |  0.580 |    0.691 |   0.580 |     0.358 |
| EEG_GCN      |  0.543 |    0.296 |   0.654 |     0.432 |
| EEG_GCN_v2   |  0.519 |    0.432 |   0.494 |     0.617 |
| EEG_GCN_v3   |  0.679 |    0.617 |   0.802 |     0.457 |
| EEG_GCN_v4   |  0.506 |    0.543 |   0.642 |     0.469 |
| BrainFormer  |  0.630 |    0.222 |   0.741 |     0.432 |
| TCFormer     |  0.519 |    0.321 |   0.926 |     0.420 |
| RatioWaveNet |  0.543 |    0.667 |   1.000 |     0.321 |

</details>

### ZuCo 2.0 — repeated subject holdout

**Balanced accuracy (%)**

| Model        | NR EEG | NR noise | TSR EEG | TSR noise |
| ------------ | -----: | -------: | ------: | --------: |
| EEGNet       |   46.7 |     50.0 |    61.3 |      50.0 |
| EEGConformer |   45.0 |     48.3 |    66.3 |      51.7 |
| EEGGCN       |   48.3 |     55.0 |    53.3 |      51.7 |
| EEG_GCN      |   58.3 |     50.0 |    53.0 |      50.0 |
| EEG_GCN_v2   |   48.3 |     50.0 |    48.3 |      50.0 |
| EEG_GCN_v3   |   56.7 |     51.7 |    71.3 |      51.7 |
| EEG_GCN_v4   |   48.3 |     50.0 |    55.0 |      50.0 |
| BrainFormer  |   46.7 |     50.0 |    74.7 |      50.0 |
| TCFormer     |   36.7 |     48.3 |    80.3 |      57.3 |
| RatioWaveNet |   55.0 |     50.0 |    80.3 |      50.0 |

<details>
<summary>AUC for the same configurations</summary>

| Model        | NR EEG | NR noise | TSR EEG | TSR noise |
| ------------ | -----: | -------: | ------: | --------: |
| EEGNet       |  0.467 |    0.344 |   0.713 |     0.467 |
| EEGConformer |  0.567 |    0.467 |   0.811 |     0.549 |
| EEGGCN       |  0.578 |    0.678 |   0.511 |     0.487 |
| EEG_GCN      |  0.689 |    0.578 |   0.569 |     0.789 |
| EEG_GCN_v2   |  0.500 |    0.622 |   0.580 |     0.707 |
| EEG_GCN_v3   |  0.722 |    0.600 |   0.833 |     0.602 |
| EEG_GCN_v4   |  0.367 |    0.567 |   0.658 |     0.400 |
| BrainFormer  |  0.567 |    0.667 |   0.878 |     0.911 |
| TCFormer     |  0.511 |    0.389 |   0.891 |     0.667 |
| RatioWaveNet |  0.544 |    0.644 |   0.924 |     0.496 |

</details>

## Additional experiments

The follow-up analyses characterize permutation evidence, scalp-region sensitivity, equal window counts and cross-dataset transfer. The within-corpus follow-ups use **five** ZuCo 2.0 TSR participant holdouts, each with 12 training and six test readers. Their full-input baselines are **74.0% BA for TCFormer** and **77.3% for RatioWaveNet**. The original tables above average ten splits. These summaries describe different saved split subsets.

### EXP1 — Participant-level permutation test

| TCFormer statistic      |    Value |
| ----------------------- | -------: |
| Observed BA             | 0.740000 |
| Observed AUC            | 0.848889 |
| Mean null BA            | 0.488500 |
| Null BA 95th percentile | 0.627333 |
| Maximum null BA         | 0.713333 |
| Completed permutations  |       40 |
| Empirical p, BA and AUC | 0.024390 |

Each permutation shuffles WPM between participants, regenerates the outcome-stratified split plan and training-relative labels, and refits TCFormer with training-only normalization. Fitting seeds vary by permutation. Hyperparameters remain fixed from earlier ZuCo 1.0 selection. No null BA or AUC reaches its observed value. The plus-one probability is 1/41, the minimum attainable with forty permutations. This is nominal evidence for the implemented procedure. Earlier task/model selection and the wider exploratory comparison family are outside this test.

Sources are [the summary](runs/paper_permutation_v1/summary.csv), [null distribution](runs/paper_permutation_v1/null_distribution.csv) and [implementation](exp1_permutation_test.py).

### EXP2 — Spatial channel ablation

BA values below are percentages averaged over five splits. Excluded channels are zeroed before scaling and the models are retrained with the original 105-channel architecture.

| Scalp condition   | Retained channels | TCFormer BA | TCFormer AUC | RatioWaveNet BA | RatioWaveNet AUC |
| ----------------- | ----------------: | ----------: | -----------: | --------------: | ---------------: |
| Full EEG          |               105 |        74.0 |        0.849 |            77.3 |            0.916 |
| Anterior only     |                34 |        91.3 |        1.000 |            89.3 |            1.000 |
| Without anterior  |                71 |        64.0 |        0.693 |            57.3 |            0.649 |
| Random keep       |                34 |        68.7 |        0.812 |            70.7 |            0.871 |
| Random drop       |                71 |        75.8 |        0.841 |            77.3 |            0.893 |
| Posterior only    |                37 |        69.3 |        0.627 |              — |               — |
| Without posterior |                68 |        82.7 |        0.938 |              — |               — |
| Middle only       |                34 |        69.3 |        0.716 |              — |               — |
| Without middle    |                71 |        74.0 |        0.893 |              — |               — |

Random controls average three channel draws for TCFormer and one for RatioWaveNet. Anterior restriction increases BA by 17.33 and 12.00 percentage points, respectively. This exploratory scalp pattern is compatible with residual ocular contributions. Scalp ablation cannot establish cortical source localization, and mean split AUC of 1.0 leaves population-level uncertainty. The posterior and middle comparisons have no corresponding region-specific random-mask controls.

Sources are the [anterior comparisons](runs/paper_channel_ablation_v1/summary_by_group.csv), [posterior comparisons](runs/paper_ablation_posterior/summary_by_group.csv), [middle comparisons](runs/paper_ablation_middle/summary_by_group.csv) and [masking implementation](exp2_channel_ablation.py). Spatial exports preserve split metrics, with reader-level predictions unavailable for independent rescoring.

### EXP3 — Cross-dataset transfer

Both directions concern TSR and average two fitting seeds. Relative labels use the target-cohort median for assessment. Source-threshold labels apply the source training-cohort median to target readers.

| Direction        | Model        | Relative BA (%) | Relative AUC | Score–WPM rho | Source-threshold BA (%) | Source-threshold AUC |
| ---------------- | ------------ | --------------: | -----------: | -------------: | ----------------------: | -------------------: |
| ZuCo 1 → ZuCo 2 | RatioWaveNet |            50.0 |        0.451 |        −0.122 |                    55.8 |                0.506 |
| ZuCo 1 → ZuCo 2 | TCFormer     |            47.2 |        0.488 |        −0.038 |                    53.6 |                0.591 |
| ZuCo 2 → ZuCo 1 | RatioWaveNet |            50.0 |        0.486 |          0.007 |                    57.1 |                0.600 |
| ZuCo 2 → ZuCo 1 | TCFormer     |            45.8 |        0.472 |          0.003 |                    52.1 |                0.600 |

These results provide little evidence of useful direct cross-dataset generalization under the tested protocols. Parameters originated in ZuCo 1.0 selections in both directions, so the reverse direction has target-cohort involvement in its selection history. Five retained TSR text keys are shared across releases. The experiment cannot identify a specific cause of transfer failure.

Sources are the [transfer summary](runs/paper_transfer_v1/summary.csv), [per-seed metrics](runs/paper_transfer_v1/per_seed.csv) and [implementation](exp3_cross_dataset_transfer.py).

### EXP4 — Equal available EEG window counts

The corrected experiment uses 352 windows per participant, each containing 250 samples at 500 Hz, across all 18 readers. Three subsampling draws and five holdouts per draw yield thirty completed fits across the two models. Each training split contains 4,224 windows.

| Model        | Full-input BA (%) | Draw 0 BA (%) | Draw 1 BA (%) | Draw 2 BA (%) | Mean fixed-count BA (%) | Mean fixed-count AUC | BA change (pp) |
| ------------ | ----------------: | ------------: | ------------: | ------------: | ----------------------: | -------------------: | -------------: |
| TCFormer     |              74.0 |          74.0 |          70.7 |          74.0 |                    72.9 |             0.856296 |         −1.11 |
| RatioWaveNet |              77.3 |          84.0 |          70.7 |          80.7 |                    78.4 |             0.893333 |          +1.11 |

Only [paper_fixed_exposure_v2](runs/paper_fixed_exposure_v2/) contributes results. The corrected [implementation](exp4_fixed_exposure.py) remaps sampled sentence IDs to consecutive indices before sentence-level aggregation. The earlier failed execution is excluded.

Discrimination persists under equal available window counts. Windows may overlap, and matching counts leaves unique temporal coverage and within-reading dynamics variable. Subsampling also changes retained sentences, sentence-weighted scaling/pooling/loss and the optimizer update budget. The three draws reuse participants and splits. No equivalence or non-inferiority test was performed, and the spatial and equal-count controls were conducted separately.

## Scientific interpretation and reproducibility

Reading rate uses displayed words divided by elapsed released EEG epoch duration, `(samples − 1) / 500`. On matched texts the word total is fixed, making duration integral to the target. A previous manifest-based diagnostic recovered all **72 reader–task LOSO labels** across five task/cohort combinations using total window count and a training-median count threshold. Those labels reuse 30 participants. Counts are absent from the waveform tensors, but the available signal geometry depends on duration. The equal-count follow-up addresses one aspect of this concern while leaving temporal composition and physiological attribution open.

The central contribution is an empirical characterization of within-corpus reading-rate discrimination, its anterior scalp sensitivity, persistence after matching window availability, and limited transfer. The permutation result is nominal, repeated splits reuse small cohorts, and the anterior signal may retain ocular contributions. These findings support an exploratory scientific account with explicit limits on neural specificity and transportability.

The consolidated [manuscript PDF](docs/FINAL_SUBMISSION/manuscript.pdf), [Overleaf package](docs/FINAL_SUBMISSION/Overleaf_submission.zip), [claim–evidence matrix](docs/FINAL_SUBMISSION/CLAIM_EVIDENCE_MATRIX.csv) and [numerical review](docs/FINAL_SUBMISSION/evidence/NUMERICAL_REVIEW.md) document the final evidence. The [journal assessment](docs/FINAL_SUBMISSION/JOURNAL_SELECTION.txt) and [adversarial review](docs/FINAL_SUBMISSION/FINAL_REVIEW.txt) describe submission considerations. Full training reproduction requires the prepared arrays, historical bindings and compatible environment described in the audit.

## Running the experiments

Run the commands from the project root using the experiment environment. Training requires the original prepared EEG caches, configurations and completion metadata, which are not included in Git. The uploaded CSVs contain results, not the complete training inputs. Existing runs can resume only when source and input hashes match their saved protocols.

```bash
# ZuCo 1.0 — nine-model whole-reading LOSO
# Requires the completed pilot and corresponding inner-selected configurations.
python -u run_whole_sentence_all_models.py \
  --graph-csv metadata/ZuCo2_channels_HydroCel129_template.csv \


# ZuCo 1.0 — repeated subject holdout
python -u run_zuco1_random_subject_splits.py \
  --graph-csv metadata/ZuCo2_channels_HydroCel129_template.csv \


# ZuCo 2.0 — nine-model whole-reading LOSO
python -u run_zuco2_whole_reading.py \
  --data-root ../ZuCo2.0 \
  --output runs/zuco2_whole_reading_v2 \
  --graph-csv metadata/ZuCo2_channels_HydroCel129_template.csv \


# ZuCo 2.0 — repeated subject holdout
python -u run_zuco2_random_subject_splits.py 

# RatioWaveNet — both datasets and evaluation schemes
python -u run_ratiowavenet_rdwt_zuco.py
```
