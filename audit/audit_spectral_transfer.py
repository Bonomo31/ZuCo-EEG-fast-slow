#!/usr/bin/env python3
"""Test whether explicit channelwise EEG power transfers from ZuCo to epilepsy."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import paper_common as pc
from audit_epilepsy_reading_specificity import paired_auc_test
from explain_epilepsy_transfer import DEFAULT_DATA, DEFAULT_TRANSFER
from test_epilepsy_transfer import FS, WINDOW, extract_windows, read_manifest, read_recording, read_zuco_channels


BANDS = {"delta": (2, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma_low": (30, 46)}
VIEWS = ("absolute_bands", "total_power", "relative_bands")


def spectral_features(windows, groups=None):
    bins = np.fft.rfftfreq(WINDOW, 1 / FS)
    spectrum = np.square(np.abs(np.fft.rfft(windows, axis=-1))) * (2 / WINDOW**2)
    power = np.stack([spectrum[..., (bins >= low) & (bins < high)].sum(axis=-1)
                      for low, high in BANDS.values()], axis=-1)
    total = power.sum(axis=-1, keepdims=True)
    tiny = np.finfo(np.float64).tiny
    values = (np.log(np.maximum(power, tiny)), np.log(np.maximum(total, tiny)),
              np.log(np.maximum(power / np.maximum(total, tiny), tiny)))
    if groups is None:
        return {view: x.mean(axis=0).ravel() for view, x in zip(VIEWS, values)}
    sizes = np.bincount(groups)
    if len(sizes) == 0 or np.any(sizes == 0):
        raise ValueError("Attesi gruppi di finestre consecutivi.")
    result = {}
    for view, x in zip(VIEWS, values):
        matrix = x.reshape(len(windows), -1)
        result[view] = np.array([(np.bincount(groups, weights=col) / sizes).mean()
                                 for col in matrix.T])
    return result


def calculate(features, clinical, history, profiles, affected, seeds):
    clinical_scores, fold_rows, coefficients = [], [], []
    speed = profiles.set_index("Subject").reading_wpm
    for split, frame in history.groupby("split"):
        if frame[["train_subjects", "test_subjects", "threshold_wpm"]].nunique().ne(1).any():
            raise ValueError(f"Definizione dello split {split} incoerente.")
        row = frame.iloc[0]
        train, test = row.train_subjects.split(";"), row.test_subjects.split(";")
        if (len(test) != len(frame) or set(test) != set(frame.Subject)
                or set(train) & set(test) or set(train + test) != set(speed.index)):
            raise ValueError(f"Roster non valido: split {split}.")
        cutoff = speed.loc[train].median()
        training_labels = speed.loc[train].ge(cutoff).to_numpy()
        test_labels = speed.loc[test].ge(cutoff).to_numpy()
        if (np.unique(training_labels).size != 2 or np.unique(test_labels).size != 2
                or not np.isclose(cutoff, row.threshold_wpm)
                or not np.array_equal(test_labels, frame.set_index("Subject").loc[test, "y_true"])):
            raise ValueError(f"Etichette WPM non coerenti: split {split}.")
        assignments = [("wpm", 0, training_labels)]
        for seed in seeds:
            rng = np.random.default_rng(np.random.SeedSequence([seed, int(split)]))
            target = rng.permutation(training_labels)
            while np.array_equal(target, training_labels):
                target = rng.permutation(training_labels)
            assignments.append(("shuffled_wpm", seed, target))
        for view in VIEWS:
            x_train = np.stack([features[s][view] for s in train])
            x_test = np.stack([features[s][view] for s in test])
            x_clinical = np.stack([row[view] for row in clinical])
            for training, seed, target in assignments:
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0))
                model.fit(x_train, target)
                clinical_score = model.decision_function(x_clinical)
                clinical_scores.append((int(split), view, training, seed, clinical_score))
                fold_rows.append(dict(split=split, view=view, training=training, seed=seed,
                                      reading_auc=roc_auc_score(test_labels, model.decision_function(x_test)),
                                      clinical_auc=roc_auc_score(affected, clinical_score)))
                if training == "wpm":
                    weights = model.named_steps["logisticregression"].coef_[0]
                    names = (f"{ch}:{band}" for ch in COMMON_NAMES
                             for band in (["total"] if view == "total_power" else BANDS))
                    coefficients.extend(dict(split=split, view=view, feature=key, weight=value)
                                        for key, value in zip(names, weights))
        print(f"Split {split}/10 completato.", flush=True)
    return clinical_scores, pd.DataFrame(fold_rows), pd.DataFrame(coefficients)


COMMON_NAMES = tuple(["FP1", "FP2", "F3", "F4", "F7", "F8", "FZ", "C3", "C4",
                      "T7", "T8", "P3", "P4", "P7", "P8", "PZ", "O1", "O2", "OZ"])


def summary(scores, folds, affected):
    rows = []
    for view in VIEWS:
        original = {split: value for split, name, condition, _, value in scores
                    if name == view and condition == "wpm"}
        controls = [(split, value) for split, name, condition, _, value in scores
                    if name == view and condition == "shuffled_wpm"]
        a, b, delta, p = paired_auc_test(np.stack([original[split] for split, _ in controls]),
                                        np.stack([value for _, value in controls]), affected)
        reading = folds.loc[folds.view.eq(view)].groupby("training").reading_auc.mean()
        rows.append(dict(view=view, zuco_wpm_auc=reading["wpm"], zuco_shuffled_auc=reading["shuffled_wpm"],
                         epilepsy_wpm_auc=a.mean(), epilepsy_shuffled_auc=b.mean(),
                         epilepsy_delta_auc=delta, participant_permutation_p=p))
    result = pd.DataFrame(rows)
    p = result.participant_permutation_p.sort_values()
    result["participant_permutation_p_holm"] = (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_TRANSFER)
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/spectral_transfer")
    args = parser.parse_args()

    setup = pc.read_json(args.transfer / "summary.json")
    channels = read_zuco_channels(Path(setup["zuco_config"]))
    active = setup["channel_map"]
    if set(active) != set(COMMON_NAMES):
        raise ValueError("Atteso lo stesso insieme di 19 canali del transfer originale.")
    picks = [channels.index(active[name]) for name in COMMON_NAMES]
    archive = pc.RATIO_RUN / "zuco2_random" / "subjects_PROGRESS.csv"
    history = pd.read_csv(archive)
    history = history.loc[history.task.eq("TSR") & history.model.eq(pc.RATIO) & history.source.eq("eeg")]
    if sorted(history.split.unique()) != list(range(1, 11)):
        raise ValueError("Attesi i dieci split holdout TSR EEG.")
    arrays, groups, profiles, cfg, _ = pc.load_zuco2("TSR", ["eeg"])
    if [name.strip().upper() for name in cfg["channel_labels"]] != channels:
        raise ValueError("Ordine canali ZuCo/transfer diverso.")
    features = {subject: spectral_features(arrays[subject, "eeg"][:, picks], groups[subject])
                for subject in profiles.Subject}
    cohort = read_manifest(args.dataset)
    affected = np.array([row["clinical_label"] == "epilepsy" for row in cohort])
    clinical = []
    for row in cohort:
        signal, names, rate, _ = read_recording(args.dataset / row["mat_file"], row["participant_id"])
        windows = extract_windows(signal[[names.index(ch) for ch in COMMON_NAMES]], rate,
                                  setup["windows_per_participant"])
        clinical.append(spectral_features(windows * setup["amplitude_scale"]))
    seeds = [73, 83, 97, 101, 109]
    scores, folds, coefficients = calculate(features, clinical, history, profiles, affected, seeds)
    report = summary(scores, folds, affected)
    pc.write_csv(args.output / "summary.csv", report)
    pc.write_csv(args.output / "fold_metrics.csv", folds)
    pc.write_csv(args.output / "coefficients.csv", coefficients)
    pc.write_csv(args.output / "clinical_scores.csv", [
        dict(split=split, view=view, training=condition, seed=seed, participant=row["participant_id"],
             diagnosis=row["clinical_label"], score=value)
        for split, view, condition, seed, values in scores for row, value in zip(cohort, values)
    ])
    pc.write_json(args.output / "protocol.json", dict(
        bands_hz_half_open=BANDS, seed_shuffles=seeds, heldout_source=str(archive),
        channel_map={name: active[name] for name in COMMON_NAMES}, primary_view="absolute_bands",
        log_power_window=True, classifier="training-only StandardScaler and logistic regression C=1",
    ))
    print(report.round(4).to_string(index=False))
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
