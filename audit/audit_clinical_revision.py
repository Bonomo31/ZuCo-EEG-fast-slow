#!/usr/bin/env python3
"""Subject-level clinical transfer intervals and a within-pair spectral baseline."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import paper_common as pc
from audit_spectral_transfer import COMMON_NAMES, spectral_features
from explain_epilepsy_transfer import DEFAULT_DATA, DEFAULT_TRANSFER
from test_epilepsy_transfer import extract_windows, read_manifest, read_recording


def concordance(scores, cases):
    delta = scores[:, cases, None] - scores[:, None, ~cases]
    return (delta > 0).astype(float) + .5 * (delta == 0)


def confidence_intervals(matrices, seed=42, replicates=10000):
    n_cases, n_controls = next(iter(matrices.values())).shape
    rng = np.random.default_rng(seed)
    cases = rng.integers(n_cases, size=(replicates, n_cases))
    controls = rng.integers(n_controls, size=(replicates, n_controls))
    rows = []
    for name, matrix in matrices.items():
        draws = matrix[cases[:, :, None], controls[:, None, :]].mean(axis=(1, 2))
        low, high = np.quantile(draws, [.025, .975])
        rows.append(dict(contrast=name, estimate=matrix.mean(), ci95_low=low, ci95_high=high))
    return rows


def leave_pair_out(features, cases):
    n = len(cases)
    rows = []
    for positive in np.flatnonzero(cases):
        for negative in np.flatnonzero(~cases):
            pair = [positive, negative]
            training = ~np.isin(np.arange(n), pair)
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1))
            model.fit(features[training], cases[training])
            first, second = model.decision_function(features[pair])
            rows.append(dict(case_index=positive, control_index=negative, case_score=first, control_score=second,
                             concordance=float(first > second) + .5 * float(first == second)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = pc.ROOT / "runs"
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_TRANSFER)
    parser.add_argument("--specificity", type=Path, default=root / "epilepsy_reading_specificity/predictions.csv")
    parser.add_argument("--shuffled", type=Path, default=root / "epilepsy_shuffled_wpm/seed_73/shuffled_clinical_scores.csv")
    parser.add_argument("--output", type=Path, default=root / "clinical_revision")
    args = parser.parse_args()
    setup = pc.read_json(args.transfer / "summary.json")
    cohort = read_manifest(args.dataset)
    people = [row["participant_id"] for row in cohort]
    cases = np.asarray([row["clinical_label"] == "epilepsy" for row in cohort])
    saved = pd.read_csv(args.specificity, dtype={"participant_id": str})
    shuffled = pd.read_csv(args.shuffled).set_index("split").sort_index()
    pivots = {source: frame.pivot(index="split", columns="participant_id", values="fast_score").sort_index()
              for source, frame in saved.groupby("source")}
    if set(pivots) != {"eeg", "noise"} or any(not frame.index.equals(shuffled.index)
                                               for frame in pivots.values()):
        raise ValueError("Fold clinici EEG, rumore ed etichette rimescolate non appaiati.")
    actual_labels = saved.participant_id.map({row["participant_id"]: row["clinical_label"] for row in cohort})
    if not saved.clinical_label.eq(actual_labels).all():
        raise ValueError("Etichette cliniche discordanti dal dataset.")
    scores = {name: frame[people].to_numpy() for name, frame in {**pivots, "shuffled": shuffled}.items()}
    if not all(np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Predizioni cliniche non finite o incomplete.")
    matrices = {name: concordance(x, cases).mean(axis=0) for name, x in scores.items()}
    matrices["eeg_minus_noise"] = matrices["eeg"] - matrices["noise"]
    matrices["eeg_minus_shuffled"] = matrices["eeg"] - matrices["shuffled"]
    ci = pd.DataFrame(confidence_intervals(matrices))
    pc.write_csv(args.output / "auc_confidence_intervals.csv", ci)

    features, metadata = [], []
    for row in cohort:
        person = row["participant_id"]
        signal, channels, rate, reference = read_recording(args.dataset / row["mat_file"], person)
        windows = extract_windows(signal[[channels.index(ch) for ch in COMMON_NAMES]], rate,
                                  setup["windows_per_participant"])
        features.append(spectral_features(windows * setup["amplitude_scale"]))
        metadata.append(dict(participant=person, diagnosis=row["clinical_label"], sampling_hz=rate,
                             raw_reference=reference, epochs=signal.shape[-1], samples_per_epoch=signal.shape[1]))
    summaries, details = [], []
    for view in ("absolute_bands", "total_power", "relative_bands"):
        frame = leave_pair_out(np.stack([row[view] for row in features]), cases)
        summaries.append(dict(view=view, leave_pair_out_auc=frame.concordance.mean(), pairs=len(frame)))
        frame["case"] = [people[i] for i in frame.pop("case_index")]
        frame["control"] = [people[i] for i in frame.pop("control_index")]
        details.append(frame.assign(view=view))
    baseline = pd.DataFrame(summaries)
    pc.write_csv(args.output / "clinical_spectral_baseline.csv", baseline)
    pc.write_csv(args.output / "clinical_spectral_pairs.csv", pd.concat(details, ignore_index=True))
    pc.write_csv(args.output / "clinical_acquisition.csv", metadata)
    pc.write_json(args.output / "protocol.json", dict(
        independent_units={"cases": int(cases.sum()), "controls": int((~cases).sum())},
        interval="stratified participant bootstrap, conditional on fitted checkpoints and cohort",
        bootstrap_seed=42, bootstrap_draws=10000, clinical_baseline="leave one case and one control out",
        classifier="StandardScaler fitted in fold and logistic regression C=1",
    ))
    print(ci.round(4).to_string(index=False))
    print(baseline.round(4).to_string(index=False))
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
