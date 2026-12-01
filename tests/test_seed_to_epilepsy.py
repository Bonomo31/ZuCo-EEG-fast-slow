#!/usr/bin/env python3
"""Compare frozen SEED valence scores in the epilepsy and control cohorts."""
import argparse
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from test_epilepsy_transfer import DEFAULT_DATA, extract_windows, read_manifest, read_recording
from test_seed_to_zuco import MODELS, fit, mean_probabilities
from test_seed_transfer import COMMON_MAP, EMOTIONS, prepare_windows, seed_inputs


ROOT = Path(__file__).resolve().parent


def profile_test(profiles, affected):
    n_cases = int(affected.sum())
    n_controls = len(affected) - n_cases
    if min(n_cases, n_controls) < 1:
        raise ValueError("Servono casi e controlli.")
    groups = np.asarray(list(combinations(range(len(affected)), n_cases)))
    sums = profiles[groups].sum(axis=1)
    null_delta = sums / n_cases - (profiles.sum(axis=0) - sums) / n_controls
    delta = profiles[affected].mean(axis=0) - profiles[~affected].mean(axis=0)
    distance = float(np.linalg.norm(delta))
    null = np.linalg.norm(null_delta, axis=1)
    return delta, distance, null


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="SEED preprocessed.")
    parser.add_argument("--epilepsy", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/seed_to_epilepsy")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--windows", type=int, default=24)
    args = parser.parse_args()
    if min(args.epochs, args.windows) < 1:
        parser.error("Epoche e finestre devono essere positive.")
    sessions, labels, indices, _ = seed_inputs(args.data, None)
    cohort = pd.DataFrame(read_manifest(args.epilepsy))
    affected = cohort.clinical_label.eq("epilepsy").to_numpy()
    windows = []
    for person in cohort.itertuples(index=False):
        signal, channels, rate, _ = read_recording(args.epilepsy / person.mat_file, person.participant_id)
        windows.append(extract_windows(signal[[channels.index(name) for name in COMMON_MAP]], rate, args.windows))
    # Use channel positions from the same ZuCo montage used by the previous transfer.
    montage = pd.read_csv(ROOT / "metadata/ZuCo2_channels_HydroCel129_template.csv").sort_values("channel_index")
    if montage.channel_index.tolist() != list(range(105)):
        raise ValueError("Ordine dei canali del montaggio non valido.")
    channels = montage.label.str.upper().tolist()
    picks = [channels.index(name) for name in COMMON_MAP.values()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    summary = []
    with TemporaryDirectory(dir=args.output) as tmp:
        cache, meta = prepare_windows(sessions, indices, args.windows, Path(tmp) / "seed.npy")
        clip_id = meta["clip"].to_numpy() - 1
        y = labels[clip_id]
        shuffled = np.random.default_rng(73).permutation(labels)[clip_id]
        held_clips = [int(np.flatnonzero(labels == val)[0]) for val in range(3)]
        held_people = meta.subject.isin([5, 10, 15]).to_numpy()
        held_stimuli = np.isin(clip_id, held_clips)
        train = np.flatnonzero(~held_people & ~held_stimuli)
        test = np.flatnonzero(held_people & held_stimuli)
        for name in MODELS:
            model, mean, std = fit(name, cache, train, y, args.epochs, device, picks)
            prediction = [mean_probabilities(model, cache[i], mean, std, device).argmax() for i in test]
            seed_ba = balanced_accuracy_score(y[test], prediction)
            del model
            print(f"{name}: BA su persone e clip SEED escluse = {seed_ba:.3f}", flush=True)
            report, differences = cohort[["participant_id", "clinical_label"]].copy(), {}
            for condition, target, epochs in (
                ("valence", y, args.epochs), ("untrained", y, 0), ("shuffled", shuffled, args.epochs)
            ):
                print(f"{name}: {condition}", flush=True)
                model, mean, std = fit(name, cache, np.arange(len(cache)), target, epochs, device, picks)
                probs = np.array([mean_probabilities(model, x, mean, std, device) for x in windows])
                del model
                if not np.isfinite(probs).all():
                    raise ValueError(f"Punteggi non finiti per {name}/{condition}.")
                delta, distance, null = profile_test(probs, affected)
                differences[condition] = (distance, null)
                row = dict(model=name, condition=condition, seed_heldout_ba=seed_ba, profile_distance=distance,
                           exact_p=float(np.mean(null >= distance - 1e-12)))
                for i, emotion in enumerate(EMOTIONS):
                    row[f"case_minus_control_{emotion}"] = delta[i]
                    report[f"{condition}_{emotion}"] = probs[:, i]
                summary.append(row)
            for row in summary[-2:]:
                a, null_a = differences["valence"]
                b, null_b = differences[row["condition"]]
                row["valence_minus_control_distance"] = a - b
                row["paired_p"] = float(np.mean(null_a - null_b >= a - b - 1e-12))
            report.to_csv(args.output / f"{name}_participants.csv", index=False)
    table = pd.DataFrame(summary)
    for source, destination, selection in (
        ("exact_p", "valence_p_holm", table.condition.eq("valence")),
        ("paired_p", "paired_p_holm", table.condition.ne("valence")),
    ):
        p = table.loc[selection, source].sort_values()
        table[destination] = (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    table.to_csv(args.output / "comparison.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
