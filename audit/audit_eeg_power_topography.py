#!/usr/bin/env python3
"""Compare signed spatial EEG-power contrasts across reading and epilepsy groups."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import paper_common as pc
from audit_spectral_transfer import COMMON_NAMES, calculate, spectral_features, summary
from explain_epilepsy_transfer import DEFAULT_DATA, DEFAULT_TRANSFER
from test_epilepsy_transfer import extract_windows, read_manifest, read_recording, read_zuco_channels


REFERENCES = ("recorded", "shared_average", "shared_median")
SEEDS = (73, 83, 97, 101, 109)


def rereference(windows, reference):
    if reference == "shared_average":
        return windows - windows.mean(axis=1, keepdims=True)
    if reference == "shared_median":
        return windows - np.median(windows, axis=1, keepdims=True)
    if reference != "recorded":
        raise ValueError(f"Riferimento sconosciuto: {reference}")
    return windows


def relative_topography(log_power):
    return log_power - log_power.mean(axis=-1, keepdims=True)


def compare_topographies(reading, clinical, affected):
    n = int(affected.sum())
    if not 0 < n < len(affected) or np.linalg.norm(reading) == 0:
        raise ValueError("Contrasto di lettura o gruppi clinici insufficienti.")
    indices = np.array(list(combinations(range(len(affected)), n)))
    aggregate = clinical[indices].sum(axis=1)
    null = aggregate / n - (clinical.sum(0) - aggregate) / (len(clinical) - n)
    observed = clinical[affected].mean(0) - clinical[~affected].mean(0)
    projected = null @ (reading / np.linalg.norm(reading))
    statistic = float(observed @ (reading / np.linalg.norm(reading)))
    magnitude = float(np.linalg.norm(observed))
    # A signed projection tests same-direction effects and preserves their magnitude.
    p = float(np.mean(projected >= statistic - 1e-12))
    return observed, statistic, magnitude, (statistic / magnitude if magnitude > 0 else np.nan), p


def run(args):
    setup = pc.read_json(args.transfer / "summary.json")
    active = setup["channel_map"]
    channels = read_zuco_channels(Path(setup["zuco_config"]))
    if set(active) != set(COMMON_NAMES):
        raise ValueError("Attesi i 19 canali del transfer originale.")
    picks = [channels.index(active[ch]) for ch in COMMON_NAMES]
    arrays, groups, profiles, cfg, _ = pc.load_zuco2("TSR", ["eeg"])
    if [name.strip().upper() for name in cfg["channel_labels"]] != channels:
        raise ValueError("Ordine dei canali diverso fra ZuCo e transfer.")
    archive = pc.RATIO_RUN / "zuco2_random" / "subjects_PROGRESS.csv"
    history = pd.read_csv(archive)
    history = history.loc[history.task.eq("TSR") & history.source.eq("eeg") & history.model.eq(pc.RATIO)]
    if sorted(history.split.unique()) != list(range(1, 11)):
        raise ValueError("Attesi i dieci split holdout TSR.")
    cohort = read_manifest(args.dataset)
    affected = np.array([row["clinical_label"] == "epilepsy" for row in cohort])
    clinical_windows, metadata = [], []
    for row in cohort:
        subject = row["participant_id"]
        signal, names, rate, reference = read_recording(args.dataset / row["mat_file"], subject)
        block = extract_windows(signal[[names.index(name) for name in COMMON_NAMES]], rate,
                                setup["windows_per_participant"])
        clinical_windows.append(block * setup["amplitude_scale"])
        metadata.append(dict(participant=subject, diagnosis=row["clinical_label"],
                             raw_reference=reference, raw_sampling_hz=rate,
                             raw_epochs=signal.shape[2], raw_samples_per_epoch=signal.shape[1]))
    pc.write_csv(args.output / "clinical_acquisition.csv", metadata)
    comparisons, regions, transfers, subject_rows = [], [], [], []
    for ref in REFERENCES:
        reading_features = {
            subject: spectral_features(rereference(arrays[subject, "eeg"][:, picks], ref), groups[subject])
            for subject in profiles.Subject
        }
        clinical_features = [spectral_features(rereference(block, ref)) for block in clinical_windows]
        reading_power = pd.DataFrame.from_dict({
            subject: relative_topography(features["total_power"]) for subject, features in reading_features.items()
        }, orient="index", columns=COMMON_NAMES)
        clinical_power = relative_topography(np.stack([r["total_power"] for r in clinical_features]))
        split_contrasts = []
        for _, fold in history.groupby("split"):
            group = reading_power.loc[fold.Subject].to_numpy()
            fast = fold.y_true.to_numpy(dtype=bool)
            split_contrasts.append(group[fast].mean(0) - group[~fast].mean(0))
        reading = np.mean(split_contrasts, axis=0)
        observed, projection, norm, cosine, p = compare_topographies(reading, clinical_power, affected)
        comparisons.append(dict(reference=ref, signed_overlap=projection,
                                reading_norm=np.linalg.norm(reading), clinical_norm=norm,
                                cosine_similarity=cosine, p=p))
        regions.extend(dict(reference=ref, electrode=ch, fast_minus_slow=reading[i],
                            epilepsy_minus_control=observed[i]) for i, ch in enumerate(COMMON_NAMES))
        subject_rows.extend(dict(reference=ref, participant=row["participant_id"],
                                 diagnosis=row["clinical_label"], **dict(zip(COMMON_NAMES, powers)))
                            for row, powers in zip(cohort, clinical_power))
        scores, folds, _ = calculate(reading_features, clinical_features, history, profiles, affected, SEEDS)
        transfers.append(summary(scores, folds, affected).assign(reference=ref))
        print(f"Riferimento {ref}: confronto completato.", flush=True)
    table = pd.DataFrame(comparisons)
    ordered = table.p.sort_values()
    table["p_holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    scores = pd.concat(transfers, ignore_index=True)
    pc.write_csv(args.output / "topography_summary.csv", table)
    pc.write_csv(args.output / "electrode_contrasts.csv", regions)
    pc.write_csv(args.output / "clinical_topographies.csv", subject_rows)
    pc.write_csv(args.output / "transfer_by_reference.csv", scores)
    pc.write_json(args.output / "protocol.json", dict(
        references=REFERENCES, electrodes=list(COMMON_NAMES),
        primary_reference="shared_average", gain_control="center log total power across the 19 channels",
        primary_test="one-sided participant permutation of signed clinical projection on ZuCo held-out contrast",
        training_shuffle_seeds=SEEDS,
    ))
    print(table.round(4).to_string(index=False))
    print(scores.loc[scores.view.eq("total_power")].round(4).to_string(index=False))
    print(f"Risultati: {args.output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_TRANSFER)
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/eeg_power_topography")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
