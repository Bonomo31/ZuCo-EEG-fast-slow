#!/usr/bin/env python3
"""Test clinical transfer after shuffling ZuCo WPM among training readers."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import paper_common as pc
from audit_epilepsy_reading_specificity import paired_auc_test
from explain_epilepsy_transfer import DEFAULT_DATA, DEFAULT_TRANSFER, score
from run_ratiowavenet_rdwt_zuco import bind
from test_epilepsy_transfer import CHANNELS, WINDOW, extract_windows, load_network, read_manifest, read_recording


def shuffled_profiles(profiles, train, seed, split):
    values = profiles.set_index("Subject").reading_wpm.loc[train]
    cutoff = values.median()
    labels = values.to_numpy() >= cutoff
    rng = np.random.default_rng(np.random.SeedSequence([seed, split]))
    permuted = rng.permutation(values.to_numpy())
    while np.array_equal(permuted >= cutoff, labels):
        permuted = rng.permutation(values.to_numpy())
    result = profiles.copy()
    result["reading_wpm"] = result.Subject.map(pd.Series(permuted, index=train)).fillna(result.reading_wpm)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_TRANSFER)
    parser.add_argument("--reference", type=Path, default=pc.ROOT / "runs/epilepsy_reading_specificity/predictions.csv")
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/epilepsy_shuffled_wpm")
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed deve essere non negativo.")
    archive = pc.RATIO_RUN / "zuco2_loso" / "subjects_PROGRESS.csv"
    history = pd.read_csv(archive)
    history = history.loc[history.task.eq("TSR") & history.source.eq("eeg") & history.model.eq(pc.RATIO)]
    history = history.set_index("split", verify_integrity=True).sort_index()
    if history.index.tolist() != list(range(1, 19)):
        raise ValueError("Attesi i 18 fold originali di RatioWaveNet su ZuCo TSR.")
    setup = pc.read_json(args.transfer / "summary.json")
    arrays, groups, profiles, cfg, binding = pc.load_zuco2("TSR", ["eeg"])
    channels = [name.upper() for name in cfg["channel_labels"]]
    picks = [channels.index(ch) for ch in setup["channel_map"].values()]
    cohort = pd.DataFrame(read_manifest(args.dataset))
    affected = cohort.clinical_label.eq("epilepsy").to_numpy()
    reference = pd.read_csv(args.reference, dtype={"participant_id": str})
    reference = reference.loc[reference.source.eq("eeg")]
    original = reference.pivot(index="split", columns="participant_id", values="fast_score")
    identifiers = cohort.participant_id.tolist()
    if not set(original.columns) == set(identifiers) or not original.index.equals(history.index):
        raise ValueError("Predizioni cliniche originali incomplete.")
    if not reference.clinical_label.eq(reference.participant_id.map(
        cohort.set_index("participant_id").clinical_label
    )).all():
        raise ValueError("Etichette cliniche discordanti dal riferimento.")
    original = original[identifiers].to_numpy()
    if not np.isfinite(original).all():
        raise ValueError("Punteggi di riferimento non finiti.")
    windows = []
    for person in cohort.itertuples(index=False):
        signal, labels, rate, _ = read_recording(args.dataset / person.mat_file, person.participant_id)
        block = extract_windows(signal[[labels.index(label) for label in setup["channel_map"]]], rate,
                                setup["windows_per_participant"])
        windows.append(block * setup["amplitude_scale"])

    output = args.output / f"seed_{args.seed}"
    bind(output / "protocol.json", dict(seed=args.seed, eeg=binding, archive_sha256=pc.engine.sha(archive),
         clinical_reference_sha256=pc.engine.sha(args.reference), engine_sha256=pc.engine.sha(Path(pc.engine.__file__)),
         transfer_summary_sha256=pc.engine.sha(args.transfer / "summary.json"),
         script_sha256=pc.engine.sha(Path(__file__))))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shuffled_scores = []
    for split, prior in history.iterrows():
        subject = prior.Subject
        train = [s for s in profiles.Subject if s != subject]
        if train != prior.train_subjects.split(";") or not np.isclose(
            profiles.loc[profiles.Subject.isin(train), "reading_wpm"].median(), prior.threshold_wpm
        ):
            raise ValueError(f"Fold {split} incompatibile con le etichette originali.")
        permuted = shuffled_profiles(profiles, train, args.seed, split)
        folder = output / f"split_{split:03d}"
        folder.mkdir(exist_ok=True)
        marker = folder / f"{subject}_COMPLETE.json"
        checkpoint = folder / f"{subject}.pt"
        if not marker.is_file():
            roster = profiles.merge(permuted, on="Subject", suffixes=("_original", "_shuffled"))
            roster.loc[roster.Subject.isin(train)].to_csv(folder / "training_labels.csv", index=False)
            print(f"Split {split}/18: training con etichette rimescolate.", flush=True)
            with pc.model_context([pc.RATIO]):
                pc.engine.run_fold(arrays, groups, permuted, pc.RATIO, "eeg", subject, prior, None, folder,
                                   SimpleNamespace(epoch_cap=100, batch_size=16), math.inf, split - 1)
        if pc.read_json(marker)["checkpoint_sha256"] != pc.engine.sha(checkpoint):
            raise ValueError(f"Checkpoint non corrispondente: {checkpoint}")
        model, mean, std, actual = load_network(checkpoint, None, channels, device)
        if actual != pc.RATIO:
            raise ValueError(f"Atteso RatioWaveNet: {checkpoint}")
        values = []
        for block in windows:
            tensor = np.zeros((len(block), CHANNELS, WINDOW), dtype=np.float32)
            tensor[:, picks] = (block - mean[picks, None]) / std[picks, None]
            values.append(score(model, tensor, device))
        del model
        shuffled_scores.append(values)
    shuffled = np.asarray(shuffled_scores)
    auc_true, auc_shuffled, delta, p = paired_auc_test(original, shuffled, affected)
    folds = pd.DataFrame(dict(split=history.index, auc_true=auc_true, auc_shuffled=auc_shuffled))
    folds["delta"] = folds.auc_true - folds.auc_shuffled
    participants = pd.DataFrame(shuffled, columns=identifiers, index=history.index)
    pc.write_csv(output / "folds.csv", folds)
    pc.write_csv(output / "shuffled_clinical_scores.csv", participants.reset_index())
    summary = dict(auc_true=float(auc_true.mean()), auc_shuffled=float(auc_shuffled.mean()),
                   delta_auc=delta, participant_permutation_p=p, seed=args.seed)
    pc.write_json(output / "summary.json", summary)
    print(folds.round(4).to_string(index=False))
    print(summary)
    print(f"Risultati: {output.resolve()}")


if __name__ == "__main__":
    main()
