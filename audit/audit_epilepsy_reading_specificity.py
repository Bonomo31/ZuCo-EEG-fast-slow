#!/usr/bin/env python3
"""Compare paired ZuCo EEG/noise checkpoints on the existing epilepsy cohort."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

import paper_common as pc
from explain_epilepsy_transfer import DEFAULT_DATA, DEFAULT_TRANSFER, score
from models.ratiowavenet_rdwt import RatioWaveNetRDWT
from test_epilepsy_transfer import (
    CHANNELS, WINDOW, extract_windows, read_manifest, read_recording, read_zuco_channels,
)


def load_fold(folder, subject, source, row, device):
    checkpoint = folder / f"{subject}.pt"
    marker = pc.read_json(folder / f"{subject}_COMPLETE.json")
    digest = pc.engine.sha(checkpoint)
    if marker["checkpoint_sha256"] != digest:
        raise ValueError(f"Checkpoint alterato: {checkpoint}")
    state = pc.common.load_checkpoint(checkpoint)
    if (state["model"] != pc.RATIO or state["source"] != source
            or state["training_subjects"] != row.train_subjects.split(";")
            or not np.isclose(state["threshold_wpm"], row.threshold_wpm)
            or not np.isclose(state["lr"], row.learning_rate_selected)
            or state["epochs"] != row.epochs_selected):
        raise ValueError(f"Checkpoint incompatibile con il fold: {checkpoint}")
    model = RatioWaveNetRDWT(CHANNELS, WINDOW)
    model.load_state_dict(state["state_dict"], strict=True)
    mean = np.asarray(state["mean"], dtype=np.float32).reshape(CHANNELS)
    std = np.asarray(state["std"], dtype=np.float32).reshape(CHANNELS)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or not (std > 0).all():
        raise ValueError(f"Scaler non valido: {checkpoint}")
    return model.to(device).eval(), mean, std, digest


def paired_auc_test(eeg, noise, affected):
    n_cases = int(affected.sum())
    n_controls = len(affected) - n_cases
    if eeg.shape != noise.shape or eeg.shape[1] != len(affected) or min(n_cases, n_controls) == 0:
        raise ValueError("Predizioni appaiate e gruppi clinici non coerenti.")
    eeg_ranks = rankdata(eeg, axis=1)
    noise_ranks = rankdata(noise, axis=1)
    offset = n_cases * (n_cases + 1) / 2
    scale = n_cases * n_controls
    eeg_auc = (eeg_ranks[:, affected].sum(axis=1) - offset) / scale
    noise_auc = (noise_ranks[:, affected].sum(axis=1) - offset) / scale
    rank_delta = (eeg_ranks - noise_ranks).mean(axis=0)
    assignments = np.asarray(list(combinations(range(len(affected)), n_cases)))
    null = rank_delta[assignments].sum(axis=1) / scale
    delta = float((eeg_auc - noise_auc).mean())
    return eeg_auc, noise_auc, delta, float(np.mean(null >= delta - 1e-12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_TRANSFER)
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/epilepsy_reading_specificity")
    args = parser.parse_args()
    setup = pc.read_json(args.transfer / "summary.json")
    if setup["model"] != pc.RATIO:
        raise ValueError("Atteso il transfer originale di RatioWaveNet.")
    channels = read_zuco_channels(Path(setup["zuco_config"]))
    active = setup["channel_map"]
    picks = [channels.index(ch) for ch in active.values()]
    style = pc.RATIO_RUN / "zuco2_loso"
    archive = pd.read_csv(style / "subjects_PROGRESS.csv")
    archive = archive.loc[archive.task.eq("TSR") & archive.model.eq(pc.RATIO)]
    paired_fields = ["Subject", "train_subjects", "test_subjects", "threshold_wpm",
                     "learning_rate_selected", "epochs_selected"]
    eeg = archive.loc[archive.source.eq("eeg")].set_index("split", verify_integrity=True).sort_index()
    noise = archive.loc[archive.source.eq("noise")].set_index("split", verify_integrity=True).sort_index()
    if eeg.index.tolist() != list(range(1, 19)) or not eeg[paired_fields].equals(noise[paired_fields]):
        raise ValueError("Attesi i 18 fold TSR appaiati EEG/rumore.")
    # Checkpoint availability is checked before reading the clinical EEG.
    for split, row in eeg.iterrows():
        for source in ("eeg", "noise"):
            path = style / "TSR" / source / f"split_{split:03d}" / f"{row.Subject}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint archiviato assente: {path}")

    cohort = pd.DataFrame(read_manifest(args.dataset))
    affected = cohort.clinical_label.eq("epilepsy").to_numpy()
    windows = []
    for person in cohort.itertuples(index=False):
        signal, labels, rate, _ = read_recording(args.dataset / person.mat_file, person.participant_id)
        filtered = extract_windows(signal[[labels.index(label) for label in active]], rate,
                                   setup["windows_per_participant"])
        windows.append(filtered * setup["amplitude_scale"])
    saved = pd.read_csv(args.transfer / "predictions.csv", dtype={"participant_id": str})
    saved = saved.set_index("participant_id").reindex(cohort.participant_id)
    if not saved.clinical_label.to_numpy().tolist() == cohort.clinical_label.tolist():
        raise ValueError("Etichette del transfer originale discordanti.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scores = {"eeg": [], "noise": []}
    records = []
    anchor = None
    for split, row in eeg.iterrows():
        for source in scores:
            folder = style / "TSR" / source / f"split_{split:03d}"
            model, mean, std, digest = load_fold(folder, row.Subject, source, row, device)
            values = []
            for block in windows:
                tensor = np.zeros((len(block), CHANNELS, WINDOW), dtype=np.float32)
                tensor[:, picks] = (block - mean[picks, None]) / std[picks, None]
                values.append(score(model, tensor, device))
            scores[source].append(values)
            if source == "eeg" and digest == setup["checkpoint_sha256"]:
                if not np.allclose(values, saved.pred_fast_score, atol=2e-6, rtol=0):
                    raise ValueError("I punteggi del checkpoint originale non sono riprodotti.")
                anchor = split
            records.extend(dict(split=int(split), source=source, checkpoint_sha256=digest,
                                participant_id=identifier, clinical_label=label, fast_score=value)
                           for identifier, label, value in zip(cohort.participant_id, cohort.clinical_label, values))
            del model
        print(f"Fold {split}/18: EEG e rumore completati.", flush=True)
    if anchor is None:
        raise ValueError("Il checkpoint del risultato originale non appartiene ai fold TSR archiviati.")
    eeg_auc, noise_auc, delta, p = paired_auc_test(np.asarray(scores["eeg"]), np.asarray(scores["noise"]), affected)
    folds = pd.DataFrame(dict(split=eeg.index, auc_eeg=eeg_auc, auc_noise=noise_auc))
    folds["delta"] = folds.auc_eeg - folds.auc_noise
    summary = dict(mean_auc_eeg=float(eeg_auc.mean()), mean_auc_noise=float(noise_auc.mean()),
                   mean_delta=float(delta), participant_permutation_p=p, original_split=int(anchor),
                   original_auc_eeg=float(folds.loc[folds.split.eq(anchor), "auc_eeg"].iloc[0]),
                   original_auc_noise=float(folds.loc[folds.split.eq(anchor), "auc_noise"].iloc[0]))
    pc.write_csv(args.output / "predictions.csv", records)
    pc.write_csv(args.output / "folds.csv", folds)
    pc.write_json(args.output / "summary.json", summary)
    print(folds.round(4).to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
