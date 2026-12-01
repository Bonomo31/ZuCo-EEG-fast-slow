#!/usr/bin/env python3
"""Test inter-channel alignment in frozen reading and epilepsy transfer models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import paper_common as pc
from audit_epilepsy_reading_specificity import load_fold, paired_auc_test
from explain_epilepsy_transfer import DEFAULT_DATA, DEFAULT_TRANSFER
from test_epilepsy_transfer import CHANNELS, WINDOW, extract_windows, load_network, read_manifest, read_recording
from test_epilepsy_transfer import read_zuco_channels


CONDITIONS = ("intact", "shared_shift", "independent_shift")
PHASE_CONDITIONS = ("intact", "independent_shift", "random_phase")
POWER_CONDITIONS = ("intact", "global_rms", "channel_rms")


def shifted(values, shifts):
    sample = (np.arange(values.shape[-1]) - shifts[..., None]) % values.shape[-1]
    return np.take_along_axis(values, sample, axis=-1)


def randomize_phase(values, rng):
    spectrum = np.fft.rfft(values, axis=-1)
    # Keep DC and, for even windows, the real-valued Nyquist component.
    positive = spectrum[..., 1:-1 if values.shape[-1] % 2 == 0 else None]
    phase = rng.uniform(0, 2 * np.pi, size=positive.shape)
    positive[...] = np.abs(positive) * np.exp(1j * phase)
    return np.fft.irfft(spectrum, n=values.shape[-1], axis=-1).astype(values.dtype, copy=False)


def normalize_power(values, target, by_channel):
    center = values.mean(axis=-1, keepdims=True)
    centered = values - center
    axis = -1 if by_channel else (-2, -1)
    rms = np.sqrt(np.square(centered).mean(axis=axis, keepdims=True))
    gain = np.divide(target, rms, out=np.zeros_like(rms), where=rms > 0)
    return centered * gain + center


def predict(network, windows, groups, picks, mean, std, device, condition, seed, participant, repeat):
    rng = np.random.default_rng(np.random.SeedSequence([seed, participant, repeat]))
    # Shared and independent conditions use the same base shift in a window.
    offsets = rng.integers(WINDOW, size=(len(windows), 1))
    if condition == "independent_shift":
        offsets = (offsets + rng.integers(WINDOW, size=(len(windows), len(picks)))) % WINDOW
    power_test = condition in POWER_CONDITIONS[1:]
    target_rms = np.sqrt(np.square(std[picks]).mean())
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(windows), 16):
            sl = slice(start, start + 16)
            raw = windows[sl]
            if power_test:
                raw = normalize_power(raw, target_rms, by_channel=(condition == "channel_rms"))
            block = (raw - mean[picks, None]) / std[picks, None]
            if condition == "random_phase":
                block = randomize_phase(block, rng)
            elif condition in ("shared_shift", "independent_shift"):
                block = shifted(block, offsets[sl])
            tensor = np.zeros((len(block), CHANNELS, WINDOW), dtype=np.float32)
            tensor[:, picks] = block
            logits, _ = network(torch.from_numpy(tensor).to(device))
            probabilities.extend(logits.softmax(1)[:, 1].cpu().tolist())
    if not np.isfinite(probabilities).all():
        raise ValueError("Punteggi EEG non finiti.")
    if groups is None:
        return float(np.mean(probabilities))
    return float((np.bincount(groups, weights=probabilities) / np.bincount(groups)).mean())


def evaluate(network, mean, std, examples, picks, args, device, fold, domain, training):
    rows = []
    for condition in args.conditions:
        repeats = [0] if condition == "intact" or args.power_test else range(args.repeats)
        for repeat in repeats:
            for index, (subject, label, windows, groups) in enumerate(examples):
                value = predict(network, windows, groups, picks, mean, std, device,
                                condition, args.seed, index, repeat)
                rows.append(dict(domain=domain, training=training, fold=fold, condition=condition,
                                 repeat=repeat, subject=subject, positive=label, score=value))
    return rows


def clinical(args, setup, channels, picks, device):
    archive = pc.RATIO_RUN / "zuco2_loso"
    history = pd.read_csv(archive / "subjects_PROGRESS.csv")
    history = history.loc[history.task.eq("TSR") & history.model.eq(pc.RATIO) & history.source.eq("eeg")]
    history = history.set_index("split", verify_integrity=True).sort_index()
    if history.index.tolist() != list(range(1, 19)):
        raise ValueError("Attesi 18 fold clinici EEG TSR.")
    cohort = read_manifest(args.dataset)
    examples = []
    for row in cohort:
        subject = row["participant_id"]
        signal, names, rate, _ = read_recording(args.dataset / row["mat_file"], subject)
        block = extract_windows(signal[[names.index(name) for name in setup["channel_map"]]], rate,
                                setup["windows_per_participant"])
        examples.append((subject, row["clinical_label"] == "epilepsy", block * setup["amplitude_scale"], None))
    saved = pd.read_csv(args.transfer / "predictions.csv", dtype={"participant_id": str}).set_index("participant_id")
    rows, replicated = [], False
    for split, row in history.iterrows():
        folder = archive / "TSR/eeg" / f"split_{split:03d}"
        network, mean, std, digest = load_fold(folder, row.Subject, "eeg", row, device)
        batch = evaluate(network, mean, std, examples, picks, args, device, split, "epilepsy", "wpm")
        if digest == setup["checkpoint_sha256"]:
            actual = pd.DataFrame(batch).query("condition == 'intact'").set_index("subject").score
            if not np.allclose(actual, saved.pred_fast_score.reindex(actual.index), atol=2e-6, rtol=0):
                raise ValueError("Baseline clinica archiviata non riprodotta.")
            replicated = True
        rows.extend(batch)
        del network
        if args.shuffled_root is not None:
            folder = args.shuffled_root / f"split_{split:03d}"
            network, mean, std, _ = load_fold(folder, row.Subject, "eeg", row, device)
            rows.extend(evaluate(network, mean, std, examples, picks, args, device, split, "epilepsy", "shuffled_wpm"))
            del network
        print(f"Epilessia: checkpoint {split}/18.", flush=True)
    if not replicated:
        raise ValueError("Checkpoint clinico originale assente.")
    return rows


def reading(args, channels, picks, device):
    archive = pc.RATIO_RUN / "zuco2_random"
    history = pd.read_csv(archive / "subjects_PROGRESS.csv")
    history = history.loc[history.task.eq("TSR") & history.model.eq(pc.RATIO) & history.source.eq("eeg")]
    if sorted(history.split.unique()) != list(range(1, 11)):
        raise ValueError("Attesi dieci split holdout TSR EEG.")
    arrays, groups, _, cfg, _ = pc.load_zuco2("TSR", ["eeg"])
    if [name.strip().upper() for name in cfg["channel_labels"]] != channels:
        raise ValueError("Montaggi clinico e ZuCo incompatibili.")
    rows = []
    for split, frame in history.groupby("split"):
        row = frame.iloc[0]
        train, test = row.train_subjects.split(";"), row.test_subjects.split(";")
        if len(frame) != len(test) or set(test) != set(frame.Subject) or set(train) & set(test):
            raise ValueError(f"Roster non valido: split {split}.")
        folder = archive / "TSR/eeg" / f"split_{split:03d}"
        network, mean, std, _ = load_fold(folder, test[0], "eeg", row, device)
        # Lexical participant order keeps the shifts reproducible within a split.
        examples = [(s, y, arrays[s, "eeg"][:, picks], groups[s])
                    for s, y in frame.sort_values("Subject")[["Subject", "y_true"]].itertuples(index=False, name=None)]
        rows.extend(evaluate(network, mean, std, examples, picks, args, device, split, "zuco_tsr", "wpm"))
        print(f"ZuCo TSR: split {split}/10.", flush=True)
    return rows


def summarize(frame):
    if not frame.positive.isin([0, 1]).all():
        raise ValueError("Le etichette devono essere binarie (0/1).")
    frame = frame.assign(positive=frame.positive.astype(np.int8))
    keys = ["domain", "training", "fold", "condition", "repeat"]
    detail = pd.DataFrame([dict(zip(keys, key), auc=roc_auc_score(part.positive, part.score))
                           for key, part in frame.groupby(keys)])
    folds = detail.groupby(keys[:-1]).auc.mean().unstack("condition").reset_index()
    phase_test = "random_phase" in folds
    power_test = "channel_rms" in folds
    conditions = POWER_CONDITIONS if power_test else PHASE_CONDITIONS if phase_test else CONDITIONS
    if set(frame.condition) != set(conditions):
        raise ValueError("Condizioni non coerenti con il protocollo.")
    control, perturbed = conditions[1:]
    effect = "phase_drop" if phase_test else "alignment_drop"
    control_effect = "independent_shift_drop" if phase_test else "shared_shift_drop"
    if power_test:
        effect, control_effect = "additional_channel_drop", "global_drop"
    folds[effect] = folds[control] - folds[perturbed]
    folds[control_effect] = folds.intact - folds[control]
    aggregations = {key: (key, "mean") for key in (*conditions, effect, control_effect)}
    together = folds.groupby(["domain", "training"]).agg(
        folds=("fold", "size"), **aggregations,
        **{f"folds_with_{effect}": (effect, lambda col: int(col.gt(1e-12).sum()))},
    ).reset_index()
    pvalues = []
    clinical_rows = frame.loc[frame.domain.eq("epilepsy")]
    for training, subset in clinical_rows.groupby("training"):
        keys = ["fold", "repeat"]
        paired = {c: p.pivot(index=keys, columns="subject", values="score").sort_index()
                  for c, p in subset.groupby("condition")}
        p_column = "phase_permutation_p" if phase_test else "alignment_permutation_p"
        contrasts = [(control, perturbed, p_column)]
        if power_test:
            contrasts = [("intact", control, "global_p"),
                         (control, perturbed, "additional_channel_p")]
        record = dict(domain="epilepsy", training=training)
        for before, after, column in contrasts:
            first, second = paired[before], paired[after]
            if not first.index.equals(second.index) or not first.columns.equals(second.columns):
                raise ValueError("Condizioni cliniche non appaiate.")
            label = subset.drop_duplicates("subject").set_index("subject").positive.reindex(first.columns).astype(bool)
            _, _, _, record[column] = paired_auc_test(first.to_numpy(), second.to_numpy(), label.to_numpy())
        pvalues.append(record)
    if power_test:
        tests = sorted((record[column], row, column) for row, record in enumerate(pvalues)
                       for column in ("global_p", "additional_channel_p"))
        corrected = 0.0
        for rank, (p, row, column) in enumerate(tests):
            corrected = min(1.0, max(corrected, p * (len(tests) - rank)))
            pvalues[row][f"{column}_holm"] = corrected
    return detail, folds, together.merge(pd.DataFrame(pvalues), on=["domain", "training"], how="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_TRANSFER)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shuffled-root", type=Path, help="Cartella dei fold con WPM rimescolate, per il controllo clinico.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=83)
    parser.add_argument("--summarize-only", action="store_true", help="Ricalcola le AUC dal CSV già salvato.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--phase-test", action="store_true", help="Confronta disallineamento e randomizzazione di fase.")
    mode.add_argument("--power-test", action="store_true", help="Normalizza l'RMS globale o quello per elettrodo.")
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error("Servono almeno una ripetizione e un seed non negativo.")
    if args.output is None:
        name = "shared_eeg_power" if args.power_test else "shared_eeg_phase" if args.phase_test else "shared_eeg_timing"
        args.output = pc.ROOT / "runs" / name
    args.conditions = POWER_CONDITIONS if args.power_test else PHASE_CONDITIONS if args.phase_test else CONDITIONS
    if args.summarize_only:
        frame = pd.read_csv(args.output / "predictions.csv", dtype={"subject": str})
    else:
        setup = pc.read_json(args.transfer / "summary.json")
        if setup["model"] != pc.RATIO or len(setup["channel_map"]) != 19:
            raise ValueError("Atteso il transfer RatioWaveNet sui 19 canali.")
        channels = read_zuco_channels(Path(setup["zuco_config"]))
        picks = np.array([channels.index(ch) for ch in setup["channel_map"].values()])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rows = clinical(args, setup, channels, picks, device)
        rows.extend(reading(args, channels, picks, device))
        frame = pd.DataFrame(rows)
        frame["positive"] = frame.positive.astype(np.int8)
        pc.write_csv(args.output / "predictions.csv", frame)
        pc.write_json(args.output / "protocol.json", dict(seed=args.seed, repeats=1 if args.power_test else args.repeats,
                      conditions=args.conditions,
                      power_target="RMS of archived training scaler SDs on the 19 channels" if args.power_test else None,
                      power_centering="preserve per-channel temporal mean" if args.power_test else None,
                      channels=setup["channel_map"], window_samples=WINDOW,
                      clinical_anchor_sha256=setup["checkpoint_sha256"],
                      shuffled_root=str(args.shuffled_root.resolve()) if args.shuffled_root else None))
    detail, folds, summary = summarize(frame)
    pc.write_csv(args.output / "auc_by_repeat.csv", detail)
    pc.write_csv(args.output / "fold_metrics.csv", folds)
    pc.write_csv(args.output / "summary.csv", summary)
    print(summary.round(4).to_string(index=False))
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
