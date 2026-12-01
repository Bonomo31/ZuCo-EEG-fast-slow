#!/usr/bin/env python3
"""Compare matched spectral and RatioWaveNet transfers under EEG re-referencing."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import paper_common as pc
from audit_clinical_revision import concordance, confidence_intervals
from audit_eeg_power_topography import rereference
from audit_spectral_transfer import COMMON_NAMES, spectral_features
from explain_epilepsy_transfer import DEFAULT_DATA, DEFAULT_TRANSFER, score
from run_ratiowavenet_rdwt_zuco import bind
from test_epilepsy_transfer import CHANNELS, WINDOW, extract_windows, load_network, read_manifest, read_recording, read_zuco_channels

REFERENCES = ("recorded", "shared_average")
TASK = "TSR"


class EmbedChannels:
    """Expand only the requested windows to the archived model's input shape."""
    def __init__(self, data, picks):
        self.data = data
        self.picks = picks

    def __len__(self):
        return len(self.data)

    def __getitem__(self, item):
        small = self.data[item]
        result = np.zeros((*small.shape[:-2], CHANNELS, WINDOW), dtype=np.float32)
        result[..., self.picks, :] = small
        return result


def amplitude_targets(profiles, train, features):
    # Assign the largest training WPM values to the largest signal amplitudes.
    # Only their assignment changes, keeping threshold and class counts fixed.
    reference = profiles.set_index("Subject").reading_wpm
    ordering = sorted(train, key=lambda s: (features[s].mean(), s))
    fake = pd.Series(np.sort(reference.loc[train].to_numpy()), index=ordering)
    return profiles.assign(reading_wpm=profiles.Subject.map(fake).fillna(profiles.reading_wpm))


def evaluate_reference(args, reference, raw, groups, profiles, history, subjects, clinical, labels, picks):
    reading = {s: rereference(x, reference) for s, x in raw.items()}
    patient = [rereference(x, reference) for x in clinical]
    features = {s: spectral_features(x, groups[s])["total_power"] for s, x in reading.items()}
    patient_features = np.stack([spectral_features(x)["total_power"] for x in patient])
    arrays = {(s, "eeg"): EmbedChannels(x, picks) for s, x in reading.items()}
    records, predictions = [], []
    for seed in args.seeds:
        for split, part in history.groupby("split"):
            prior = part.iloc[0]
            train, test = prior.train_subjects.split(";"), prior.test_subjects.split(";")
            if (len(test) != len(part) or set(test) != set(part.Subject)
                    or set(train) & set(test) or set(train + test) != set(profiles.Subject)
                    or part[["train_subjects", "test_subjects", "threshold_wpm",
                             "learning_rate_selected", "epochs_selected"]].nunique().ne(1).any()):
                raise ValueError(f"Roster storico incoerente per split {split}.")
            first = test[0]
            cutoff = profiles.set_index("Subject").loc[train, "reading_wpm"].median()
            if not np.isclose(cutoff, prior.threshold_wpm):
                raise ValueError(f"Soglia WPM incoerente per split {split}.")
            plan = dict(train_subjects=train, test_subjects=test, threshold_wpm=prior.threshold_wpm, split=int(split))
            for target in args.targets:
                training = profiles if target == "wpm" else amplitude_targets(profiles, train, features)
                training_labels = training.set_index("Subject").loc[train, "reading_wpm"].ge(cutoff)
                spectral = make_pipeline(StandardScaler(), LogisticRegression(C=1))
                spectral.fit(np.stack([features[s] for s in train]), training_labels)
                spectral_reading = spectral.decision_function(np.stack([features[s] for s in test]))
                spectral_patient = spectral.decision_function(patient_features)
                directory = args.output / reference / f"seed_{seed}" / target / f"split_{split:03d}"
                directory.mkdir(parents=True, exist_ok=True)
                checkpoint = directory / f"{first}.pt"
                marker = directory / f"{first}_COMPLETE.json"
                if not marker.is_file():
                    print(f"{reference}/{target}/seed {seed}: split {split}/10, training.", flush=True)
                    subset = training.loc[training.Subject.isin([*train, first])]
                    if [s for s in subset.Subject if s != first] != train:
                        raise ValueError("Ordine dei lettori di training diverso dal benchmark.")
                    with pc.model_context([pc.RATIO]):
                        pc.engine.run_fold(arrays, groups, subset, pc.RATIO, "eeg", first, prior, None, directory,
                                           SimpleNamespace(epoch_cap=100, batch_size=16), math.inf,
                                           int(split) - 1 + 100 * seed)
                if pc.read_json(marker)["checkpoint_sha256"] != pc.engine.sha(checkpoint):
                    raise ValueError(f"Checkpoint incoerente: {checkpoint}")
                with pc.model_context([pc.RATIO]):
                    reading_rows = pc.common.evaluate_group(checkpoint, arrays, groups, profiles, plan,
                                                            pc.RATIO, "eeg", None)
                network, mean, std, _ = load_network(checkpoint, None, subjects, args.device)
                ratio_patient = [score(network, (EmbedChannels(x, picks)[:] - mean[:, None]) / std[:, None],
                                       args.device) for x in patient]
                del network
                reading_truth = [row["y_true"] for row in reading_rows]
                archived_truth = part.set_index("Subject").loc[test, "y_true"].tolist()
                if reading_truth != archived_truth:
                    raise ValueError("Etichette ZuCo di valutazione diverse dall'archivio.")
                for model, zuco, epilepsy in (
                    ("RatioWaveNet", [row["pred_prob"] for row in reading_rows], ratio_patient),
                    ("total_power", spectral_reading, spectral_patient),
                ):
                    fields = dict(reference=reference, seed=seed, split=int(split), target=target, model=model)
                    records.append(dict(**fields, zuco_auc=roc_auc_score(reading_truth, zuco),
                                        clinical_auc=roc_auc_score(labels, epilepsy)))
                    predictions.append((fields, np.asarray(epilepsy)))
    return records, predictions


def reports(records, predictions, labels):
    detail = pd.DataFrame(records)
    by_seed = detail.groupby(["reference", "seed", "target", "model"])[["zuco_auc", "clinical_auc"]].mean()
    variability = by_seed.groupby(["reference", "target", "model"]).agg(
        seeds=("clinical_auc", "size"), clinical_mean=("clinical_auc", "mean"),
        clinical_seed_sd=("clinical_auc", "std"), clinical_seed_min=("clinical_auc", "min"),
        clinical_seed_max=("clinical_auc", "max"), zuco_mean=("zuco_auc", "mean"),
    )
    folded = detail.groupby(["reference", "target", "model"]).clinical_auc.std().rename("clinical_fold_seed_sd")
    variability = variability.join(folded).reset_index()
    matrices = {}
    for fields, values in predictions:
        name = "/".join(fields[key] for key in ("reference", "target", "model"))
        matrices.setdefault(name, []).append(values)
    matrices = {name: concordance(np.stack(values), labels).mean(axis=0) for name, values in matrices.items()}
    contrasts = {}
    for name, matrix in matrices.items():
        ref, target, model = name.split("/")
        baseline = f"{ref}/{target}/total_power"
        if model == "RatioWaveNet" and baseline in matrices:
            contrasts[f"{ref}/{target}/ratio_minus_power"] = matrix - matrices[baseline]
        amplitude = f"{ref}/amplitude/{model}"
        if target == "wpm" and amplitude in matrices:
            contrasts[f"{ref}/{model}/wpm_minus_amplitude"] = matrix - matrices[amplitude]
        common = f"shared_average/{target}/{model}"
        if ref == "recorded" and common in matrices:
            contrasts[f"{target}/{model}/recorded_minus_shared_average"] = matrix - matrices[common]
    return detail, by_seed.reset_index(), variability, pd.DataFrame(confidence_intervals({**matrices, **contrasts}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_TRANSFER)
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/reference_transfer_revision")
    parser.add_argument("--references", nargs="+", choices=REFERENCES, default=REFERENCES)
    parser.add_argument("--targets", nargs="+", choices=["wpm", "amplitude"], default=["wpm"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0], help="Indici per i seed di training, es. 0 1 2.")
    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if min(args.seeds) < 0 or any(len(set(x)) != len(x) for x in (args.seeds, args.targets, args.references)):
        parser.error("Le opzioni devono essere univoche e i seed non negativi.")
    setup = pc.read_json(args.transfer / "summary.json")
    channels = read_zuco_channels(Path(setup["zuco_config"]))
    mapping = setup["channel_map"]
    if set(mapping) != set(COMMON_NAMES):
        raise ValueError("Attesi i 19 canali del transfer originario.")
    picks = [channels.index(mapping[c]) for c in COMMON_NAMES]
    archive = pc.RATIO_RUN / "zuco2_random" / "subjects_PROGRESS.csv"
    history = pd.read_csv(archive)
    history = history.loc[history.task.eq(TASK) & history.model.eq(pc.RATIO) & history.source.eq("eeg")]
    if sorted(history.split.unique()) != list(range(1, 11)):
        raise ValueError("Attesi i dieci split TSR archiviati.")
    arrays, groups, profiles, cfg, binding = pc.load_zuco2(TASK, ["eeg"])
    if [name.upper() for name in cfg["channel_labels"]] != channels:
        raise ValueError("Montaggi ZuCo e clinico incompatibili.")
    raw = {s: arrays[s, "eeg"][:, picks] for s in profiles.Subject}
    del arrays
    cohort = read_manifest(args.dataset)
    labels = np.array([row["clinical_label"] == "epilepsy" for row in cohort])
    patient, digests = [], {}
    for row in cohort:
        path = args.dataset / row["mat_file"]
        signal, names, rate, _ = read_recording(path, row["participant_id"])
        patient.append(extract_windows(signal[[names.index(c) for c in COMMON_NAMES]], rate,
                                       setup["windows_per_participant"]) * setup["amplitude_scale"])
        digests[row["participant_id"]] = pc.engine.sha(path)
    bind(args.output / "protocol.json", dict(
        zuco_inputs=binding, clinical_files=digests, archived_splits_sha256=pc.engine.sha(archive),
        clinical_setup_sha256=pc.engine.sha(args.transfer / "summary.json"),
        script_sha256=pc.engine.sha(Path(__file__)), engine_sha256=pc.engine.sha(Path(pc.engine.__file__)),
        channels=list(COMMON_NAMES), seed_formula="42 + 100*(split-1+100*seed_index) + 99",
        matched_training="19 channels; training and test use same reference; no clinical tuning",
    ))
    records, predictions = [], []
    for reference in args.references:
        detail, scores = evaluate_reference(args, reference, raw, groups, profiles, history, channels,
                                            patient, labels, picks)
        records.extend(detail)
        predictions.extend(scores)
        tables = reports(records, predictions, labels)
        for name, table in zip(("fold_metrics", "seed_metrics", "summary", "clinical_ci"), tables):
            pc.write_csv(args.output / f"{name}.csv", table)
    print(tables[2].round(4).to_string(index=False))
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
