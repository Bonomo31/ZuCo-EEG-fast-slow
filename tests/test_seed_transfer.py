#!/usr/bin/env python3
"""Test whether frozen ZuCo fast/slow EEG scores track SEED film valence."""

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.io import loadmat
import torch

from models.benchmark_registry import GRAPH_MODELS
from test_epilepsy_transfer import CHANNELS, THRESHOLD, WINDOW, extract_windows, load_network, read_zuco_channels
from test_genet_transfer import COMMON_MAP, MODELS, source_runs


ROOT = Path(__file__).resolve().parent
SEED_HZ = 200
EMOTIONS = ("negative", "neutral", "positive")
PARTICIPANTS = 15
SESSIONS = 3
CLIPS = 15
ACCURACY_TARGET = 0.55


def seed_inputs(root, locations):
    folders = [root] if (root / "label.mat").is_file() else sorted(
        path.parent for path in root.rglob("label.mat")
        if path.parent.name in {"Preprocessed_EEG", "Preprocessed_EEG_SEED"}
    )
    if len(folders) != 1:
        raise ValueError("Indicare la cartella SEED preprocessed contenente label.mat e i file di sessione.")
    folder = folders[0]
    labels = np.asarray(loadmat(folder / "label.mat", variable_names=["label"])["label"]).ravel()
    if len(labels) != CLIPS or not np.array_equal(np.sort(labels), np.repeat([-1, 0, 1], 5)):
        raise ValueError("label.mat deve contenere 15 etichette SEED, cinque per ciascuna classe.")
    if locations is None:
        candidates = list(root.rglob("channel_62_pos.locs"))
        if root == folder:
            candidates += list(root.parent.glob("channel_62_pos.locs"))
        if len(candidates) != 1:
            raise ValueError("Indicare con --locations il file ufficiale channel_62_pos.locs.")
        locations = candidates[0]
    channels = {}
    for line in locations.read_text(encoding="utf-8-sig").splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            index = int(fields[0])
            if index in channels:
                raise ValueError(f"{locations}: indice canale duplicato, {index}.")
            channels[index] = fields[-1].upper()
    if set(channels) != set(range(1, 63)) or len(set(channels.values())) != 62:
        raise ValueError("La mappa SEED deve contenere 62 elettrodi numerati da 1 a 62.")
    if not set(COMMON_MAP).issubset(channels.values()):
        raise ValueError(f"Elettrodi SEED mancanti: {sorted(set(COMMON_MAP) - set(channels.values()))}.")
    indices = [next(i - 1 for i, name in channels.items() if name == channel) for channel in COMMON_MAP]
    per_subject = {i: [] for i in range(1, PARTICIPANTS + 1)}
    for file in folder.glob("*.mat"):
        match = re.fullmatch(r"(\d+)_(\d{8})", file.stem)
        if match:
            subject, date = (int(value) for value in match.groups())
            if subject not in per_subject:
                raise ValueError(f"ID SEED inatteso in {file.name}.")
            per_subject[subject].append((date, file))
    if any(len(files) != SESSIONS or len({date for date, _ in files}) != SESSIONS
           for files in per_subject.values()):
        raise ValueError("Attesi 45 file SEED <soggetto>_<data>.mat, tre sessioni per ogni partecipante.")
    return {subject: sorted(files) for subject, files in per_subject.items()}, labels.astype(int) + 1, indices, locations


def prepare_windows(sessions, indices, count, cache):
    total_views = PARTICIPANTS * SESSIONS * CLIPS
    cache_windows = np.lib.format.open_memmap(
        cache, mode="w+", dtype=np.float32, shape=(total_views, count, len(indices), WINDOW)
    )
    rows = []
    for subject, files in sessions.items():
        for session, (date, path) in enumerate(files, start=1):
            data = loadmat(path)
            names = {}
            for key in data:
                match = re.search(r"eeg_?(\d+)$", key, re.IGNORECASE)
                if match:
                    clip = int(match.group(1))
                    if clip in names:
                        raise ValueError(f"{path.name}: più array EEG per la clip {clip}.")
                    names[clip] = key
            if set(names) != set(range(1, CLIPS + 1)):
                raise ValueError(f"{path.name}: attesi i 15 array EEG delle clip.")
            for clip in range(1, CLIPS + 1):
                signal = data[names[clip]]
                if signal.ndim != 2 or signal.shape[0] != 62 or np.iscomplexobj(signal):
                    raise ValueError(f"{path.name}, clip {clip}: atteso EEG reale di forma 62 × campioni.")
                signal = np.asarray(signal[indices], dtype=np.float32)
                try:
                    cache_windows[len(rows)] = extract_windows(signal[:, :, None], SEED_HZ, count)
                except ValueError as exc:
                    raise ValueError(f"{path.name}, clip {clip}: {exc}") from exc
                rows.append((subject, session, date, clip))
        print(f"SEED {subject:02d}: 3 sessioni preparate.", flush=True)
    cache_windows.flush()
    return cache_windows, pd.DataFrame(rows, columns=["subject", "session", "session_date", "clip"])


def score_views(cache, checkpoint, graph, channels, device, amplitude_scale):
    network, mean, std, model = load_network(checkpoint, graph, channels, device)
    indices = [channels.index(name) for name in COMMON_MAP.values()]
    scores = np.empty(len(cache))
    n_windows = cache.shape[1]
    with torch.inference_mode():
        for start in range(0, len(cache), max(1, 256 // n_windows)):
            block = cache[start:start + max(1, 256 // n_windows)]
            x = np.zeros((len(block) * n_windows, CHANNELS, WINDOW), dtype=np.float32)
            values = block.reshape(-1, len(indices), WINDOW) * amplitude_scale
            x[:, indices] = (values - mean[indices, None]) / std[indices, None]
            probabilities = []
            for batch in range(0, len(x), 32):
                result = network(torch.from_numpy(x[batch:batch + 32]).to(device))
                logits = result[0] if isinstance(result, tuple) else result
                probabilities.extend(logits.softmax(1)[:, 1].cpu().tolist())
            scores[start:start + len(block)] = np.asarray(probabilities).reshape(len(block), n_windows).mean(axis=1)
    if not np.isfinite(scores).all():
        raise ValueError(f"{model}: punteggi fast non finiti.")
    return scores, model


def decode_and_evaluate(scores, assignments):
    """Fit centroids excluding both the test subject and the test clip."""
    by_subject_clip = scores.mean(axis=1)
    by_other_subjects = by_subject_clip.sum(axis=0, keepdims=True) - by_subject_clip
    one_hot = assignments[:, :, None] == np.arange(len(EMOTIONS))
    sums = np.einsum("sc,bck->bsk", by_other_subjects, one_hot)
    training_sums = sums[:, :, None, :] - by_other_subjects[None, :, :, None] * one_hot[:, None, :, :]
    clip_counts = one_hot.sum(axis=1)[:, None, :] - one_hot
    centers = training_sums / (clip_counts[:, None] * (len(scores) - 1))
    distances = np.abs(scores[None, :, :, :, None] - centers[:, :, None, :, :])
    predicted = distances.argmin(axis=-1)
    # The original labels and every clip-level shuffle have equal test support.
    accuracy = (predicted == assignments[:, None, None, :]).mean(axis=(1, 2, 3))
    return predicted, accuracy


def test_scores(scores, assignments):
    # Repeated views of one film receive the same label in all subjects and sessions.
    clip_means = scores.mean(axis=(0, 1))
    centered = clip_means - clip_means.mean()
    dispersion, accuracies = [], []
    for start in range(0, len(assignments), 128):
        block = assignments[start:start + 128]
        one_hot = block[:, :, None] == np.arange(len(EMOTIONS))
        class_means = np.einsum("c,bck->bk", centered, one_hot) / one_hot.sum(axis=1)
        dispersion.extend(np.square(class_means).sum(axis=1))
        predicted, accuracy = decode_and_evaluate(scores, block)
        if start == 0:
            observed_predictions = predicted[0]
        accuracies.extend(accuracy)
    dispersion = np.asarray(dispersion)
    accuracies = np.asarray(accuracies)
    return {
        "association_p": float((1 + np.count_nonzero(dispersion[1:] >= dispersion[0])) / len(assignments)),
        "emotion_balanced_accuracy": float(accuracies[0]),
        "emotion_above_chance_p": float((1 + np.count_nonzero(accuracies[1:] >= accuracies[0])) / len(assignments)),
        "shuffled_balanced_accuracy_mean": float(accuracies[1:].mean()),
    }, observed_predictions.ravel()


def apply_holm(frame, columns):
    for column in columns:
        ordered = frame[column].sort_values()
        frame[f"{column}_holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)


def run_model(model, source, setup, args):
    checkpoint, config = source
    cache, metadata, assignments, device = setup
    channels = read_zuco_channels(config)
    graph = args.graph_csv if model in GRAPH_MODELS else None
    score, actual = score_views(cache, checkpoint, graph, channels, device, args.amplitude_scale)
    if actual != model:
        raise ValueError(f"Checkpoint di {actual} associato a {model}.")
    scores = score.reshape(PARTICIPANTS, SESSIONS, CLIPS)
    binary = scores >= THRESHOLD
    continuous, decoded_score = test_scores(scores, assignments)
    discrete, decoded_speed = test_scores(binary.astype(float), assignments)
    cohort = metadata.copy()
    names = np.asarray(EMOTIONS)
    cohort["clip_emotion"] = names[assignments[0, cohort["clip"].to_numpy() - 1]]
    cohort["fast_score"] = score
    cohort["pred_speed"] = np.where(binary.ravel(), "fast", "slow")
    cohort["pred_emotion_from_score"] = names[decoded_score]
    cohort["pred_emotion_from_speed"] = names[decoded_speed]
    table = cohort.groupby("clip_emotion", sort=False).agg(
        views=("clip", "size"), fast=("pred_speed", lambda x: int(x.eq("fast").sum())),
        mean_fast_score=("fast_score", "mean"),
    ).reindex(EMOTIONS)
    table["slow"] = table.views - table.fast
    table["fast_fraction"] = table.fast / table.views
    destination = args.output / model
    destination.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(destination / "predictions.csv", index=False)
    table.to_csv(destination / "emotion_by_pred_speed.csv", index_label="emotion")
    row = {"model": model, "checkpoint": str(checkpoint)}
    for emotion in EMOTIONS:
        row[f"mean_fast_score_{emotion}"] = float(table.loc[emotion, "mean_fast_score"])
        row[f"fast_fraction_{emotion}"] = float(table.loc[emotion, "fast_fraction"])
    row["max_mean_fast_score_gap"] = float(table.mean_fast_score.max() - table.mean_fast_score.min())
    for prefix, result in (("score", continuous), ("speed", discrete)):
        row.update({f"{prefix}_{key}": value for key, value in result.items()})
        row[f"{prefix}_exceeds_55_pct"] = result["emotion_balanced_accuracy"] > ACCURACY_TARGET
    print(f"{model}: BA a 3 classi con score={100 * continuous['emotion_balanced_accuracy']:.1f}%, "
          f"con veloce/lento={100 * discrete['emotion_balanced_accuracy']:.1f}%", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/seed")
    parser.add_argument("--locations", type=Path, help="File ufficiale channel_62_pos.locs.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/seed_transfer")
    parser.add_argument("--epilepsy-output", type=Path, default=ROOT / "runs/epilepsy_transfer_all_models")
    parser.add_argument("--graph-csv", type=Path, default=ROOT / "metadata/ZuCo2_channels_HydroCel129_template.csv")
    parser.add_argument("--windows", type=int, default=120)
    parser.add_argument("--permutations", type=int, default=4999)
    parser.add_argument("--amplitude-scale", type=float, default=1.0, help="Fattore da unità MATLAB a quelle ZuCo.")
    parser.add_argument("--check-only", action="store_true", help="Controlla nomi dei file, etichette e montaggio.")
    args = parser.parse_args()
    if args.windows < 1 or args.permutations < 1 or not np.isfinite(args.amplitude_scale) or args.amplitude_scale <= 0:
        parser.error("Finestre, permutazioni e fattore di ampiezza devono essere positivi.")
    sessions, labels, indices, locations = seed_inputs(args.data, args.locations)
    print(f"SEED: {len(sessions)} partecipanti, {sum(map(len, sessions.values()))} file di sessione, "
          f"{len(labels)} clip e {len(indices)} elettrodi condivisi con ZuCo.", flush=True)
    if args.check_only:
        return
    sources = source_runs(args.epilepsy_output)
    rng = np.random.default_rng(42)
    assignments = np.stack([labels, *[rng.permutation(labels) for _ in range(args.permutations)]])
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        dataset="SEED_EEG/Preprocessed_EEG", source_hz=SEED_HZ, channels=COMMON_MAP,
        locations=str(locations.resolve()), clips=CLIPS, participants=PARTICIPANTS, sessions=SESSIONS,
        windows_per_view=args.windows, fast_threshold=THRESHOLD, amplitude_scale=args.amplitude_scale,
        emotion_labels=list(EMOTIONS), emotion_cv="leave one subject and one film clip out",
        permutations=args.permutations, permutation_unit="film clip", permutation_seed=42,
        holm_family="ten models per statistical endpoint", nominal_chance=1 / 3,
        primary_endpoint="association between continuous fast score and film valence",
        descriptive_accuracy_target=ACCURACY_TARGET,
    )
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results, failures = [], []
    with TemporaryDirectory(prefix="seed_windows_", dir=args.output) as temporary:
        cache, metadata = prepare_windows(sessions, indices, args.windows, Path(temporary) / "windows.npy")
        for model in MODELS:
            try:
                results.append(run_model(model, sources[model], (cache, metadata, assignments, device), args))
            except Exception as exc:
                failures.append(model)
                print(f"{model}: {exc}", flush=True)
        del cache
    frame = pd.DataFrame(results)
    if failures:
        frame.to_csv(args.output / "comparison_partial.csv", index=False)
        parser.exit(1, "Test ancora da completare: " + ", ".join(failures) + "\n")
    apply_holm(frame, [f"{prefix}_{endpoint}" for prefix in ("score", "speed")
                       for endpoint in ("association_p", "emotion_above_chance_p")])
    frame.to_csv(args.output / "comparison.csv", index=False)
    print(f"Risultati: {args.output.resolve() / 'comparison.csv'}")


if __name__ == "__main__":
    main()
