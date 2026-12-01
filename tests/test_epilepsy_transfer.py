#!/usr/bin/env python3
"""Compare frozen ZuCo fast/slow predictions with GENet clinical labels."""

import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, resample_poly, sosfiltfilt
from scipy.stats import fisher_exact, rankdata

from download_epilepsy_dataset import DEFAULT_DATA, EPILEPSY, RECORDINGS


ROOT = Path(__file__).resolve().parent
FS = 500
WINDOW = 250
CHANNELS = 105
THRESHOLD = 0.5
# Approximate 10–20 equivalents, EGI HydroCel 128-channel map 8403486-52.
HYDROCEL = {
    "FP1": "E22", "FP2": "E9", "F3": "E24", "F4": "E124", "F7": "E33", "F8": "E122",
    "FZ": "E11", "C3": "E36", "C4": "E104", "T7": "E45", "T8": "E108",
    "P3": "E52", "P4": "E92", "P7": "E58", "P8": "E96", "PZ": "E62",
    "O1": "E70", "O2": "E83", "OZ": "E75",
}
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def read_manifest(dataset):
    with (dataset / "participants.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    actual = Counter((row["participant_id"], row["clinical_label"], row["mat_file"]) for row in rows)
    expected = Counter(
        (subject, "epilepsy" if subject in EPILEPSY else "control", f"subj{subject}.mat")
        for subject in RECORDINGS
    )
    if actual != expected:
        raise ValueError("participants.csv non corrisponde ai 14 soggetti del dataset e al codebook.")
    return sorted(rows, key=lambda row: row["participant_id"])


def read_zuco_channels(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    labels = [label.strip().upper() for label in config.get("channel_labels", [])]
    if config.get("fs") != FS or len(labels) != CHANNELS or len(set(labels)) != CHANNELS:
        raise ValueError("Serve data_config.json di ZuCo con 500 Hz e l'ordine dei 105 canali.")
    return labels


def read_recording(path, subject):
    key = f"subj{subject}"
    record = loadmat(path, variable_names=[key], simplify_cells=True).get(key)
    if not isinstance(record, dict):
        raise ValueError(f"{path.name}: manca la struttura MATLAB {key}.")
    signal = np.asarray(record["data"], dtype=np.float32)
    if signal.ndim == 2:
        signal = signal[:, :, None]
    if signal.ndim != 3:
        raise ValueError(f"{path.name}: attesi canali × campioni [× epoche].")
    names = [str(item["labels"]).strip().upper() for item in record["chanlocs"]]
    names = [ALIASES.get(name, name) for name in names]
    rate = float(record["srate"])
    if len(names) != signal.shape[0] or len(names) != len(set(names)) or rate <= 90:
        raise ValueError(f"{path.name}: nomi dei canali o frequenza non validi.")
    return signal, names, rate, str(record["ref"])


def extract_windows(signal, rate, count):
    ratio = Fraction(str(FS)) / Fraction(str(rate))
    if ratio != 1:
        signal = resample_poly(signal, ratio.numerator, ratio.denominator, axis=1)
    # Slice each epoch separately, then spread the fixed quota over the recording.
    channels, samples, epochs = signal.shape
    per_epoch = samples // WINDOW
    if per_epoch * epochs < count:
        raise ValueError(f"Disponibili {per_epoch * epochs} finestre, richieste {count}.")
    windows = signal[:, :per_epoch * WINDOW, :].transpose(2, 1, 0)
    windows = windows.reshape(epochs * per_epoch, WINDOW, channels)
    selected = ((np.arange(count) + 0.5) * len(windows) / count).astype(int)
    result = windows[selected].transpose(0, 2, 1)
    if not np.isfinite(result).all() or np.any(np.std(result, axis=-1) == 0):
        raise ValueError("Finestre selezionate con valori non finiti o canali piatti.")
    sos = butter(4, [1, 45], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, result, axis=-1).astype(np.float32)


def load_network(checkpoint, graph_path, zuco_channels, device):
    import torch
    from models import benchmark_registry as registry
    from run_zuco2_random_subject_splits import load_checkpoint

    state = load_checkpoint(checkpoint)
    old_physical = "model_name" in state and "model" not in state
    model_name = state.get("model", state.get("model_name"))
    if old_physical:
        if state.get("channels") != CHANNELS or state.get("samples") != WINDOW:
            raise ValueError("Il checkpoint storico deve usare finestre fisiche da 105 × 250.")
    elif state.get("source") != "eeg":
        raise ValueError("Serve un checkpoint whole-reading addestrato su EEG ZuCo.")

    context = nullcontext()
    if model_name == "RatioWaveNet_RDWT_ZuCo":
        from run_ratiowavenet_rdwt_zuco import installed_model
        context = installed_model()
    graph = state.get("graph_context")
    if graph_path:
        graph = registry.graph_context_from_csv(graph_path, channels=CHANNELS, verified=True)
    if graph is not None and [name.upper() for name in graph["channel_labels"]] != zuco_channels:
        raise ValueError("Il grafo e data_config.json hanno ordini dei canali diversi.")
    with context:
        if old_physical:
            from run_waveform_readers import build_existing_model
            network = build_existing_model(model_name, CHANNELS, WINDOW, state.get("model_options"), graph)
        else:
            network = registry.make_benchmark_model(model_name, CHANNELS, WINDOW, state.get("model_options"), graph)
    network.load_state_dict(state["state_dict"], strict=True)
    mean = np.asarray(state["mean"], dtype=np.float32)
    std = np.asarray(state["std"], dtype=np.float32)
    if mean.size != CHANNELS or std.size != CHANNELS or not np.isfinite(mean).all():
        raise ValueError("Scaler ZuCo incompatibile con 105 canali.")
    if np.any(~np.isfinite(std) | (std <= 0)):
        raise ValueError("Deviazioni standard del checkpoint non valide.")
    return network.to(device).eval(), mean.reshape(CHANNELS), std.reshape(CHANNELS), model_name


def score_participants(rows, args, zuco_channels, active_map):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network, mean, std, model = load_network(args.checkpoint, args.graph_csv, zuco_channels, device)
    targets = [zuco_channels.index(name) for name in active_map.values()]
    predictions = []
    with torch.inference_mode():
        for row in rows:
            subject = row["participant_id"]
            signal, names, rate, reference = read_recording(args.dataset / row["mat_file"], subject)
            missing = active_map.keys() - set(names)
            if missing:
                raise ValueError(f"Soggetto {subject}: mancano i canali {sorted(missing)}.")
            matched = signal[[names.index(name) for name in active_map]]
            windows = extract_windows(matched, rate, args.windows)
            # Zero represents the ZuCo training mean in standardized space.
            # Every participant has the same channels masked and exposure.
            tensor = np.zeros((args.windows, CHANNELS, WINDOW), dtype=np.float32)
            tensor[:, targets] = (windows * args.amplitude_scale - mean[targets, None]) / std[targets, None]
            scores = []
            for batch in np.array_split(tensor, (len(tensor) + 31) // 32):
                output = network(torch.from_numpy(batch).to(device))
                logits = output[0] if isinstance(output, tuple) else output
                scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
            fast_score = float(np.mean(scores))
            if not np.isfinite(fast_score):
                raise ValueError(f"Soggetto {subject}: punteggio non finito.")
            predictions.append({
                "participant_id": subject, "clinical_label": row["clinical_label"],
                "pred_fast_score": fast_score, "pred_speed": "fast" if fast_score >= THRESHOLD else "slow",
                "windows": args.windows, "source_hz": rate, "source_epochs": signal.shape[2],
                "source_reference": reference,
            })
            print(f"Inferenza completata: {subject}", flush=True)
    return predictions, model


def association(predictions):
    groups = ("epilepsy", "control")
    table = [[sum(row["clinical_label"] == group and row["pred_speed"] == category for row in predictions)
              for category in ("fast", "slow")] for group in groups]
    odds, fisher_p = fisher_exact(table, alternative="two-sided")
    scores = np.array([row["pred_fast_score"] for row in predictions])
    affected = np.array([row["clinical_label"] == "epilepsy" for row in predictions])
    n_ep, n_control = map(sum, table)
    ranks = rankdata(scores)
    rank_sum = float(ranks[affected].sum())
    auc = (rank_sum - n_ep * (n_ep + 1) / 2) / (n_ep * n_control)
    center = n_ep * (len(scores) + 1) / 2
    null = [abs(sum(sample) - center) for sample in combinations(ranks, n_ep)]
    odds_ratio = "infinity" if np.isinf(odds) else float(odds) if np.isfinite(odds) else None
    return {
        "table_rows": list(groups), "table_columns": ["fast", "slow"], "table": table,
        "odds_ratio_fast_epilepsy_vs_control": odds_ratio,
        "fisher_two_sided_p": float(fisher_p),
        "median_fast_score": {
            "epilepsy": float(np.median(scores[affected])), "control": float(np.median(scores[~affected])),
        },
        "auc_epilepsy_vs_control_using_fast_score": auc,
        "auc_exact_permutation_p": float(np.mean(np.asarray(null) >= abs(rank_sum - center))),
        "label_permutations": len(null),
    }


def save_results(output, predictions, summary):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint .pt addestrato su ZuCo EEG.")
    parser.add_argument("--zuco-config", type=Path, required=True, help="data_config.json con l'ordine originale ZuCo.")
    parser.add_argument("--graph-csv", type=Path, help="Mappa verificata, per checkpoint a grafo senza grafo incluso.")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "epilepsy_transfer")
    parser.add_argument("--windows", type=int, default=120, help="Finestre per persona, ciascuna di 0,5 s.")
    parser.add_argument("--amplitude-scale", type=float, default=1.0, help="Fattore per portare il MAT alle unità ZuCo.")
    args = parser.parse_args()
    if args.windows < 1 or not np.isfinite(args.amplitude_scale) or args.amplitude_scale <= 0:
        parser.error("--windows e --amplitude-scale devono essere positivi.")
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint assente: {args.checkpoint}")
    rows = read_manifest(args.dataset)
    zuco_channels = read_zuco_channels(args.zuco_config)
    active_map = {clinical: zuco for clinical, zuco in HYDROCEL.items() if zuco in zuco_channels}
    if not active_map:
        raise ValueError("Nessuna corrispondenza 10–20 ↔ HydroCel nell'ordine ZuCo.")
    predictions, model = score_participants(rows, args, zuco_channels, active_map)
    with args.checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = {
        "model": model, "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": digest,
        "zuco_config": str(args.zuco_config.resolve()), "channel_map": active_map,
        "masked_channels": CHANNELS - len(active_map), "sampling_rate_hz": FS, "filter_hz": [1, 45],
        "samples_per_window": WINDOW, "windows_per_participant": args.windows,
        "amplitude_scale": args.amplitude_scale, "fast_threshold": THRESHOLD,
        **association(predictions),
    }
    save_results(args.output, predictions, summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
