#!/usr/bin/env python3
"""Apply the ten frozen ZuCo models to selected GENet EEG cohorts."""

import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import fisher_exact, rankdata
import torch

from download_genet_datasets import DEFAULT_DATA, DEFAULT_DATASETS, SOURCES, SZ2_GROUPS
from models.benchmark_registry import GRAPH_MODELS, MODEL_NAMES
from paper_common import RATIO
from test_epilepsy_transfer import (
    ALIASES, CHANNELS, HYDROCEL, THRESHOLD, WINDOW, extract_windows, load_network, read_zuco_channels,
)


ROOT = Path(__file__).resolve().parent
MODELS = [*MODEL_NAMES, RATIO]
COUNTS = {"adhd": {"adhd": 61, "control": 60},
          "mci": {"mci": 11, "control": 16},
          "parkinson": {"parkinson": 14, "control": 14},
          "schizophrenia": {"schizophrenia": 14, "control": 14}}
SOURCE_HZ = {"adhd": 128, "mci": 256, "parkinson": 500, "schizophrenia": 250}
# Channel_Labels.docx in the ADHD archive gives the numeric order.
ADHD_CHANNELS = "FP1 FP2 F3 F4 C3 C4 P3 P4 O1 O2 F7 F8 T7 T8 P7 P8 FZ CZ PZ".split()
# Oz is absent from ADHD/MCI, and Pz is the recording reference in Iowa.
COMMON_MAP = {name: zuco for name, zuco in HYDROCEL.items() if name not in {"OZ", "PZ"}}


def cohort_rows(dataset, folder):
    if dataset == "adhd":
        rows = [(file, label) for label in ("adhd", "control") for file in sorted((folder / label).glob("*.mat"))]
    elif dataset == "mci":
        codebook = pd.read_excel(folder / "states.xlsx", dtype={"file number": int})
        labels = {"MCI": "mci", "NORMAL": "control"}
        rows = [
            (folder / f"{number}.edf", labels[status.strip().upper()])
            for number, status in zip(codebook["file number"], codebook["status"])
        ]
    elif dataset == "parkinson":
        rows = [(file, dataset if file.stem.startswith("PD") else "control")
                for file in sorted(folder.glob("*.vhdr"))
                if re.fullmatch(r"(?:PD|Control)\d+", file.stem)]
    else:
        rows = [(folder / name, label) for name, label in sorted(SZ2_GROUPS.items())
                if (folder / name).is_file()]
    counts = Counter(label for _, label in rows)
    if counts != COUNTS[dataset] or len({file.stem for file, _ in rows}) != len(rows):
        raise ValueError(f"{dataset}: soggetti o gruppi inattesi: {counts}.")
    return rows


def electrode_name(name):
    name = name.strip(" \0").upper().removeprefix("EEG ")
    name = re.sub(r"(?:-| )(?:REF|LE|AVG)$", "", name)
    return ALIASES.get(name, name)


def missing_edf_units(file):
    # The original MCI release leaves the physical dimension blank in its EDF
    # header. Interpret those calibrated amplitudes as microvolts.
    with file.open("rb") as stream:
        header = stream.read(256)
        count = int(header[252:256].replace(b"\x00", b" "))
        names = [stream.read(16).strip().decode("latin-1") for _ in range(count)]
        stream.seek(80 * count, 1)
        dimensions = [stream.read(8).strip() for _ in range(count)]
    return {name: "uV" for name, dimension in zip(names, dimensions) if not dimension}


def read_signal(dataset, file):
    if dataset == "adhd":
        data = loadmat(file, simplify_cells=True)
        matrices = [value for key, value in data.items()
                    if not key.startswith("__") and isinstance(value, np.ndarray)
                    and value.ndim == 2 and len(ADHD_CHANNELS) in value.shape]
        if len(matrices) != 1:
            raise ValueError(f"{file.name}: attesa una matrice EEG a 19 canali.")
        signal = matrices[0]
        if signal.shape[0] != len(ADHD_CHANNELS):
            signal = signal.T
        names = ADHD_CHANNELS
        rate = SOURCE_HZ[dataset]
    else:
        import mne

        if dataset == "mci":
            raw = mne.io.read_raw_edf(file, units=missing_edf_units(file), preload=False, verbose="ERROR")
        elif dataset == "schizophrenia":
            raw = mne.io.read_raw_edf(file, preload=False, verbose="ERROR")
        else:
            raw = mne.io.read_raw_brainvision(file, preload=False, verbose="ERROR")
        rate = raw.info["sfreq"]
        names = [electrode_name(name) for name in raw.ch_names]
        if any(names.count(name) != 1 for name in COMMON_MAP):
            raise ValueError(f"{file.name}: uno o più elettrodi comuni mancano o sono duplicati.")
        picks = [names.index(name) for name in COMMON_MAP]
        signal = raw.get_data(picks=picks, units="uV")
        names = list(COMMON_MAP)
    if not np.isclose(rate, SOURCE_HZ[dataset]) or not set(COMMON_MAP).issubset(names):
        raise ValueError(f"{file.name}: frequenza o canali diversi da quelli documentati.")
    signal = np.asarray(signal[[names.index(name) for name in COMMON_MAP]], dtype=np.float32)
    return signal, rate


def prepare_cohort(dataset, folder, limit):
    records = []
    for file, label in cohort_rows(dataset, folder):
        signal, rate = read_signal(dataset, file)
        available = math.floor(signal.shape[1] * 2 / rate)
        if available < 1:
            raise ValueError(f"{file.name}: registrazione più corta di 0,5 secondi.")
        windows = extract_windows(signal[:, :, None], rate, min(available, limit))
        records.append((file.stem, label, windows))
    quota = min(len(windows) for _, _, windows in records)
    for index, (subject, label, windows) in enumerate(records):
        positions = ((np.arange(quota) + 0.5) * len(windows) / quota).astype(int)
        records[index] = subject, label, windows[positions]
    print(f"{dataset}: {len(records)} persone, {quota} finestre a persona, {len(COMMON_MAP)} canali.", flush=True)
    return records, quota


def predict(records, checkpoint, graph_csv, zuco_channels):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network, mean, std, model = load_network(checkpoint, graph_csv, zuco_channels, device)
    indices = [zuco_channels.index(name) for name in COMMON_MAP.values()]
    rows = []
    with torch.inference_mode():
        for subject, label, windows in records:
            tensor = np.zeros((len(windows), CHANNELS, WINDOW), dtype=np.float32)
            tensor[:, indices] = (windows - mean[indices, None]) / std[indices, None]
            scores = []
            for start in range(0, len(tensor), 32):
                result = network(torch.from_numpy(tensor[start:start + 32]).to(device))
                logits = result[0] if isinstance(result, tuple) else result
                scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
            score = float(np.mean(scores))
            if not np.isfinite(score):
                raise ValueError(f"{subject}: punteggio fast non finito.")
            rows.append((subject, label, score, "fast" if score >= THRESHOLD else "slow"))
    columns = ["participant_id", "clinical_label", "pred_fast_score", "pred_speed"]
    return pd.DataFrame(rows, columns=columns), model


def association(frame, dataset, permutations):
    affected = frame.clinical_label.eq(dataset).to_numpy()
    fast = frame.pred_speed.eq("fast").to_numpy()
    table = [[int(np.sum(group & speed)) for speed in (fast, ~fast)]
             for group in (affected, ~affected)]
    fisher_p = float(fisher_exact(table).pvalue)
    ranks = rankdata(frame.pred_fast_score.to_numpy())
    n_case, n_total = int(affected.sum()), len(frame)
    rank_sum = float(ranks[affected].sum())
    auc = (rank_sum - n_case * (n_case + 1) / 2) / (n_case * (n_total - n_case))
    center = n_case * (n_total + 1) / 2
    observed = abs(rank_sum - center)
    if math.comb(n_total, n_case) <= permutations:
        assignments = combinations(ranks, n_case)
        total = math.comb(n_total, n_case)
        p_value = sum(abs(sum(draw) - center) >= observed for draw in assignments) / total
        method = "exact"
    else:
        rng = np.random.default_rng(42)
        hits = sum(
            abs(float(rng.choice(ranks, n_case, replace=False).sum()) - center) >= observed
            for _ in range(permutations)
        )
        p_value = (1 + hits) / (1 + permutations)
        method = "monte_carlo"
        total = permutations
    (case_fast, case_slow), (control_fast, control_slow) = table
    accuracy = (case_fast + control_slow) / n_total
    balanced_accuracy = (case_fast / n_case + control_slow / (n_total - n_case)) / 2
    return dict(case_fast=case_fast, case_slow=case_slow, control_fast=control_fast,
                control_slow=control_slow, accuracy=accuracy, balanced_accuracy=balanced_accuracy,
                fisher_p=fisher_p, auc=auc, auc_p=p_value,
                auc_p_method=method, label_permutations=total)


def source_runs(epilepsy_output):
    runs = {}
    for model in MODELS:
        path = epilepsy_output / model / "summary.json"
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["model"] != model:
            raise ValueError(f"{path}: modello inatteso.")
        checkpoint = Path(previous["checkpoint"])
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != previous["checkpoint_sha256"]:
            raise ValueError(f"{checkpoint}: checkpoint diverso da quello testato sull'epilessia.")
        runs[model] = checkpoint, Path(previous["zuco_config"])
    return runs


def saved_cohort(dataset, args, sources, participants):
    expected = {file.stem: label for file, label in participants}
    summaries = []
    for model, (checkpoint, _) in sources.items():
        folder = args.output / dataset / model
        try:
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            if (
                summary["dataset"] != dataset
                or summary["model"] != model
                or Path(summary["checkpoint"]) != checkpoint
                or summary["channels"] != COMMON_MAP
                or summary["source_hz"] != SOURCE_HZ[dataset]
                or summary["windows_per_person"] != args.windows
                or summary["fast_threshold"] != THRESHOLD
            ):
                return None
            frame = pd.read_csv(folder / "predictions.csv", dtype={"participant_id": str},
                                float_precision="round_trip")
            scores = frame.pred_fast_score.to_numpy()
            labels = dict(zip(frame.participant_id, frame.clinical_label))
            if (len(frame) != len(expected) or labels != expected
                    or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
                    or not np.array_equal(frame.pred_speed, np.where(scores >= THRESHOLD, "fast", "slow"))):
                return None
            summary.update(association(frame, dataset, args.permutations))
            summaries.append(summary)
        except (OSError, ValueError, KeyError, AttributeError):
            return None
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=tuple(SOURCES), default=DEFAULT_DATASETS)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "genet_transfer")
    parser.add_argument("--epilepsy-output", type=Path, default=ROOT / "runs" / "epilepsy_transfer_all_models")
    parser.add_argument("--graph-csv", type=Path, default=ROOT / "metadata" / "ZuCo2_channels_HydroCel129_template.csv")
    parser.add_argument("--windows", type=int, default=120, help="Massimo di finestre da 0,5 s per persona.")
    parser.add_argument("--permutations", type=int, default=19999)
    parser.add_argument("--reuse-completed", action="store_true",
                        help="Riusa le predizioni salvate delle coorti complete con le stesse impostazioni.")
    args = parser.parse_args()
    if args.windows < 1 or args.permutations < 1:
        parser.error("--windows e --permutations devono essere positivi.")
    datasets = list(dict.fromkeys(args.datasets))
    args.output.mkdir(parents=True, exist_ok=True)
    sources = source_runs(args.epilepsy_output)
    results, failed = [], []
    for dataset in datasets:
        try:
            if args.reuse_completed:
                participants = cohort_rows(dataset, args.data / dataset)
                saved = saved_cohort(dataset, args, sources, participants)
                if saved is not None:
                    results.extend(saved)
                    print(f"{dataset}: riuso le predizioni salvate per tutti i modelli.", flush=True)
                    continue
            records, quota = prepare_cohort(dataset, args.data / dataset, args.windows)
        except Exception as exc:
            failed.append(dataset)
            print(f"{dataset}: {exc}", flush=True)
            continue
        for name in MODELS:
            try:
                checkpoint, config = sources[name]
                graph = args.graph_csv if name in GRAPH_MODELS else None
                channels = read_zuco_channels(config)
                frame, actual = predict(records, checkpoint, graph, channels)
                if actual != name:
                    raise ValueError(f"Atteso {name}, checkpoint di {actual}.")
                destination = args.output / dataset / name
                destination.mkdir(parents=True, exist_ok=True)
                frame.to_csv(destination / "predictions.csv", index=False)
                summary = dict(dataset=dataset, model=name, channels=COMMON_MAP, source_hz=SOURCE_HZ[dataset],
                               windows_per_person=quota, checkpoint=str(checkpoint), fast_threshold=THRESHOLD,
                               amplitude_unit="uV", edf_missing_unit_assumed="uV" if dataset == "mci" else None,
                               **association(frame, dataset, args.permutations))
                (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
                results.append(summary)
                print(f"{dataset} {name}: AUC {summary['auc']:.3f}, p {summary['auc_p']:.5f}", flush=True)
            except Exception as exc:
                failed.append(f"{dataset}/{name}")
                print(f"{dataset}/{name}: {exc}", flush=True)

    comparison = pd.DataFrame(results).drop(columns=["channels"], errors="ignore")
    name = "comparison" if set(datasets) == set(DEFAULT_DATASETS) else "comparison_" + "_".join(sorted(datasets))
    if failed:
        comparison.to_csv(args.output / f"{name}_partial.csv", index=False)
        parser.exit(1, "Test ancora da completare: " + ", ".join(failed) + "\n")
    # Correct across every model and cohort in this invocation, per endpoint.
    for column in ("fisher_p", "auc_p"):
        ordered = comparison[column].sort_values()
        comparison[column + "_holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    comparison.to_csv(args.output / f"{name}.csv", index=False)
    print(f"Risultati: {args.output / (name + '.csv')}")


if __name__ == "__main__":
    main()
