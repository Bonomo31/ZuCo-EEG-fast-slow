#!/usr/bin/env python3
"""Evaluate initial and WPM-trained EEG_GCN on ADHD, MCI and Parkinson."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import paper_common as pc
from audit_adhd_reader_permutation import MODEL, REFERENCE, split_inputs
from audit_clinical_revision import concordance, confidence_intervals
from audit_eeg_power_topography import rereference
from explain_epilepsy_transfer import score
from models.benchmark_registry import graph_context_from_csv, make_benchmark_model
from test_genet_transfer import COMMON_MAP, DEFAULT_DATA, cohort_rows, predict, prepare_cohort


def summarize_permutations(path, output):
    table = pd.read_csv(path)
    null = table.loc[table.draw.ne(0), "auc"]
    if len(null) != 200 or sorted(table.draw.tolist()) != list(range(201)) or not table.auc.between(0, 1).all():
        raise ValueError("Il CSV deve contenere WPM e le 200 permutazioni completate.")
    observed = table.loc[table.draw.eq(0), "auc"].item()
    result = dict(wpm_auc=observed, null_median=null.median(), null_mean=null.mean(),
                  null_q95=null.quantile(.95), n_ge_wpm=int((null >= observed).sum()),
                  p=(1 + (null >= observed).sum()) / 201)
    pc.write_json(output / "adhd_permutation_summary.json", result)
    print(result, flush=True)


def evaluate(args, splits, graph, channels, cohorts):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    picks = [channels.index(name) for name in COMMON_MAP.values()]
    rows = []
    for split, _, train, test in splits:
        first = test[0]
        for seed in args.seeds:
            folder = args.matched / REFERENCE / MODEL / f"split_{split:02d}" / f"seed_{seed}" / "wpm"
            checkpoint = folder / f"{first}.pt"
            marker = pc.read_json(folder / f"{first}_COMPLETE.json")
            if pc.engine.sha(checkpoint) != marker["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint incoerente: {checkpoint}")
            state = pc.common.load_checkpoint(checkpoint)
            if state["model"] != MODEL or state["training_subjects"] != train:
                raise ValueError(f"Modello o lettori di training inattesi: {checkpoint}")
            mean = np.asarray(state["mean"], dtype=np.float32).reshape(105)[picks, None]
            std = np.asarray(state["std"], dtype=np.float32).reshape(105)[picks, None]
            torch.manual_seed(42 + 100 * (split - 1 + 100 * seed) + 99)
            initial = make_benchmark_model(MODEL, 105, 250, state["model_options"], graph).to(device).eval()
            for dataset, cohort in cohorts.items():
                trained, actual = predict(cohort, checkpoint, args.graph_csv, channels)
                if actual != MODEL:
                    raise ValueError("Modello WPM inatteso.")
                if dataset == "adhd":
                    original = pd.read_csv(folder / "adhd_scores.csv", dtype={"participant_id": str})
                    if (not original.checkpoint_sha256.eq(marker["checkpoint_sha256"]).all()
                            or not trained[["participant_id", "clinical_label"]].equals(
                                original[["participant_id", "clinical_label"]])
                            or not np.allclose(trained.pred_fast_score, original.pred_fast_score, atol=1e-5)):
                        raise ValueError("L’inferenza ADHD non riproduce le predizioni archiviate.")
                initial_scores = []
                for _, _, windows in cohort:
                    tensor = np.zeros((len(windows), 105, 250), dtype=np.float32)
                    tensor[:, picks] = (windows - mean) / std
                    initial_scores.append(score(initial, tensor, device))
                rows.append(trained[["participant_id", "clinical_label", "pred_fast_score"]].rename(
                    columns={"pred_fast_score": "wpm"}).assign(
                        initial=initial_scores, dataset=dataset, split=split, seed=seed))
            del initial
        print(f"Split {split} completato.", flush=True)
    return pd.concat(rows, ignore_index=True)


def report(scores, output):
    fits, intervals = [], []
    for dataset, cohort in scores.groupby("dataset"):
        matrices = {"wpm": [], "initial": []}
        for (split, seed), part in cohort.groupby(["split", "seed"]):
            cases = ~part.clinical_label.isin(["control", "NORMAL"]).to_numpy()
            for condition in matrices:
                value = part[condition].to_numpy()
                matrices[condition].append(concordance(value[None], cases)[0])
                fits.append(dict(dataset=dataset, split=split, seed=seed, condition=condition,
                                 auc=roc_auc_score(cases, value),
                                 ba=balanced_accuracy_score(cases, value >= .5)))
        paired = {k: np.mean(v, axis=0) for k, v in matrices.items()}
        paired["wpm_minus_initial"] = paired["wpm"] - paired["initial"]
        intervals.extend(dict(dataset=dataset, **row) for row in confidence_intervals(paired))
    detail = pd.DataFrame(fits)
    summary = detail.groupby(["dataset", "condition"])[["auc", "ba"]].agg(["mean", "std"])
    summary.columns = ["_".join(key) for key in summary.columns]
    for name, table in (("scores", scores), ("fold_metrics", detail), ("summary", summary.reset_index()),
                        ("clinical_ci", pd.DataFrame(intervals))):
        pc.write_csv(output / f"{name}.csv", table)
    print(pd.DataFrame(intervals).round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", type=Path, default=pc.ROOT / "runs/adhd_transfer_specificity")
    parser.add_argument("--permutations-csv", type=Path,
                        default=pc.ROOT / "runs/adhd_reader_permutation/permutations.csv")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--graph-csv", type=Path,
                        default=pc.ROOT / "metadata/ZuCo2_channels_HydroCel129_template.csv")
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/clinical_initial_weights")
    parser.add_argument("--datasets", choices=("adhd", "mci", "parkinson"), nargs="+",
                        default=["adhd", "mci", "parkinson"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--permutation-summary-only", action="store_true")
    args = parser.parse_args()
    if args.permutations_csv.is_file() or args.permutation_summary_only:
        summarize_permutations(args.permutations_csv, args.output)
    if args.permutation_summary_only:
        return

    protocol = pc.read_json(args.matched / "protocol.json")
    archive = pc.ZUCO2_HOLDOUT_RUN / "subjects_PROGRESS.csv"
    if (not set(args.seeds) <= set(protocol["seeds"]) or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.datasets)) != len(args.datasets)):
        parser.error("I seed devono essere univoci e presenti nel confronto WPM.")
    if (pc.engine.sha(archive) != protocol["archives"][MODEL]
            or pc.engine.sha(args.graph_csv) != protocol["graph"]
            or pc.engine.sha(Path(pc.engine.__file__)) != protocol["engine"]
            or protocol["channels"] != COMMON_MAP):
        raise ValueError("Grafo, archivio, motore o canali diversi dal confronto WPM.")
    splits = list(split_inputs(archive, protocol["splits"]))
    if {split for split, *_ in splits} != set(protocol["splits"]):
        raise ValueError("Mancano split WPM archiviati.")
    graph = graph_context_from_csv(args.graph_csv, channels=105, verified=True)
    channels = [name.upper() for name in graph["channel_labels"]]
    cohorts = {}
    for dataset in args.datasets:
        folder = args.data / dataset
        if dataset == "adhd":
            digests = {path.name: pc.engine.sha(path) for path, _ in cohort_rows(dataset, folder)}
            if digests != protocol["clinical_files"]:
                raise ValueError("Dati ADHD diversi dal confronto WPM.")
        records, _ = prepare_cohort(dataset, folder, protocol["clinical_windows"])
        cohorts[dataset] = [(s, label, rereference(x, REFERENCE)) for s, label, x in records]
    report(evaluate(args, splits, graph, channels, cohorts), args.output)


if __name__ == "__main__":
    main()
