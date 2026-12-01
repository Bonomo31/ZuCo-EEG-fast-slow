#!/usr/bin/env python3
"""Validate the ADHD transfer amplitude control on held-out ZuCo readers."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import paper_common as pc
from audit_adhd_transfer_specificity import (
    COMMON_MAP, TASK, EmbedChannels, amplitude_indices, rereference,
)
from models.benchmark_registry import graph_context_from_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=pc.ROOT / "runs/adhd_transfer_specificity")
    parser.add_argument("--graph-csv", type=Path,
                        default=pc.ROOT / "metadata/ZuCo2_channels_HydroCel129_template.csv")
    args = parser.parse_args()
    protocol = pc.read_json(args.run / "protocol.json")
    if protocol["engine"] != pc.engine.sha(Path(pc.engine.__file__)):
        raise ValueError("Il motore di training è diverso da quello del transfer.")
    paths = {"EEG_GCN": pc.ZUCO2_HOLDOUT_RUN / "subjects_PROGRESS.csv",
             pc.RATIO: pc.RATIO_RUN / "zuco2_random/subjects_PROGRESS.csv"}
    if protocol["channels"] != COMMON_MAP:
        raise ValueError("La mappa dei canali è diversa da quella del transfer.")
    source, groups, profiles, config, binding = pc.load_zuco2(TASK, ["eeg"])
    if binding != protocol["zuco_inputs"]:
        raise ValueError("Gli input ZuCo sono diversi da quelli del transfer.")
    channels = [name.upper() for name in config["channel_labels"]]
    picks = [channels.index(name) for name in COMMON_MAP.values()]
    raw = {s: source[s, "eeg"][:, picks] for s in profiles.Subject}
    del source
    graph = None
    if "EEG_GCN" in protocol["models"]:
        if pc.engine.sha(args.graph_csv) != protocol["graph"]:
            raise ValueError("Il CSV del grafo è diverso da quello del transfer.")
        graph = graph_context_from_csv(args.graph_csv, channels=105, verified=True)
    archives = {}
    for model in protocol["models"]:
        if pc.engine.sha(paths[model]) != protocol["archives"][model]:
            raise ValueError(f"Archivio modificato: {paths[model]}")
        history = pd.read_csv(paths[model])
        archives[model] = history[history.task.eq(TASK) & history.model.eq(model)
                                  & history.source.eq("eeg") & history.split.isin(protocol["splits"])]
    predictions = []
    for reference in protocol["references"]:
        reading = {s: rereference(x, reference) for s, x in raw.items()}
        rms = amplitude_indices(reading)
        arrays = {(s, "eeg"): EmbedChannels(x, picks) for s, x in reading.items()}
        for model, history in archives.items():
            for split, part in history.groupby("split"):
                prior = part.iloc[0]
                train, test = prior.train_subjects.split(";"), prior.test_subjects.split(";")
                if set(train) & set(test):
                    raise ValueError(f"Lettori condivisi in split {split}.")
                cutoff = float(np.median([rms[s] for s in train]))
                directory = args.run / reference / model / f"split_{split:02d}"
                assignments = pd.read_csv(directory / "assignments.csv").set_index("subject")
                expected = np.array([rms[s] >= cutoff for s in train])
                if not np.array_equal(assignments.loc[train, "amplitude_high"], expected):
                    raise ValueError(f"Le etichette RMS non riproducono il training: {directory}")
                plan = dict(split=int(split), train_subjects=train, test_subjects=test,
                            threshold_wpm=prior.threshold_wpm)
                first = test[0]
                for seed in protocol["seeds"]:
                    folder = directory / f"seed_{seed}" / "amplitude"
                    checkpoint = folder / f"{first}.pt"
                    marker = pc.read_json(folder / f"{first}_COMPLETE.json")
                    if marker["checkpoint_sha256"] != pc.engine.sha(checkpoint):
                        raise ValueError(f"Checkpoint incoerente: {checkpoint}")
                    with pc.model_context([model]):
                        rows = pc.common.evaluate_group(checkpoint, arrays, groups, profiles, plan,
                                                        model, "eeg", graph if model == "EEG_GCN" else None)
                    for row in rows:
                        subject = row["Subject"]
                        predictions.append(dict(reference=reference, model=model, split=split, seed=seed,
                                                subject=subject, rms=rms[subject], rms_threshold=cutoff,
                                                true_high=rms[subject] >= cutoff, score=row["pred_prob"]))
                print(f"{reference}/{model}: split {split} completato", flush=True)
        del arrays, reading

    scores = pd.DataFrame(predictions)
    metrics = []
    keys = ["reference", "model", "split", "seed"]
    for key, part in scores.groupby(keys):
        two_classes = part.true_high.nunique() == 2
        metrics.append(dict(zip(keys, key), n_high=int(part.true_high.sum()), n_readers=len(part),
                            auc=roc_auc_score(part.true_high, part.score) if two_classes else np.nan,
                            ba=balanced_accuracy_score(part.true_high, part.score >= .5) if two_classes else np.nan,
                            score_range=part.score.max() - part.score.min()))
    detail = pd.DataFrame(metrics)
    summary = detail.groupby(["reference", "model"]).agg(
        auc=("auc", "mean"), ba=("ba", "mean"), valid_fits=("auc", "count"),
        all_fits=("auc", "size"), mean_score_range=("score_range", "mean"),
    ).reset_index()
    output = args.run / "amplitude_holdout"
    for name, table in (("scores", scores), ("fold_metrics", detail), ("summary", summary)):
        pc.write_csv(output / f"{name}.csv", table)
    print(summary.round(4).to_string(index=False))
    print(f"Risultati: {output.resolve()}")


if __name__ == "__main__":
    main()
