#!/usr/bin/env python3
"""Refit TSR EEG LOSO models with TRT targets using archived WPM settings."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import paper_common as pc
from models.benchmark_registry import GRAPH_MODELS, MODEL_NAMES
from run_ratiowavenet_rdwt_zuco import bind
from run_zuco1_random_subject_splits import load_inputs


MODELS = [*MODEL_NAMES, pc.RATIO]
TASK = "TSR"
SOURCE = "eeg"


def zuco2_graph(labels, graph_csv):
    binding = pc.read_json(pc.ZUCO2_RUN / TASK / "graph_binding.json")
    original = Path(binding["path"])
    expected = binding["sha256"]
    candidates = [original, pc.ROOT / "metadata" / original.name]
    if graph_csv is not None:
        candidates.insert(0, graph_csv)
    candidates.extend(sorted(pc.ROOT.rglob(original.name)))
    for path in dict.fromkeys(candidates):
        if path.is_file() and pc.engine.sha(path) == expected:
            _, graph = pc.engine.choose_graph(path, labels)
            print(f"ZuCo 2.0 TSR: montaggio verificato in {path}.", flush=True)
            return graph, expected
    raise FileNotFoundError(
        f"Montaggio originale ZuCo 2.0 TSR non trovato. Fornire una copia di {original.name} "
        f"con SHA-256 {expected} tramite --graph-csv. Percorso archiviato: {original}"
    )


def run_version(version, models, output, graph_csv):
    if version == "zuco1":
        arrays, groups, _, profiles, config, binding = load_inputs(
            pc.ZUCO1_COMPACT, pc.ZUCO1_WHOLE, TASK, [SOURCE]
        )
        archive = pc.ZUCO1_COMPACT / "whole_sentence_all_models_v1"
    else:
        arrays, groups, profiles, config, binding = pc.load_zuco2(TASK, [SOURCE])
        archive = pc.ZUCO2_RUN

    reader_path = pc.ROOT / "runs" / f"{version}_trt" / TASK / "readers.csv"
    readers = pd.read_csv(reader_path).set_index("Subject", verify_integrity=True)
    wpm = profiles.set_index("Subject", verify_integrity=True).reading_wpm
    if set(readers.index) != set(wpm.index) or not np.allclose(readers.reading_wpm.reindex(wpm.index), wpm):
        raise ValueError(f"Il report TRT non corrisponde ai profili del benchmark: {reader_path}")
    trt = readers.mean_trt.reindex(wpm.index)
    if not np.isfinite(trt).all() or not trt.gt(0).all():
        raise ValueError(f"TRT dei lettori non valido: {reader_path}")

    # The original engine treats larger values as faster and includes ties.
    trt_profiles = profiles.assign(reading_wpm=-profiles.Subject.map(trt))
    subjects = profiles.Subject.tolist()
    trt_cutoffs = pd.Series({s: trt.drop(s).median() for s in subjects})
    y_trt = trt.le(trt_cutoffs).astype(int)
    if not trt.lt(trt_cutoffs).eq(readers.fast_trt.reindex(subjects)).all() or y_trt.nunique() != 2:
        raise ValueError(f"Etichette TRT incompatibili con il report: {reader_path}")

    graph, graph_hash = None, None
    if set(models) & GRAPH_MODELS:
        if version == "zuco1":
            expected = pc.read_json(pc.ZUCO1_WHOLE / TASK / "protocol.json")["graph_sha256"]
            if graph_csv is None:
                candidates = sorted(set(pc.ROOT.glob("**/*channels*.csv")) | set(pc.ROOT.glob("**/*montage*.csv")))
                graph_csv = next((path for path in candidates if pc.engine.sha(path) == expected), None)
            if graph_csv is None or pc.engine.sha(graph_csv) != expected:
                raise ValueError("Indicare con --graph-csv il montaggio originale ZuCo 1.0 TSR.")
            _, graph = pc.engine.choose_graph(graph_csv, config["channel_labels"])
            graph_hash = expected
        else:
            graph, graph_hash = zuco2_graph(config["channel_labels"], graph_csv)

    archive_paths = (
        archive / "subjects_PROGRESS.csv",
        pc.RATIO_RUN / f"{version}_loso" / "subjects_PROGRESS.csv",
    )
    old = pd.concat([pd.read_csv(path) for path in archive_paths], ignore_index=True)
    old = old.loc[old.task.eq(TASK) & old.source.eq(SOURCE) & old.model.isin(models)]
    if len(old) != len(models) * len(subjects):
        raise ValueError(f"Predizioni WPM incomplete per {version} TSR.")
    old = old.set_index(["model", "Subject"], verify_integrity=True)
    for model in models:
        for subject in subjects:
            prior = old.loc[model, subject]
            training = [s for s in subjects if s != subject]
            cutoff = wpm.loc[training].median()
            if (prior.train_subjects.split(";") != training or not np.isclose(prior.threshold_wpm, cutoff)
                    or prior.y_true != int(wpm[subject] >= cutoff)):
                raise ValueError(f"Fold WPM incompatibile: {version}/{model}/{subject}")

    bind(output / "protocol.json", dict(
        version=version, task=TASK, source=SOURCE, benchmark_inputs=binding, graph_sha256=graph_hash,
        trt_csv_sha256=pc.engine.sha(reader_path), archived_wpm=[pc.engine.sha(path) for path in archive_paths],
        target="fast if TRT <= median training TRT; ties included as for the WPM target",
        engine_sha256=pc.engine.sha(Path(pc.engine.__file__)), batch_size=16, epoch_cap=100,
    ))
    comparison = []
    for model in models:
        rows = []
        folder = output / model
        folder.mkdir(parents=True, exist_ok=True)
        for index, subject in enumerate(subjects):
            prior = old.loc[model, subject]
            marker = folder / f"{subject}_COMPLETE.json"
            checkpoint = folder / f"{subject}.pt"
            if not marker.is_file():
                print(f"{version}/{model}/{subject}: addestramento con TRT.", flush=True)
                with pc.model_context([model]):
                    pc.engine.run_fold(
                        arrays, groups, trt_profiles, model, SOURCE, subject, prior,
                        graph if model in GRAPH_MODELS else None, folder,
                        SimpleNamespace(epoch_cap=100, batch_size=16), math.inf, index,
                    )
            done = pc.read_json(marker)
            row = done["prediction"]
            if (done["checkpoint_sha256"] != pc.engine.sha(checkpoint)
                    or row["train_subjects"] != prior.train_subjects
                    or row["y_true"] != y_trt[subject]
                    or not np.isclose(row["threshold_wpm"], -trt_cutoffs[subject])):
                raise ValueError(f"Risultato TRT incompatibile: {marker}")
            rows.append(dict(Subject=subject, reading_wpm=float(wpm[subject]), mean_trt=float(trt[subject]),
                             trt_cutoff=float(trt_cutoffs[subject]), true_wpm=int(prior.y_true),
                             true_trt=int(row["y_true"]), score_wpm=float(prior.pred_prob),
                             score_trt=float(row["pred_prob"]), pred_wpm=int(prior.pred_label),
                             pred_trt=int(row["pred_label"])))
        table = pd.DataFrame(rows)
        pc.write_csv(folder / "predictions.csv", table)
        for target in ("wpm", "trt"):
            for training in ("wpm", "trt"):
                comparison.append(dict(
                    dataset=version, model=model, training_target=training, evaluation_target=target,
                    readers=len(table),
                    balanced_accuracy=balanced_accuracy_score(table[f"true_{target}"], table[f"pred_{training}"]),
                    auc=roc_auc_score(table[f"true_{target}"], table[f"score_{training}"]),
                ))
        pc.write_csv(output / "comparison.csv", comparison)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", choices=["zuco1", "zuco2"], default=["zuco1", "zuco2"])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/zuco_tsr_trt_refit")
    parser.add_argument("--graph-csv", type=Path, help="Montaggio originale ZuCo per TSR.")
    args = parser.parse_args()

    comparison = []
    for version in dict.fromkeys(args.versions):
        comparison.extend(run_version(version, list(dict.fromkeys(args.models)), args.output / version, args.graph_csv))
    table = pd.DataFrame(comparison)
    pc.write_csv(args.output / "comparison.csv", table)
    print(table.round(4).to_string(index=False))
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
