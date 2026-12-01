#!/usr/bin/env python3
"""Test the association between held-out reading-speed predictions and ZuCo SR polarity."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import paper_common as pc
from models.benchmark_registry import GRAPH_MODELS, MODEL_NAMES
from run_ratiowavenet_rdwt_zuco import plan_for
from run_zuco1_random_subject_splits import load_inputs as load_zuco1_inputs
from test_epilepsy_transfer import THRESHOLD, load_network, read_zuco_channels


TASK = "SR"
SOURCE = "eeg"
LABEL_NAMES = {-1: "negative", 0: "neutral", 1: "positive"}
POLARITIES = ("negative", "neutral", "positive")
PILOT_MODELS = {"EEGGCN", "EEG_GCN_v4", "BrainFormer"}
LABEL_PATHS = (
    "task_materials/sentiment_labels_task1.csv",
    "sentiment_labels_task1.csv",
    "task1- SR/Preprocessed/sentiment_labels_task1.csv",
    "task1-SR/sentiment_labels/sentiment_labels.json",
    "task1- SR/sentiment_labels/sentiment_labels.json",
    "data/zuco_sr/sentiment_labels.json",
)


def find_labels(path):
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"File di polarità assente: {path}")
        return path
    roots = (pc.ROOT, pc.ROOT.parent / "Zuco-fast-slow-main")
    for relative in LABEL_PATHS:
        for root in roots:
            candidate = root / relative
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        "Cercare task_materials/sentiment_labels_task1.csv nella copia locale di ZuCo "
        "e passarlo con --labels. È supportato anche un sentiment_labels.json locale."
    )


def load_sentence_labels(path, manifest):
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader((line for line in stream if line.strip() and not line.lstrip().startswith("#")),
                              delimiter=";")
            header = next(rows, [])
            if header != ["sentence_id", "sentence", "control", "sentiment_label"]:
                raise ValueError(f"{path}: intestazione ZuCo SR inattesa.")
            texts = []
            for row in rows:
                if len(row) not in (3, 4):
                    raise ValueError(f"{path}: riga {rows.line_num} con colonne inattese.")
                # Some release rows omit the empty control field and its separator.
                texts.append((row[1], row[-1]))
    else:
        texts = pc.read_json(path).items()
    labels = {}
    for text, value in texts:
        label = int(value)
        key = hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
        if label not in LABEL_NAMES or (key in labels and labels[key] != label):
            raise ValueError(f"{path}: polarità ambigua o fuori da -1, 0, 1.")
        labels[key] = label
    manifest = manifest.sort_values(["Subject", "sentence_key"]).copy()
    manifest["polarity"] = manifest.sentence_key.map(labels).map(LABEL_NAMES)
    if manifest.polarity.isna().any() or set(manifest.polarity) != set(LABEL_NAMES.values()):
        raise ValueError("Etichette di polarità incomplete o incompatibili con il manifest SR.")
    return manifest


def score_sentences(network, windows, mean, std, device):
    scores = []
    with torch.inference_mode():
        for start in range(0, len(windows), 32):
            x = (windows[start:start + 32] - mean[:, None]) / std[:, None]
            logits, _ = network(torch.from_numpy(x.astype(np.float32, copy=False)).to(device))
            scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
    scores = np.asarray(scores).reshape(-1, 2).mean(axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Il modello ha prodotto punteggi non finiti.")
    return scores


def test_polarity(frame, permutations):
    # The same labelled sentence is seen by each reader. The unit of the
    # permutation is the sentence, with both outcomes averaged over readers.
    pairs = frame[["Subject", "sentence_key"]]
    if pairs.duplicated().any() or len(frame) != frame.Subject.nunique() * frame.sentence_key.nunique():
        raise ValueError("Il test richiede la stessa lista di frasi per ogni lettore.")
    frame = frame.assign(pred_fast=frame.fast_score.ge(THRESHOLD).astype(int))
    fixed = frame.groupby("sentence_key")[["word_count", "polarity"]].nunique()
    if not fixed.eq(1).all().all():
        raise ValueError("Polarità o lunghezza della stessa frase discordanti tra lettori.")
    sentences = frame.groupby("sentence_key").agg(
        fast_fraction=("pred_fast", "mean"), fast_score=("fast_score", "mean"),
        word_count=("word_count", "first"),
        polarity=("polarity", "first"),
    )
    outcomes = ("fast_fraction", "fast_score")
    y = sentences[list(outcomes)].to_numpy()
    length = np.log(sentences.word_count.to_numpy(float))
    baseline = np.column_stack([np.ones(len(y)), length])
    indicators = np.column_stack([sentences.polarity.eq(label) for label in ("negative", "positive")])
    design = np.column_stack([baseline, indicators])
    fitted_null = baseline @ np.linalg.lstsq(baseline, y, rcond=None)[0]
    residual = y - fitted_null
    full_q = np.linalg.qr(design, mode="reduced")[0]
    null_q = np.linalg.qr(baseline, mode="reduced")[0]

    def statistic(vector):
        extra = np.square(full_q.T @ vector).sum(axis=0) - np.square(null_q.T @ vector).sum(axis=0)
        error = np.square(vector - full_q @ (full_q.T @ vector)).sum(axis=0)
        return (np.maximum(extra, 0) / 2) / np.maximum(
            error / (len(vector) - design.shape[1]), np.finfo(float).eps
        )

    observed = statistic(y)
    constant = np.ptp(y, axis=0) <= 1e-12
    observed[constant] = 0
    rng = np.random.default_rng(42)
    hits = np.sum([
        statistic(fitted_null + rng.permutation(residual)) >= observed - 1e-12
        for _ in range(permutations)
    ], axis=0)
    estimated = np.linalg.lstsq(design, y, rcond=None)[0]
    p_values = (hits + 1) / (permutations + 1)
    by_polarity = frame.groupby("polarity").agg(
        sentences=("sentence_key", "nunique"), readings=("pred_fast", "size"),
        fast=("pred_fast", "sum"), mean_fast_score=("fast_score", "mean"),
    ).reindex(POLARITIES)
    by_polarity["slow"] = by_polarity.readings - by_polarity.fast
    by_polarity["fast_pct"] = 100 * by_polarity.fast / by_polarity.readings
    tests = {
        name: {
            "F": float(observed[index]), "p": float(p_values[index]),
            "adjusted_difference_vs_neutral": {
                "negative": float(estimated[2, index]), "positive": float(estimated[3, index]),
            },
        }
        for index, name in enumerate(outcomes)
    }
    return {
        "sentences": len(sentences), "readers": int(frame.Subject.nunique()),
        "readings": len(frame), "fast_threshold": THRESHOLD,
        "permutations": permutations, "permutation_unit": "sentence",
        "method": "outcome ~ log(word_count) + polarity; reduced-model residual permutations",
        "primary_outcome": "fast_fraction",
        "tests": tests,
        "results_by_polarity": by_polarity.to_dict("index"),
    }


def evaluate_readers(frame, profiles):
    scores = frame.groupby("Subject").fast_score.mean()
    thresholds = pd.Series({
        split["test_subjects"][0]: split["threshold_wpm"] for split in plan_for(profiles, "loso")
    })
    readers = profiles.set_index("Subject")[["reading_wpm"]].join(
        thresholds.rename("training_median_wpm"), validate="one_to_one"
    ).join(scores, validate="one_to_one")
    if set(scores.index) != set(readers.index) or readers.isna().any().any():
        raise ValueError("Le predizioni salvate non coprono i lettori dei fold LOSO.")
    readers["true_fast"] = readers.reading_wpm.ge(readers.training_median_wpm)
    readers["pred_fast"] = readers.fast_score.ge(THRESHOLD)
    truth = readers.true_fast
    predicted = readers.pred_fast
    return readers, dict(
        correct_readers=int(truth.eq(predicted).sum()),
        balanced_accuracy=float(balanced_accuracy_score(truth, predicted)),
        auc=float(roc_auc_score(truth, readers.fast_score)),
    )


def audit_saved_predictions(path, manifest, profiles):
    frame = pd.read_csv(path)
    keys = ["Subject", "sentence_key"]
    columns = keys + ["polarity", "word_count"]
    joined = manifest[columns].merge(
        frame[columns], on=keys, how="outer", validate="one_to_one", suffixes=("_expected", "_saved")
    )
    for column in ("polarity", "word_count"):
        if not joined[f"{column}_expected"].eq(joined[f"{column}_saved"]).all():
            raise ValueError("Frasi, polarità o lunghezze del CSV discordanti dal manifest SR.")
    if not frame.fast_score.between(0, 1).all():
        raise ValueError("Il CSV contiene punteggi fast mancanti o fuori da [0, 1].")
    if not frame.pred_speed.eq(np.where(frame.fast_score.ge(THRESHOLD), "fast", "slow")).all():
        raise ValueError("Le classi salvate non corrispondono alla soglia sui punteggi fast.")
    readers, metrics = evaluate_readers(frame, profiles)
    print(f"Incrocio CSV e manifest verificato: {len(frame)} letture, {len(readers)} lettori.")
    print(readers.round(4).to_string())
    print(f"Lettori classificati correttamente: {metrics['correct_readers']}/{len(readers)}")
    print(f"Balanced accuracy: {100 * metrics['balanced_accuracy']:.1f}%")
    print(f"AUC sui lettori: {metrics['auc']:.3f}")


def predict_model(model, manifest, profiles, arrays, groups, short, output, config, device,
                  graph_path, graph):
    if model == pc.RATIO:
        archived = pc.RATIO_RUN / "zuco1_loso"
    elif model in PILOT_MODELS:
        archived = pc.ZUCO1_WHOLE
    else:
        archived = pc.ZUCO1_COMPACT / "whole_sentence_all_models_v1"
    predictions = []
    history = None
    for split in plan_for(profiles, "loso"):
        subject = split["test_subjects"][0]
        fold = split["split"]
        if model == pc.RATIO:
            folder = archived / TASK / SOURCE / f"split_{fold:03d}"
        else:
            folder = archived / TASK / f"{model}_{SOURCE}"
        checkpoint = folder / f"{subject}.pt"
        if not checkpoint.is_file():
            if history is None:
                history = pd.read_csv(archived / "subjects_PROGRESS.csv")
                history = history.loc[history.task.eq(TASK) & history.model.eq(model) & history.source.eq(SOURCE)]
            prior = history.loc[history.Subject.eq(subject)]
            if model == pc.RATIO:
                prior = prior.loc[prior.split.eq(fold)]
            if (len(prior) != 1 or prior.iloc[0].train_subjects.split(";") != split["train_subjects"]
                    or not np.isclose(prior.iloc[0].threshold_wpm, split["threshold_wpm"])):
                raise ValueError(f"{model}/{subject}: parametri originali del fold LOSO non verificabili.")
            folder = output / "refits" / f"split_{fold:03d}"
            folder.mkdir(parents=True, exist_ok=True)
            checkpoint = folder / f"{subject}.pt"
            marker = folder / f"{subject}_COMPLETE.json"
            if not checkpoint.is_file() or not marker.is_file():
                print(f"{model}/{subject}: ricostruisco il checkpoint LOSO dai parametri archiviati.", flush=True)
                with pc.model_context([model]):
                    pc.engine.run_fold(
                        arrays, groups, profiles, model, SOURCE, subject,
                        SimpleNamespace(**prior.iloc[0].to_dict()), graph, folder,
                        SimpleNamespace(epoch_cap=100, batch_size=16), math.inf, fold - 1,
                    )
        completion = pc.read_json(folder / f"{subject}_COMPLETE.json")
        digest = pc.engine.sha(checkpoint)
        if completion["checkpoint_sha256"] != digest:
            raise ValueError(f"{model}/{subject}: checkpoint diverso da quello registrato per il fold.")
        state = pc.common.load_checkpoint(checkpoint)
        if (state["model"] != model or state["source"] != SOURCE
                or state["training_subjects"] != split["train_subjects"]
                or not np.isclose(state["threshold_wpm"], split["threshold_wpm"])):
            raise ValueError(f"{model}/{subject}: checkpoint incompatibile con il fold LOSO.")
        del state
        network, mean, std, _ = load_network(checkpoint, graph_path, config, device)
        rows = manifest.loc[manifest.Subject.eq(subject)].copy()
        rows["fast_score"] = score_sentences(network, short[subject, SOURCE], mean, std, device)
        del network
        rows["pred_speed"] = np.where(rows.fast_score.ge(THRESHOLD), "fast", "slow")
        rows["checkpoint"] = str(checkpoint.resolve())
        rows["checkpoint_sha256"] = digest
        predictions.append(rows)
        print(f"{model}/{subject}: inferenza completata su {len(rows)} frasi.", flush=True)
    return pd.concat(predictions, ignore_index=True)


def resolve_graph(path, labels):
    protocols = (pc.ZUCO1_WHOLE / TASK / "protocol.json",
                 pc.ZUCO1_COMPACT / "whole_sentence_all_models_v1" / "protocol.json")
    expected = {pc.read_json(protocol).get("graph_sha256") for protocol in protocols if protocol.is_file()}
    expected.discard(None)
    if len(expected) > 1:
        raise ValueError("I benchmark ZuCo SR registrano montaggi diversi.")
    if expected and path is None:
        candidates = sorted(set(pc.ROOT.glob("**/*channels*.csv")) | set(pc.ROOT.glob("**/*montage*.csv")))
        path = next((candidate for candidate in candidates if pc.engine.sha(candidate) in expected), None)
        if path is None:
            raise ValueError("Indicare con --graph-csv il montaggio originale ZuCo SR registrato nel protocollo.")
    path, graph = pc.engine.choose_graph(path, labels)
    digest = pc.engine.sha(path)
    if expected and digest not in expected:
        raise ValueError(f"Montaggio diverso da quello registrato per ZuCo SR: {path}")
    return path, graph, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, help="CSV o JSON locale delle etichette SR.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--all-models", action="store_true", help="Confronta i dieci modelli ZuCo SR LOSO.")
    parser.add_argument("--graph-csv", type=Path, help="Montaggio originale ZuCo SR per i modelli a grafo.")
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--audit-predictions", type=Path, help="Verifica predizioni CSV già salvate senza inferenza.")
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error("--permutations deve essere positivo.")
    run = pc.ZUCO1_COMPACT / "three_tasks_SR_v1"
    label_path = find_labels(args.labels)
    manifest = load_sentence_labels(label_path, pd.read_csv(run / "manifest.csv"))
    print(f"Etichette SR: {label_path.resolve()}", flush=True)
    if args.audit_predictions is not None:
        audit_saved_predictions(args.audit_predictions, manifest, pd.read_csv(run / "reader_profiles.csv"))
        return
    arrays, groups, short, profiles, cfg, binding = load_zuco1_inputs(
        pc.ZUCO1_COMPACT, pc.ZUCO1_WHOLE, TASK, [SOURCE]
    )
    config = read_zuco_channels(run / "data_config.json")
    if args.all_models:
        models = [*MODEL_NAMES, pc.RATIO]
        output = args.output or pc.ROOT / "runs/zuco1_sr_score_polarity_all_models"
        graph_path, graph, graph_sha = resolve_graph(args.graph_csv, cfg["channel_labels"])
    else:
        models = [pc.RATIO]
        output = args.output or pc.ROOT / "runs/zuco1_sr_score_polarity"
        graph_path, graph, graph_sha = None, None, None

    for subject, rows in manifest.groupby("Subject"):
        if rows.sentence_key.tolist() != cfg["common_keys"]:
            raise ValueError(f"{subject}: ordine delle frasi incompatibile con la cache.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    comparison = []
    for model in models:
        folder = output / model if args.all_models else output
        use_graph = model in GRAPH_MODELS
        frame = predict_model(
            model, manifest, profiles, arrays, groups, short, folder, config, device,
            graph_path if use_graph else None, graph if use_graph else None
        )
        summary = test_polarity(frame, args.permutations)
        readers, metrics = evaluate_readers(frame, profiles)
        summary.update(model=model, windows_per_sentence=2, input_binding=binding,
                       labels_path=str(label_path.resolve()), labels_sha256=pc.engine.sha(label_path),
                       graph_sha256=graph_sha if use_graph else None, reader_metrics=metrics)
        pc.write_csv(folder / "predictions.csv", frame)
        pc.write_csv(folder / "readers.csv", readers.reset_index())
        pc.write_json(folder / "summary.json", summary)
        by_polarity = pd.DataFrame.from_dict(summary["results_by_polarity"], orient="index")
        pc.write_csv(folder / "by_polarity.csv", by_polarity.rename_axis("polarity").reset_index())
        binary_p = summary["tests"]["fast_fraction"]["p"]
        score_p = summary["tests"]["fast_score"]["p"]
        print(by_polarity.round(3).to_string())
        print(f"{model}: lettori {metrics['correct_readers']}/{len(readers)}, AUC {metrics['auc']:.3f}, "
              f"veloce/lento p={binary_p:.5f}, punteggio continuo p={score_p:.5f}", flush=True)
        comparison.append(dict(model=model, **metrics, binary_p=binary_p, score_p=score_p,
                               **{f"fast_pct_{p}": by_polarity.loc[p, "fast_pct"] for p in POLARITIES}))
    if args.all_models:
        table = pd.DataFrame(comparison)
        for column in ("binary_p", "score_p"):
            ordered = table[column].sort_values()
            table[f"{column}_holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
        pc.write_csv(output / "comparison.csv", table)
        print(table.round(4).to_string(index=False))
    print(f"Risultati: {output.resolve()}")


if __name__ == "__main__":
    main()
