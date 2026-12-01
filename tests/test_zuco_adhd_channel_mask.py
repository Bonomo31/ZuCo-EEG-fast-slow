#!/usr/bin/env python3
"""Compare frozen EEG_GCN on ZuCo 2.0 TSR with all channels and the ADHD mask."""

import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

import paper_common as pc
from models.benchmark_registry import graph_context_from_csv
from test_genet_transfer import COMMON_MAP


ROOT = Path(__file__).resolve().parent
TASK = "TSR"
MODEL = "EEG_GCN"
SOURCE = "eeg"
DEFAULT_CLINICAL_SUMMARY = ROOT / "runs/genet_transfer/adhd/EEG_GCN/summary.json"


class TrainingMeanMasked:
    """Fill dropped raw channels with the fold mean so they normalize to zero."""

    def __init__(self, data, dropped, mean):
        self.data = data
        self.dropped = dropped
        self.fill = mean.reshape(-1)[dropped, None]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        values = np.array(self.data[index], dtype=np.float32, copy=True)
        values[..., self.dropped, :] = self.fill
        return values


def read_clinical_setup(path, cfg):
    summary = pc.read_json(path)
    if summary["dataset"] != "adhd" or summary["model"] != MODEL:
        raise ValueError("Serve il summary.json del test ADHD con EEG_GCN.")
    mapping = summary["channels"]
    if mapping != COMMON_MAP:
        raise ValueError("La mappa ADHD salvata differisce dalla mappa del test sul server.")
    labels = cfg["channel_labels"]
    retained = np.asarray([label in mapping.values() for label in labels], dtype=bool)
    if retained.sum() != 17 or len(labels) != 105 or float(summary["fast_threshold"]) != 0.5:
        raise ValueError("Attesi 17 elettrodi comuni su 105 e soglia 0,5.")
    checkpoint = Path(summary["checkpoint"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint originale del test ADHD assente: {checkpoint}")
    return mapping, retained, checkpoint


def resolve_checkpoint(subject, fold, anchor, source_folder, training_folder,
                       arrays, groups, profiles, graph):
    if subject == anchor.stem:
        return anchor, "adhd_checkpoint"
    original = source_folder / f"{subject}.pt"
    if original.is_file():
        return original, "benchmark"
    rebuilt = training_folder / f"{subject}.pt"
    if not rebuilt.is_file():
        training_folder.mkdir(parents=True, exist_ok=True)
        print(f"{subject}: ricostruisco il checkpoint LOSO dal benchmark.", flush=True)
        pc.engine.run_fold(
            arrays, groups, profiles, MODEL, SOURCE, subject,
            pc.frozen_params(TASK, MODEL), graph, training_folder,
            SimpleNamespace(epoch_cap=100, batch_size=16), math.inf, fold,
        )
    return rebuilt, "refit"


def evaluate_reader(subject, checkpoint, origin, arrays, groups, profiles, graph, dropped):
    others = profiles.loc[profiles.Subject.ne(subject)]
    split = {
        "split": 1, "train_subjects": others.Subject.tolist(), "test_subjects": [subject],
        "threshold_wpm": float(others.reading_wpm.median()),
    }
    saved = pc.common.load_checkpoint(checkpoint)
    mean = np.asarray(saved["mean"])
    if mean.size != 105 or not np.isfinite(mean).all():
        raise ValueError(f"{checkpoint}: scaler del checkpoint incompatibile.")
    key = subject, SOURCE
    masked = {key: TrainingMeanMasked(arrays[key], dropped, mean)}
    full = pc.common.evaluate_group(checkpoint, arrays, groups, profiles, split, MODEL, SOURCE, graph)[0]
    restricted = pc.common.evaluate_group(checkpoint, masked, groups, profiles, split, MODEL, SOURCE, graph)[0]
    return {
        "reader": subject, "reading_wpm": full["reading_wpm"],
        "training_median_wpm": full["threshold_wpm"], "true_fast": full["y_true"],
        "fast_score_full": full["pred_prob"], "fast_score_mask17": restricted["pred_prob"],
        "pred_fast_full": full["pred_label"], "pred_fast_mask17": restricted["pred_label"],
        "correct_full": full["correct"], "correct_mask17": restricted["correct"],
        "checkpoint_origin": origin, "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": pc.engine.sha(checkpoint),
    }


def metrics(frame, condition):
    truth = frame.true_fast
    scores = frame[f"fast_score_{condition}"]
    prediction = frame[f"pred_fast_{condition}"]
    return {
        "condition": condition, "readers": len(frame), "correct": int(prediction.eq(truth).sum()),
        "accuracy": float(prediction.eq(truth).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(truth, prediction)),
        "auc": float(roc_auc_score(truth, scores)),
        "confusion_true_rows_pred_cols_slow_fast": confusion_matrix(truth, prediction, labels=[0, 1]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical-summary", type=Path, default=DEFAULT_CLINICAL_SUMMARY)
    parser.add_argument("--graph-csv", type=Path, default=ROOT / "metadata/ZuCo2_channels_HydroCel129_template.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/zuco2_tsr_adhd_mask_loso")
    args = parser.parse_args()

    arrays, groups, profiles, cfg, input_binding = pc.load_zuco2(TASK, [SOURCE])
    mapping, keep, anchor = read_clinical_setup(args.clinical_summary, cfg)
    if len(profiles) != 18 or anchor.stem not in set(profiles.Subject):
        raise ValueError("Attesa la coorte ZuCo 2.0 TSR di 18 lettori con il fold usato per ADHD.")
    graph = graph_context_from_csv(args.graph_csv, verified=True)
    if graph["channel_labels"] != cfg["channel_labels"]:
        raise ValueError("L'ordine dei canali del grafo differisce dalla configurazione ZuCo.")
    source_folder = pc.ZUCO2_RUN / TASK / "EEG_GCN_eeg"
    rows = []
    for fold, subject in enumerate(profiles.Subject):
        checkpoint, origin = resolve_checkpoint(
            subject, fold, anchor, source_folder, args.output / "refit_checkpoints",
            arrays, groups, profiles, graph,
        )
        row = evaluate_reader(subject, checkpoint, origin, arrays, groups, profiles, graph, ~keep)
        rows.append(row)
        print(f"{subject}: punteggio 105={row['fast_score_full']:.4f}, "
              f"17={row['fast_score_mask17']:.4f}, checkpoint={origin}", flush=True)

    frame = pd.DataFrame(rows)
    full = metrics(frame, "full")
    mask17 = metrics(frame, "mask17")
    summary = {
        "dataset": "ZuCo 2.0", "task": TASK, "model": MODEL, "validation": "LOSO",
        "threshold_fast": 0.5, "clinical_channel_map": mapping, "masked_channels": int((~keep).sum()),
        "masking": "zero after checkpoint scaling; same frozen weights and test windows",
        "clinical_summary": str(args.clinical_summary.resolve()), "graph_sha256": pc.engine.sha(args.graph_csv),
        "input_binding": input_binding, "full": full, "mask17": mask17,
        "delta_balanced_accuracy_pp": 100 * (mask17["balanced_accuracy"] - full["balanced_accuracy"]),
        "delta_auc": mask17["auc"] - full["auc"],
    }
    pc.write_csv(args.output / "predictions.csv", frame)
    pc.write_csv(args.output / "metrics.csv", pd.DataFrame([full, mask17]))
    pc.write_json(args.output / "summary.json", summary)
    for row in (full, mask17):
        print(f"{row['condition']:>6}: {row['correct']}/{row['readers']} corretti, "
              f"BA={100 * row['balanced_accuracy']:.1f}%, AUC={row['auc']:.3f}")
    print(f"Δ balanced accuracy (17 − 105): {summary['delta_balanced_accuracy_pp']:+.1f} pp")
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
