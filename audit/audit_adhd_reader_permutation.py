#!/usr/bin/env python3
"""Compare WPM transfer to reader-level permutations under the matched ADHD protocol."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import paper_common as pc
from audit_adhd_transfer_specificity import COMMON_MAP, DEFAULT_DATA, EmbedChannels, TASK, rereference
from models.benchmark_registry import graph_context_from_csv
from run_ratiowavenet_rdwt_zuco import bind
from test_genet_transfer import cohort_rows, predict, prepare_cohort

MODEL = "EEG_GCN"
REFERENCE = "shared_average"


def reader_orders(size, count, rng):
    yield np.arange(size)
    seen = {tuple(range(size))}
    while len(seen) <= count:
        order = tuple(int(i) for i in rng.permutation(size))
        if order not in seen:
            seen.add(order)
            yield np.array(order)


def agreement(left, right):
    fraction = np.mean(left == right)
    return float(max(fraction, 1 - fraction))


def split_inputs(path, splits):
    history = pd.read_csv(path)
    history = history[history.model.eq(MODEL) & history.task.eq(TASK)
                      & history.source.eq("eeg") & history.split.isin(splits)]
    for split, part in history.groupby("split"):
        prior = part.iloc[0]
        train, test = prior.train_subjects.split(";"), prior.test_subjects.split(";")
        if (len(test) != len(part) or set(test) != set(part.Subject) or set(train) & set(test)
                or part[["train_subjects", "test_subjects", "threshold_wpm",
                         "learning_rate_selected", "epochs_selected"]].nunique().ne(1).any()):
            raise ValueError(f"Split incoerente: {split}")
        yield int(split), prior, train, test


def run(args, archives, arrays, groups, profiles, clinical, channels, graph):
    original = profiles.set_index("Subject").reading_wpm
    cases = np.array([label == "adhd" for _, label, _ in clinical])
    null = []
    for draw, order in enumerate(reader_orders(len(original), args.permutations, np.random.default_rng(args.rng))):
        permuted = original if draw == 0 else pd.Series(original.to_numpy()[order], index=original.index)
        training = profiles.assign(reading_wpm=profiles.Subject.map(permuted))
        metrics, wpm_overlap, rms_overlap = [], [], []
        for split, prior, train, test in archives:
            path = args.matched / REFERENCE / MODEL / f"split_{split:02d}"
            classes = pd.read_csv(path / "assignments.csv").set_index("subject").loc[train]
            truth = original.loc[train] >= original.loc[train].median()
            if (set(train + test) != set(profiles.Subject) or not np.array_equal(truth, classes.wpm_fast)
                    or not np.isclose(original.loc[train].median(), prior.threshold_wpm)):
                raise ValueError(f"Assegnazioni storiche incoerenti: {path}")
            group = permuted.loc[train] >= permuted.loc[train].median()
            if group.sum() != truth.sum():
                raise ValueError("Il numero di lettori per classe è cambiato.")
            wpm_overlap.append(agreement(group, classes.wpm_fast))
            rms_overlap.append(agreement(group, classes.amplitude_high))
            first = test[0]
            for seed in args.seeds:
                folder = (args.output / f"draw_{draw:04d}" / f"split_{split:02d}" / f"seed_{seed}")
                if draw == 0:
                    observed = path / f"seed_{seed}" / "wpm"
                    scores = pd.read_csv(observed / "adhd_scores.csv", dtype={"participant_id": str})
                    marker = pc.read_json(observed / f"{first}_COMPLETE.json")
                    if not scores.checkpoint_sha256.eq(marker["checkpoint_sha256"]).all():
                        raise ValueError(f"Predizioni osservate incoerenti: {observed}")
                else:
                    folder.mkdir(parents=True, exist_ok=True)
                    saved = folder / "adhd_scores.csv"
                    checkpoint = folder / f"{first}.pt"
                    marker_path = folder / f"{first}_COMPLETE.json"
                    if saved.is_file():
                        scores = pd.read_csv(saved, dtype={"participant_id": str})
                    else:
                        if not marker_path.is_file():
                            subset = training.loc[training.Subject.isin([*train, first])]
                            if [s for s in subset.Subject if s != first] != train:
                                raise ValueError("Ordine dei lettori diverso dal training originale.")
                            pc.engine.run_fold(
                                arrays, groups, subset, MODEL, "eeg", first, prior, graph, folder,
                                SimpleNamespace(epoch_cap=100, batch_size=16), math.inf,
                                split - 1 + 100 * seed,
                            )
                        marker = pc.read_json(marker_path)
                        if marker["checkpoint_sha256"] != pc.engine.sha(checkpoint):
                            raise ValueError(f"Checkpoint incoerente: {checkpoint}")
                        scores, actual = predict(clinical, checkpoint, args.graph_csv, channels)
                        if actual != MODEL:
                            raise ValueError(f"Modello inatteso: {actual}")
                        scores["checkpoint_sha256"] = marker["checkpoint_sha256"]
                        pc.write_csv(saved, scores)
                    marker = pc.read_json(marker_path)
                    if not scores.checkpoint_sha256.eq(marker["checkpoint_sha256"]).all():
                        raise ValueError(f"Predizioni incoerenti: {saved}")
                    # The permutation comparison only needs participant scores.
                    checkpoint.unlink(missing_ok=True)
                expected = [(s, label) for s, label, _ in clinical]
                if (list(zip(scores.participant_id, scores.clinical_label)) != expected
                        or not scores.pred_fast_score.between(0, 1).all()):
                    raise ValueError("Coorte o punteggi inattesi.")
                metrics.append(roc_auc_score(cases, scores.pred_fast_score))
        auc = float(np.mean(metrics))
        null.append(dict(draw=draw, auc=auc, wpm_agreement=np.mean(wpm_overlap),
                         rms_agreement=np.mean(rms_overlap),
                         assignment=";".join(f"{s}={original.index[i]}" for s, i in zip(original.index, order))))
        pc.write_csv(args.output / "permutations.csv", null)
        print(f"Partizione {draw}/{args.permutations} · AUC {auc:.4f}", flush=True)
    return pd.DataFrame(null)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", type=Path, default=pc.ROOT / "runs/adhd_transfer_specificity")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA / "adhd")
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/adhd_reader_permutation")
    parser.add_argument("--graph-csv", type=Path,
                        default=pc.ROOT / "metadata/ZuCo2_channels_HydroCel129_template.csv")
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--splits", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--rng", type=int, default=42)
    args = parser.parse_args()
    protocol = pc.read_json(args.matched / "protocol.json")
    if (args.permutations < 1 or args.rng < 0 or not set(args.seeds) <= set(protocol["seeds"])
            or not set(args.splits) <= set(protocol["splits"])
            or len(set(args.seeds)) != len(args.seeds) or len(set(args.splits)) != len(args.splits)):
        parser.error("Usare seed e split univoci del confronto appaiato e almeno una permutazione.")
    path = pc.ZUCO2_HOLDOUT_RUN / "subjects_PROGRESS.csv"
    inputs = cohort_rows("adhd", args.data)
    clinical_hashes = {file.name: pc.engine.sha(file) for file, _ in inputs}
    if (pc.engine.sha(path) != protocol["archives"][MODEL]
            or pc.engine.sha(args.graph_csv) != protocol["graph"]
            or pc.engine.sha(Path(pc.engine.__file__)) != protocol["engine"]
            or clinical_hashes != protocol["clinical_files"] or protocol["channels"] != COMMON_MAP):
        raise ValueError("Gli input differiscono dal confronto appaiato.")
    archives = list(split_inputs(path, args.splits))
    if {split for split, *_ in archives} != set(args.splits):
        raise ValueError("Mancano split archiviati.")
    raw, groups, profiles, config, binding = pc.load_zuco2(TASK, ["eeg"])
    if (binding != protocol["zuco_inputs"] or len(profiles) != 18
            or profiles.reading_wpm.duplicated().any() or not np.isfinite(profiles.reading_wpm).all()):
        raise ValueError("Profili o input ZuCo incoerenti.")
    channels = [name.upper() for name in config["channel_labels"]]
    graph = graph_context_from_csv(args.graph_csv, channels=105, verified=True)
    picks = [channels.index(name) for name in COMMON_MAP.values()]
    arrays = {key: EmbedChannels(rereference(x[:, picks], REFERENCE), picks) for key, x in raw.items()}
    del raw
    records, _ = prepare_cohort("adhd", args.data, protocol["clinical_windows"])
    clinical = [(s, label, rereference(x, REFERENCE)) for s, label, x in records]
    bind(args.output / "protocol.json", dict(
        matched_sha256=pc.engine.sha(args.matched / "protocol.json"),
        script_sha256=pc.engine.sha(Path(__file__)), seeds=args.seeds, splits=args.splits,
        permutations=args.permutations, rng=args.rng, model=MODEL, reference=REFERENCE,
        statistic="mean ADHD AUC across matched splits and seeds",
        primary="one-sided Monte Carlo permutation p, threshold 0.05",
        exploratory_filter="average orientation-invariant agreement < 0.80 with both WPM and RMS",
    ))
    table = run(args, archives, arrays, groups, profiles, clinical, channels, graph)
    observed = table.auc.iloc[0]
    null = table.iloc[1:]
    distant = null[(null.wpm_agreement < .8) & (null.rms_agreement < .8)]
    summary = dict(observed_auc=float(observed), permutations=len(null),
                   p=float((1 + (null.auc >= observed).sum()) / (1 + len(null))),
                   null_auc_q95=float(null.auc.quantile(.95)), distant_count=len(distant),
                   distant_auc_q95=float(distant.auc.quantile(.95)) if len(distant) else None)
    pc.write_json(args.output / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
