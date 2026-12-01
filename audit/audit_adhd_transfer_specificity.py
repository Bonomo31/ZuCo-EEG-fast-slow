#!/usr/bin/env python3
"""Compare ZuCo WPM and EEG amplitude targets on the same ADHD participants."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import paper_common as pc
from audit_clinical_revision import concordance, confidence_intervals
from audit_eeg_power_topography import rereference
from audit_reference_transfer import EmbedChannels
from run_ratiowavenet_rdwt_zuco import bind
from test_genet_transfer import COMMON_MAP, DEFAULT_DATA, cohort_rows, predict, prepare_cohort

TASK = "TSR"
MODELS = ("EEG_GCN", pc.RATIO)
REFERENCES = ("shared_average", "recorded")


def amplitude_indices(reading):
    # Limit temporary RMS arrays to one reader at a time.
    return {subject: float(np.median(np.sqrt(np.einsum("wct,wct->wc", x, x) / x.shape[-1])))
            for subject, x in reading.items()}


def amplitude_labels(profiles, train, rms):
    wpm = profiles.set_index("Subject").loc[train, "reading_wpm"]
    if not np.isfinite(wpm).all() or not all(np.isfinite(rms[s]) for s in train):
        raise ValueError("WPM o ampiezze non finite.")
    order = sorted(train, key=lambda subject: (rms[subject], subject))
    surrogate = pd.Series(np.sort(wpm.to_numpy()), index=order)
    if surrogate.loc[order].diff().eq(0).any() or pd.Series([rms[s] for s in order]).duplicated().any():
        raise ValueError("Valori WPM o RMS a pari merito nel training. Verificare le etichette.")
    return profiles.assign(reading_wpm=profiles.Subject.map(surrogate).fillna(profiles.reading_wpm))


def fits(args, archives, raw, groups, profiles, clinical, channels, picks, graph):
    for reference in args.references:
        reading = {s: rereference(x, reference) for s, x in raw.items()}
        rms = amplitude_indices(reading)
        arrays = {(s, "eeg"): EmbedChannels(x, picks) for s, x in reading.items()}
        patients = [(s, label, rereference(x, reference)) for s, label, x in clinical]
        for model, history in archives.items():
            for split, part in history.groupby("split"):
                prior = part.iloc[0]
                train = prior.train_subjects.split(";")
                test = prior.test_subjects.split(";")
                if (len(test) != len(part) or set(test) != set(part.Subject)
                        or set(train) & set(test) or set(train + test) != set(profiles.Subject)
                        or part[["train_subjects", "test_subjects", "threshold_wpm",
                                 "learning_rate_selected", "epochs_selected"]].nunique().ne(1).any()):
                    raise ValueError(f"Split storico incoerente: {model}/{split}")
                cutoff = profiles.set_index("Subject").loc[train, "reading_wpm"].median()
                if not np.isclose(cutoff, prior.threshold_wpm):
                    raise ValueError(f"Soglia storica incoerente: {model}/{split}")
                plan = dict(split=int(split), train_subjects=train, test_subjects=test, threshold_wpm=cutoff)
                alternate = amplitude_labels(profiles, train, rms)
                wpm_group = profiles.set_index("Subject").loc[train, "reading_wpm"].ge(cutoff)
                amp_group = alternate.set_index("Subject").loc[train, "reading_wpm"].ge(cutoff)
                assignments = pd.DataFrame(dict(
                    subject=train, rms=[rms[s] for s in train], wpm_fast=wpm_group.to_numpy(),
                    amplitude_high=amp_group.to_numpy(),
                ))
                directory = args.output / reference / model / f"split_{split:02d}"
                pc.write_csv(directory / "assignments.csv", assignments)
                first = test[0]
                for seed in args.seeds:
                    for target, training in (("wpm", profiles), ("amplitude", alternate)):
                        folder = directory / f"seed_{seed}" / target
                        folder.mkdir(parents=True, exist_ok=True)
                        ckpt, marker = folder / f"{first}.pt", folder / f"{first}_COMPLETE.json"
                        if not marker.is_file():
                            subset = training.loc[training.Subject.isin([*train, first])]
                            if [s for s in subset.Subject if s != first] != train:
                                raise ValueError("Ordine di training diverso dall'archivio.")
                            print(f"{reference}/{model}/split {split}/seed {seed}/{target}: training.", flush=True)
                            with pc.model_context([model]):
                                pc.engine.run_fold(
                                    arrays, groups, subset, model, "eeg", first, prior,
                                    graph if model == "EEG_GCN" else None, folder,
                                    SimpleNamespace(epoch_cap=100, batch_size=16), math.inf,
                                    int(split) - 1 + 100 * seed,
                                )
                        digest = pc.read_json(marker)["checkpoint_sha256"]
                        if pc.engine.sha(ckpt) != digest:
                            raise ValueError(f"Checkpoint incoerente: {ckpt}")
                        saved = folder / "adhd_scores.csv"
                        if saved.is_file():
                            scores = pd.read_csv(saved, dtype={"participant_id": str})
                        else:
                            scores, actual = predict(
                                patients, ckpt, args.graph_csv if model == "EEG_GCN" else None, channels
                            )
                            if actual != model:
                                raise ValueError(f"Modello inatteso: {actual}")
                            scores["checkpoint_sha256"] = digest
                            pc.write_csv(saved, scores)
                        expected = [(s, label) for s, label, _ in patients]
                        if (list(zip(scores.participant_id, scores.clinical_label)) != expected
                                or not scores.checkpoint_sha256.eq(digest).all()
                                or not scores.pred_fast_score.between(0, 1).all()):
                            raise ValueError(f"Predizioni incoerenti: {saved}")
                        yield scores.assign(reference=reference, model=model, split=split, seed=seed,
                                            target=target, train_group_agreement=float((wpm_group == amp_group).mean()))
        del arrays, reading, patients


def report(predictions, output):
    rows, matrices = [], {}
    cases = None
    for (reference, model, target, split, seed), part in predictions.groupby(
        ["reference", "model", "target", "split", "seed"]
    ):
        labels = part.clinical_label.eq("adhd").to_numpy()
        if cases is None:
            cases = labels
        scores = part.pred_fast_score.to_numpy()
        name = (reference, model, target)
        matrices.setdefault(name, []).append(scores)
        rows.append(dict(reference=reference, model=model, target=target, split=split, seed=seed,
                         auc=roc_auc_score(labels, scores), ba=balanced_accuracy_score(labels, scores >= .5),
                         train_group_agreement=part.train_group_agreement.iloc[0]))
    detail = pd.DataFrame(rows)
    keys = ["reference", "model", "target"]
    seeds = detail.groupby([*keys, "seed"])[["auc", "ba"]].mean().reset_index()
    summary = seeds.groupby(keys).agg(
        auc=("auc", "mean"), ba=("ba", "mean"), seeds=("seed", "size"), seed_auc_sd=("auc", "std"),
        seed_auc_min=("auc", "min"), seed_auc_max=("auc", "max"),
    ).join(detail.groupby(keys).agg(
        fold_seed_auc_sd=("auc", "std"), train_group_agreement=("train_group_agreement", "mean"),
    )).reset_index()
    matrices = {name: concordance(np.stack(values), cases).mean(axis=0) for name, values in matrices.items()}
    intervals = {}
    for (reference, model, target), matrix in matrices.items():
        intervals[f"{reference}/{model}/{target}"] = matrix
        if target == "wpm":
            intervals[f"{reference}/{model}/wpm_minus_amplitude"] = matrix - matrices[reference, model, "amplitude"]
    ci = pd.DataFrame(confidence_intervals(intervals))
    for name, table in (("scores", predictions), ("fold_metrics", detail),
                        ("seed_metrics", seeds), ("summary", summary), ("clinical_ci", ci)):
        pc.write_csv(output / f"{name}.csv", table)
    print(summary.round(4).to_string(index=False))
    print(ci.round(4).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA / "adhd")
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/adhd_transfer_specificity")
    parser.add_argument("--graph-csv", type=Path,
                        default=pc.ROOT / "metadata/ZuCo2_channels_HydroCel129_template.csv")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--splits", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--references", nargs="+", choices=REFERENCES, default=REFERENCES)
    args = parser.parse_args()
    if (min(args.seeds) < 0 or not set(args.splits) <= set(range(1, 11))
            or any(len(set(values)) != len(values)
                   for values in (args.seeds, args.splits, args.models, args.references))):
        parser.error("Usare opzioni univoche, seed non negativi e split tra 1 e 10.")
    paths = {
        "EEG_GCN": pc.ZUCO2_HOLDOUT_RUN / "subjects_PROGRESS.csv",
        pc.RATIO: pc.RATIO_RUN / "zuco2_random" / "subjects_PROGRESS.csv",
    }
    archives = {}
    for model in args.models:
        history = pd.read_csv(paths[model])
        history = history.loc[history.task.eq(TASK) & history.model.eq(model)
                              & history.source.eq("eeg") & history.split.isin(args.splits)]
        if set(history.split) != set(args.splits):
            raise ValueError(f"Mancano split storici per {model}: {paths[model]}")
        archives[model] = history
    if len(archives) == 2:
        rosters = [frame.groupby("split")[["train_subjects", "test_subjects"]].first()
                   for frame in archives.values()]
        if not rosters[0].equals(rosters[1]):
            raise ValueError("Gli split storici dei due modelli non coincidono.")
    arrays, groups, profiles, config, inputs = pc.load_zuco2(TASK, ["eeg"])
    channels = [name.upper() for name in config["channel_labels"]]
    picks = [channels.index(name) for name in COMMON_MAP.values()]
    graph = None
    graph_hash = None
    if "EEG_GCN" in args.models:
        from models.benchmark_registry import graph_context_from_csv

        graph_hash = pc.engine.sha(args.graph_csv)
        binding = pc.read_json(pc.ZUCO2_RUN / TASK / "graph_binding.json")
        if graph_hash != binding["sha256"]:
            raise ValueError("Il CSV del grafo differisce dal benchmark.")
        graph = graph_context_from_csv(args.graph_csv, channels=105, verified=True)
        if [name.upper() for name in graph["channel_labels"]] != channels:
            raise ValueError("Ordine dei canali del grafo incoerente.")
    entries = cohort_rows("adhd", args.data)
    if len({path.stem for path, _ in entries}) != len(entries):
        raise ValueError("Identificativi ADHD non univoci.")
    bind(args.output / "protocol.json", dict(
        script=pc.engine.sha(Path(__file__)), engine=pc.engine.sha(Path(pc.engine.__file__)),
        zuco_inputs=inputs, graph=graph_hash, channels=dict(COMMON_MAP),
        archives={model: pc.engine.sha(paths[model]) for model in args.models},
        clinical_files={path.name: pc.engine.sha(path) for path, _ in entries},
        seeds=args.seeds, splits=args.splits, models=list(args.models), references=list(args.references),
        clinical_windows=120,
    ))
    clinical, _ = prepare_cohort("adhd", args.data, 120)
    raw = {s: arrays[s, "eeg"][:, picks] for s in profiles.Subject}
    del arrays
    frames = list(fits(args, archives, raw, groups, profiles, clinical, channels, picks, graph))
    report(pd.concat(frames, ignore_index=True), args.output)
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
