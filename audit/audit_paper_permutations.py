#!/usr/bin/env python3
"""Matched reader-level permutation, amplitude equalization and training-reader audits."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import paper_common as pc
from audit_adhd_reader_permutation import agreement, reader_orders
from audit_clinical_revision import concordance, confidence_intervals
from audit_eeg_power_topography import rereference
from audit_reference_transfer import EmbedChannels
from audit_spectral_transfer import COMMON_NAMES
from explain_epilepsy_transfer import DEFAULT_DATA as EPILEPSY_DATA, DEFAULT_TRANSFER, score
from models.benchmark_registry import graph_context_from_csv, make_benchmark_model
from run_ratiowavenet_rdwt_zuco import bind
from test_epilepsy_transfer import extract_windows, read_manifest, read_recording
from test_genet_transfer import COMMON_MAP, DEFAULT_DATA, cohort_rows, prepare_cohort

MODES = ("zuco", "adhd", "replicas", "epilepsy", "equalized", "matched-zuco", "leave-one-reader-out")
TASK = "TSR"


class Equalized:
    def __init__(self, windows):
        self.windows = windows
        self.rms = np.sqrt(np.einsum("wct,wct->c", windows, windows)
                           / (len(windows) * windows.shape[-1]))
        self.rms[self.rms == 0] = 1

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, item):
        return self.windows[item] / self.rms[:, None]


def clinical_inputs(args, reference):
    result, files = {}, {}
    if args.mode == "epilepsy":
        setup = pc.read_json(args.epilepsy_setup)
        mapping = {name: setup["channel_map"][name] for name in COMMON_NAMES}
        rows = []
        for row in read_manifest(args.epilepsy_data):
            file = args.epilepsy_data / row["mat_file"]
            subject = row["participant_id"]
            signal, channels, rate, _ = read_recording(file, subject)
            windows = extract_windows(signal[[channels.index(c) for c in mapping]], rate,
                                      setup["windows_per_participant"]) * setup["amplitude_scale"]
            rows.append((subject, row["clinical_label"], rereference(windows, reference)))
            files[str(file)] = pc.engine.sha(file)
        result["epilepsy"] = rows
    else:
        mapping = COMMON_MAP
        cohorts = {"adhd": ["adhd"], "replicas": ["parkinson", "mci"],
                   "leave-one-reader-out": ["adhd"]}.get(args.mode, [])
        for dataset in cohorts:
            folder = args.data / dataset
            files.update({str(f): pc.engine.sha(f) for f, _ in cohort_rows(dataset, folder)})
            rows, _ = prepare_cohort(dataset, folder, 120)
            result[dataset] = [(s, label, rereference(x, reference)) for s, label, x in rows]
    return mapping, result, files


def plans(args, history, profiles, model):
    if args.mode == "leave-one-reader-out":
        prior = pc.frozen_params(TASK, model)
        for i, reader in enumerate(profiles.Subject, 1):
            yield i, prior, [s for s in profiles.Subject if s != reader], [reader]
        return
    for split, part in history.groupby("split"):
        if split not in args.splits:
            continue
        row = part.iloc[0]
        train, test = row.train_subjects.split(";"), row.test_subjects.split(";")
        if (len(train) != len(set(train)) or len(test) != len(part) or set(test) != set(part.Subject)
                or set(train) & set(test) or set(train + test) != set(profiles.Subject)
                or part[["train_subjects", "test_subjects", "threshold_wpm",
                         "learning_rate_selected", "epochs_selected"]].nunique().ne(1).any()):
            raise ValueError(f"Split incoerente: {split}")
        yield int(split), row, train, test


def evaluate_clinical(state, model, graph, picks, cohorts, device, initialization=None):
    if initialization is not None:
        torch.manual_seed(initialization)
    network = make_benchmark_model(model, 105, 250, state["model_options"], graph)
    if initialization is None:
        network.load_state_dict(state["state_dict"], strict=True)
    network = network.to(device).eval()
    mean = np.asarray(state["mean"], dtype=np.float32).reshape(105)[picks, None]
    std = np.asarray(state["std"], dtype=np.float32).reshape(105)[picks, None]
    rows = []
    for dataset, cohort in cohorts.items():
        for subject, label, windows in cohort:
            tensor = np.zeros((len(windows), 105, 250), dtype=np.float32)
            tensor[:, picks] = (windows - mean) / std
            rows.append(dict(dataset=dataset, subject=subject, positive=label != "control",
                             score=score(network, tensor, device)))
    return rows


def fit(args, folder, arrays, groups, profiles, target, prior, train, test, split, seed,
        model, graph, picks, cohorts, archived):
    saved = folder / "result.csv"
    if saved.is_file():
        return pd.read_csv(saved, dtype={"subject": str})
    folder.mkdir(parents=True, exist_ok=True)
    first = test[0]
    cutoff = float(target.loc[train].median())
    plan = dict(split=split, train_subjects=train, test_subjects=test, threshold_wpm=cutoff)
    training = profiles.assign(reading_wpm=profiles.Subject.map(target))
    subset = training.loc[training.Subject.isin([*train, first])]
    if [s for s in subset.Subject if s != first] != train:
        raise ValueError("Ordine dei lettori di training incoerente.")
    checkpoint = folder / f"{first}.pt"
    marker = folder / f"{first}_COMPLETE.json"
    seed_index = (0 if args.mode == "leave-one-reader-out" else split - 1) + 100 * seed
    with pc.model_context([model]):
        if archived is not None:
            rows = [dict(dataset=args.version, subject=row.Subject, positive=bool(row.y_true),
                         score=row.pred_prob, condition="wpm") for row in archived.itertuples()]
        else:
            if not marker.is_file():
                pc.engine.run_fold(arrays, groups, subset, model, "eeg", first, prior, graph, folder,
                                   SimpleNamespace(epoch_cap=100, batch_size=16), math.inf, seed_index)
            if pc.read_json(marker)["checkpoint_sha256"] != pc.engine.sha(checkpoint):
                raise ValueError(f"Checkpoint incoerente: {checkpoint}")
            if cohorts:
                state = pc.common.load_checkpoint(checkpoint)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                rows = [dict(row, condition="fit") for row in
                        evaluate_clinical(state, model, graph, picks, cohorts, device)]
                if args.draw == 0:
                    rows.extend(dict(row, condition="initial") for row in evaluate_clinical(
                        state, model, graph, picks, cohorts, device, 42 + 100 * seed_index + 99))
            else:
                reading = pc.common.evaluate_group(checkpoint, arrays, groups, training, plan,
                                                   model, "eeg", graph)
                rows = [dict(dataset=args.version, subject=r["Subject"], positive=bool(r["y_true"]),
                             score=r["pred_prob"], condition="fit") for r in reading]
    table = pd.DataFrame(rows)
    pc.write_csv(saved, table)
    if not args.keep_checkpoints:
        checkpoint.unlink(missing_ok=True)
    return table


def analyze(detail, output):
    group = ["dataset", "draw", "condition"]
    draws = detail.groupby(group).agg(
        auc=("auc", "mean"), valid_fits=("auc", "count"), total_fits=("auc", "size"),
        wpm_agreement=("wpm_agreement", "mean"), rms_agreement=("rms_agreement", "mean"),
    ).reset_index()
    pc.write_csv(output / "fold_metrics.csv", detail)
    pc.write_csv(output / "permutations.csv", draws)
    results = []
    for dataset, part in draws.groupby("dataset"):
        observed = part[(part.draw == 0) & part.condition.isin(["wpm", "fit"])].iloc[0]
        null = part.loc[(part.draw > 0) & part.condition.eq("fit"), "auc"].dropna()
        rms = part.loc[part.condition.eq("rms"), "auc"]
        initial = part.loc[part.condition.eq("initial"), "auc"]
        fit_values = detail.loc[detail.dataset.eq(dataset) & detail.draw.eq(0)
                                & detail.condition.isin(["fit", "wpm"]), "auc"]
        results.append(dict(dataset=dataset, observed_auc=observed.auc, observed_valid_fits=observed.valid_fits,
                            rms_auc=rms.mean(), initial_auc=initial.mean(), permutations=len(null),
                            null_median=null.median(), null_q95=null.quantile(.95),
                            p=(1 + (null >= observed.auc).sum()) / (1 + len(null)) if len(null) else np.nan,
                            observed_fold_auc_sd=fit_values.std(), observed_fold_auc_min=fit_values.min(),
                            observed_fold_auc_max=fit_values.max()))
    report = pd.DataFrame(results)
    pc.write_csv(output / "summary.csv", report)
    print(report.round(5).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--version", choices=["zuco1", "zuco2"], default="zuco2")
    parser.add_argument("--reference", choices=["shared_average", "recorded"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--splits", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--permutations", type=int)
    parser.add_argument("--rng", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epilepsy-data", type=Path, default=EPILEPSY_DATA)
    parser.add_argument("--epilepsy-setup", type=Path, default=DEFAULT_TRANSFER / "summary.json")
    parser.add_argument("--graph-csv", type=Path,
                        default=pc.ROOT / "metadata/ZuCo2_channels_HydroCel129_template.csv")
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()
    args.reference = args.reference or ("recorded" if args.mode == "zuco" else "shared_average")
    args.seeds = args.seeds or ([1] if args.mode == "adhd" else [0])
    args.permutations = args.permutations if args.permutations is not None else (
        0 if args.mode in {"equalized", "matched-zuco", "leave-one-reader-out"} else 200)
    if (args.permutations < 0 or min(args.seeds) < 0 or args.rng < 0
            or len(set(args.seeds)) != len(args.seeds) or len(set(args.splits)) != len(args.splits)
            or not set(args.splits) <= set(range(1, 11))):
        parser.error("Seed, split o numero di permutazioni non validi.")
    if args.version != "zuco2" and args.mode != "zuco":
        parser.error("ZuCo 1.0 è disponibile solo per il benchmark di lettura.")
    if args.mode == "zuco" and args.reference != "recorded":
        parser.error("Il benchmark storico usa il riferimento originale e 105 canali.")
    args.output = args.output or pc.ROOT / "runs/paper_audits" / f"{args.mode}_{args.version}_{args.reference}"
    model = pc.RATIO if args.mode in {"zuco", "epilepsy", "equalized", "matched-zuco"} else "EEG_GCN"
    archive = (pc.RATIO_RUN / f"{args.version}_random" if model == pc.RATIO
               else pc.ZUCO2_HOLDOUT_RUN) / "subjects_PROGRESS.csv"
    history = pd.read_csv(archive)
    history = history[history.task.eq(TASK) & history.model.eq(model) & history.source.eq("eeg")]
    loader = pc.load_zuco2 if args.version == "zuco2" else pc.load_zuco1
    raw, groups, profiles, config, inputs = loader(TASK, ["eeg"])
    original = profiles.set_index("Subject").reading_wpm
    if original.duplicated().any() or not np.isfinite(original).all():
        raise ValueError("Servono valori WPM distinti e finiti.")
    splits = list(plans(args, history, profiles, model))
    if args.mode != "leave-one-reader-out" and {r[0] for r in splits} != set(args.splits):
        raise ValueError("Mancano split storici.")
    mapping, cohorts, files = clinical_inputs(args, args.reference)
    if args.mode in {"equalized", "matched-zuco"}:
        setup = pc.read_json(args.epilepsy_setup)
        mapping = {name: setup["channel_map"][name] for name in COMMON_NAMES}
    channels = [name.upper() for name in config["channel_labels"]]
    graph = None
    if model == "EEG_GCN":
        expected = pc.read_json(pc.ZUCO2_RUN / TASK / "graph_binding.json")["sha256"]
        if pc.engine.sha(args.graph_csv) != expected:
            raise ValueError("Il grafo differisce dal benchmark.")
        graph = graph_context_from_csv(args.graph_csv, channels=105, verified=True)
        if [name.upper() for name in graph["channel_labels"]] != channels:
            raise ValueError("Ordine dei canali del grafo incoerente.")
    picks = [channels.index(name) for name in mapping.values()]
    rms = {}
    if args.mode == "zuco":
        arrays = raw
    else:
        rereferenced = {key: rereference(x[:, picks], args.reference) for key, x in raw.items()}
        rms = {s: float(np.median(np.sqrt(np.einsum("wct,wct->wc", x, x) / x.shape[-1])))
               for (s, _), x in rereferenced.items()}
        arrays = {key: EmbedChannels(Equalized(x) if args.mode == "equalized" else x, picks)
                  for key, x in rereferenced.items()}
        del raw
    bind(args.output / "protocol.json", dict(
        model=model, mode=args.mode, version=args.version, reference=args.reference,
        channels=channels if args.mode == "zuco" else mapping, seeds=args.seeds, splits=[r[0] for r in splits],
        permutations=args.permutations, rng=args.rng, alpha=.05, metric="mean within-fit AUC",
        scope="sensitivity of primary ADHD analysis" if args.mode == "adhd" else "exploratory",
        one_class="omit AUC and report number of valid fits",
        zuco_inputs=inputs, clinical_files=files, archive=pc.engine.sha(archive),
        graph=pc.engine.sha(args.graph_csv) if graph is not None else None,
        script=pc.engine.sha(Path(__file__)), engine=pc.engine.sha(Path(pc.engine.__file__)),
    ))
    detail, assignments = [], []
    for draw, order in enumerate(reader_orders(len(original), args.permutations, np.random.default_rng(args.rng))):
        args.draw = draw
        target = pd.Series(original.to_numpy()[order], index=original.index)
        for split, prior, train, test in splits:
            wpm_group = original.loc[train].ge(original.loc[train].median())
            group = target.loc[train].ge(target.loc[train].median())
            if group.sum() != wpm_group.sum():
                raise ValueError("Dimensione della classe alterata.")
            amp_target = None
            if rms:
                ordered = sorted(train, key=lambda s: (rms[s], s))
                amp_target = original.copy()
                amp_target.loc[ordered] = np.sort(original.loc[train])
            amp_group = amp_target.loc[train].ge(amp_target.loc[train].median()) if rms else None
            for subject in train + test:
                assignments.append(dict(draw=draw, split=split, subject=subject,
                                        role="train" if subject in train else "test",
                                        original_wpm=original[subject], assigned_wpm=target[subject],
                                        high=bool(target[subject] >= target.loc[train].median())))
            for seed in args.seeds:
                folder = args.output / f"draw_{draw:04d}" / f"split_{split:02d}" / f"seed_{seed}"
                archived = None
                if args.mode == "zuco" and draw == 0 and seed == 0:
                    archived = history[history.split.eq(split)]
                    actual = original.loc[archived.Subject].ge(original.loc[train].median())
                    if not np.array_equal(actual, archived.y_true):
                        raise ValueError("Etichette storiche incompatibili.")
                outcomes = [(None, fit(args, folder, arrays, groups, profiles, target, prior, train,
                                      test, split, seed, model, graph, picks, cohorts, archived))]
                if draw == 0 and cohorts and args.mode != "leave-one-reader-out":
                    outcomes.append(("rms", fit(args, folder / "rms", arrays, groups, profiles, amp_target,
                                                prior, train, test, split, seed, model, graph, picks, cohorts, None)))
                for override, table in outcomes:
                    for (dataset, condition), part in table.groupby(["dataset", "condition"]):
                        if override and condition == "initial":
                            continue
                        auc = roc_auc_score(part.positive, part.score) if part.positive.nunique() == 2 else np.nan
                        detail.append(dict(dataset=dataset, draw=draw, split=split, seed=seed,
                                           condition=override or condition, auc=auc,
                                           wpm_agreement=agreement(group, wpm_group),
                                           rms_agreement=agreement(group, amp_group) if rms else np.nan))
        pc.write_csv(args.output / "assignments.csv", assignments)
        pc.write_csv(args.output / "fold_metrics.csv", detail)
        print(f"Partizione {draw}/{args.permutations} completata.", flush=True)
    analyze(pd.DataFrame(detail), args.output)
    if args.mode == "leave-one-reader-out":
        paths = sorted(args.output.glob("draw_0000/split_*/seed_*/result.csv"))
        matrices = {"fit": [], "initial": []}
        for path in paths:
            for condition, part in pd.read_csv(path).groupby("condition"):
                matrices[condition].append(concordance(
                    part.score.to_numpy()[None], part.positive.to_numpy(dtype=bool))[0])
        paired = {name: np.mean(values, axis=0) for name, values in matrices.items()}
        paired["wpm_minus_initial"] = paired["fit"] - paired["initial"]
        pc.write_csv(args.output / "clinical_ci.csv", confidence_intervals(paired))


if __name__ == "__main__":
    main()
