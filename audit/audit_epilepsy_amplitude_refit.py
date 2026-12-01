#!/usr/bin/env python3
"""Compare matched ZuCo WPM refits with and without per-window EEG RMS equalization."""
import argparse
import fcntl
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import paper_common as pc
from audit_adhd_reader_permutation import reader_orders
from audit_clinical_revision import concordance, confidence_intervals
from audit_eeg_power_topography import rereference
from audit_paper_permutations import TASK, clinical_inputs, plans
from audit_reference_transfer import EmbedChannels
from audit_shared_eeg_timing import normalize_power
from explain_epilepsy_transfer import DEFAULT_DATA, DEFAULT_TRANSFER, score
from run_ratiowavenet_rdwt_zuco import bind
from test_epilepsy_transfer import load_network

CONDITIONS = ("original", "equalized")


def equalize(windows):
    # Set the centered RMS to one per window and channel, preserving the DC mean
    # as in the repository's frozen-checkpoint RMS test.
    return normalize_power(windows, target=1.0, by_channel=True)


def training_wpm(original, train, ordered_readers):
    if ordered_readers is None:
        return original
    permuted_training = [reader for reader in ordered_readers if reader in train]
    target = original.copy()
    target.loc[train] = original.loc[permuted_training].to_numpy()
    return target


def fit_and_score(args, folder, arrays, groups, profiles, plan, target, prior, seed, channels, picks, cohort):
    result = folder / "predictions.csv"
    if result.is_file():
        return pd.read_csv(result, dtype={"subject": str})

    folder.mkdir(parents=True, exist_ok=True)
    split = plan["split"]
    first = plan["test_subjects"][0]
    train = plan["train_subjects"]
    training = profiles.loc[profiles.Subject.isin([*train, first])].copy()
    training["reading_wpm"] = training.Subject.map(target)
    if training.loc[training.Subject.ne(first), "Subject"].tolist() != train:
        raise ValueError(f"Training order differs from the original split {split}.")

    checkpoint = folder / f"{first}.pt"
    marker = folder / f"{first}_COMPLETE.json"
    if not marker.is_file():
        pc.engine.run_fold(
            arrays, groups, training, pc.RATIO, "eeg", first, prior, None, folder,
            SimpleNamespace(epoch_cap=args.epoch_cap, batch_size=16),
            math.inf, split - 1 + 100 * seed,
        )
    if pc.read_json(marker)["checkpoint_sha256"] != pc.engine.sha(checkpoint):
        raise ValueError(f"Checkpoint hash mismatch: {checkpoint}")

    reading = pc.common.evaluate_group(checkpoint, arrays, groups, profiles, plan, pc.RATIO, "eeg", None)
    network, mean, std, _ = load_network(checkpoint, None, channels, args.device)
    clinical = []
    for subject, label, windows in cohort:
        standardized = (EmbedChannels(windows, picks)[:] - mean[:, None]) / std[:, None]
        clinical.append(dict(dataset="epilepsy", subject=subject, positive=label == "epilepsy",
                             score=score(network, standardized, args.device)))
    reading = [dict(dataset="zuco2", subject=r["Subject"], positive=bool(r["y_true"]),
                    score=r["pred_prob"]) for r in reading]
    table = pd.DataFrame(reading + clinical)
    if table.duplicated(["dataset", "subject"]).any() or not np.isfinite(table.score).all():
        raise ValueError(f"Invalid predictions: {folder}")
    pc.write_csv(result, table)
    if not args.keep_checkpoints:
        checkpoint.unlink(missing_ok=True)
    return table


def summarize(output, records, clinical_scores, clinical_labels):
    fits = pd.DataFrame(records)
    group = ["dataset", "normalization", "draw"]
    draws = fits.groupby(group, as_index=False).agg(
        auc=("auc", "mean"), valid_fits=("auc", "count"), fits=("auc", "size"))
    rows = []
    for (dataset, normalization), part in draws.groupby(group[:2]):
        observed = part.loc[part.draw.eq(0), "auc"].iloc[0]
        null = part.loc[part.draw.gt(0), "auc"].dropna()
        rows.append(dict(
            dataset=dataset, normalization=normalization, auc_wpm=observed,
            auc_shuffled_mean=null.mean(), auc_shuffled_q95=null.quantile(.95),
            delta_auc_wpm_minus_shuffled=observed - null.mean(),
            permutation_p_nominal=(1 + null.ge(observed).sum()) / (1 + len(null)),
            permutations=len(null),
        ))
    summary = pd.DataFrame(rows)
    pc.write_csv(output / "summary.csv", summary)

    paired = draws.pivot(index=["dataset", "draw"], columns="normalization", values="auc")
    paired["delta_original_minus_equalized"] = paired["original"] - paired["equalized"]
    pc.write_csv(output / "paired_draws.csv", paired.reset_index())

    matrices = {}
    for normalization in CONDITIONS:
        scores = np.stack(clinical_scores[normalization])
        matrices[normalization] = concordance(scores, clinical_labels).mean(axis=0)
    matrices["original_minus_equalized_wpm"] = matrices["original"] - matrices["equalized"]
    pc.write_csv(output / "clinical_wpm_ci.csv", pd.DataFrame(confidence_intervals(matrices)))
    print(summary.round(4).to_string(index=False), flush=True)


def run(args):
    archive = pc.RATIO_RUN / "zuco2_random" / "subjects_PROGRESS.csv"
    history = pd.read_csv(archive)
    history = history.loc[history.task.eq(TASK) & history.model.eq(pc.RATIO) & history.source.eq("eeg")]
    raw, groups, profiles, config, inputs = pc.load_zuco2(TASK, ["eeg"])
    original = profiles.set_index("Subject").reading_wpm
    if not original.index.is_unique or original.duplicated().any() or not np.isfinite(original).all():
        raise ValueError("Expected distinct readers and distinct, finite WPM values.")

    split_plans = list(plans(SimpleNamespace(mode="epilepsy", splits=args.splits),
                            history, profiles, pc.RATIO))
    if {split for split, _, _, _ in split_plans} != set(args.splits):
        raise ValueError("A requested historical split is missing.")

    clinical_args = SimpleNamespace(mode="epilepsy", epilepsy_data=args.epilepsy_data,
                                    epilepsy_setup=args.epilepsy_setup)
    mapping, cohorts, clinical_files = clinical_inputs(clinical_args, args.reference)
    people = [person for person, _, _ in cohorts["epilepsy"]]
    labels = np.asarray([label == "epilepsy" for _, label, _ in cohorts["epilepsy"]])
    if len(set(people)) != len(people) or np.unique(labels).size != 2:
        raise ValueError("Expected unique clinical participants and two classes.")
    channels = [name.upper() for name in config["channel_labels"]]
    picks = [channels.index(name.upper()) for name in mapping.values()]

    reading = {key: rereference(x[:, picks], args.reference) for key, x in raw.items()}
    del raw
    arrays = {
        "original": {key: EmbedChannels(x, picks) for key, x in reading.items()},
        "equalized": {key: EmbedChannels(equalize(x), picks) for key, x in reading.items()},
    }
    cohort = {
        "original": cohorts["epilepsy"],
        "equalized": [(person, label, equalize(x)) for person, label, x in cohorts["epilepsy"]],
    }
    dependencies = ["audit_paper_permutations.py", "audit_shared_eeg_timing.py",
                    "audit_reference_transfer.py", "audit_eeg_power_topography.py",
                    "run_ratiowavenet_rdwt_zuco.py", "run_zuco2_whole_reading.py",
                    "run_zuco2_random_subject_splits.py", "test_epilepsy_transfer.py",
                    "explain_epilepsy_transfer.py"]
    bind(args.output / "protocol.json", dict(
        model=pc.RATIO, task=TASK, reference=args.reference, channels=mapping,
        normalization="unit centered RMS per window and channel, preserves window mean",
        evaluation="true WPM and a fixed training-median cutoff in all ZuCo comparisons",
        shuffle="reassign original WPM values within the training readers of each split",
        clinical_auc="average of within-fit AUC on the same clinical participants",
        splits=sorted(args.splits), seeds=sorted(args.seeds), permutations=args.permutations,
        rng=args.rng, epoch_cap=args.epoch_cap, device=args.device.type,
        torch_version=str(torch.__version__), threads=torch.get_num_threads(),
        zuco_inputs=inputs, clinical_files=clinical_files,
        clinical_setup=pc.engine.sha(args.epilepsy_setup), split_archive=pc.engine.sha(archive),
        script=pc.engine.sha(Path(__file__)),
        code={name: pc.engine.sha(pc.ROOT / name) for name in dependencies},
    ))

    records, assignments = [], []
    clinical_scores = {key: [] for key in CONDITIONS}
    orders = reader_orders(len(original), args.permutations, np.random.default_rng(args.rng))
    with pc.model_context([pc.RATIO]):
        for draw, order in enumerate(orders):
            ordered_readers = original.index[order] if draw else None
            for split, prior, train, test in split_plans:
                target = training_wpm(original, train, ordered_readers)
                cutoff = float(original.loc[train].median())
                if not np.isclose(cutoff, prior.threshold_wpm):
                    raise ValueError(f"Training median differs from the original split {split}.")
                plan = dict(split=split, train_subjects=train, test_subjects=test, threshold_wpm=cutoff)
                assignments.extend(dict(draw=draw, split=split, subject=s, original_wpm=original[s],
                                        assigned_wpm=target[s]) for s in train)
                for seed in args.seeds:
                    for normalization in CONDITIONS:
                        folder = args.output / f"draw_{draw:04d}" / f"split_{split:02d}" / f"seed_{seed}" / normalization
                        print(f"Draw {draw}/{args.permutations} | split {split} | seed {seed} | {normalization}", flush=True)
                        predictions = fit_and_score(args, folder, arrays[normalization], groups, profiles,
                                                    plan, target, prior, seed, channels, picks, cohort[normalization])
                        for dataset, part in predictions.groupby("dataset"):
                            auc = roc_auc_score(part.positive, part.score) if part.positive.nunique() == 2 else np.nan
                            records.append(dict(dataset=dataset, normalization=normalization,
                                                draw=draw, split=split, seed=seed, auc=auc))
                            if draw == 0 and dataset == "epilepsy":
                                clinical_scores[normalization].append(part.set_index("subject").loc[people, "score"])
            pc.write_csv(args.output / "fold_metrics.csv", pd.DataFrame(records))
            pc.write_csv(args.output / "training_assignments.csv", pd.DataFrame(assignments))

    summarize(args.output, records, clinical_scores, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=pc.ROOT / "runs/paper_audits/epilepsy_amplitude_refit")
    parser.add_argument("--epilepsy-data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epilepsy-setup", type=Path, default=DEFAULT_TRANSFER / "summary.json")
    parser.add_argument("--reference", choices=("shared_average", "recorded"), default="shared_average")
    parser.add_argument("--splits", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--permutations", type=int, default=20, help="Shuffled WPM draws, in addition to true WPM.")
    parser.add_argument("--rng", type=int, default=42)
    parser.add_argument("--epoch-cap", type=int, default=100, help="Lower this only for a smoke test.")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU thread count.")
    parser.add_argument("--keep-checkpoints", action="store_true")
    args = parser.parse_args()
    if (args.permutations < 1 or args.rng < 0 or args.threads < 1 or args.epoch_cap < 1
            or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.splits)) != len(args.splits) or not set(args.splits) <= set(range(1, 11))):
        parser.error("Use positive counts, unique seeds ≥ 0, and unique splits in 1–10.")
    torch.set_num_threads(args.threads)
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"An experiment is already using {args.output}.")
        print(f"Device: {args.device}. Output: {args.output.resolve()}", flush=True)
        run(args)


if __name__ == "__main__":
    main()
