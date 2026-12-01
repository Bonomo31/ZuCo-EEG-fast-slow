#!/usr/bin/env python3
"""Clinical power baselines, candidate EEG properties and metadata sensitivity."""
import argparse
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.signal import periodogram
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import paper_common as pc
from audit_clinical_revision import confidence_intervals
from audit_paper_permutations import EPILEPSY_DATA, DEFAULT_TRANSFER, clinical_inputs
from audit_adhd_reader_permutation import split_inputs
from audit_eeg_power_topography import rereference
from test_genet_transfer import COMMON_MAP, DEFAULT_DATA, prepare_cohort

BANDS = {"delta": (2, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def features(windows):
    # Average window periodograms before fitting a descriptive log-log slope.
    hz, psd = periodogram(windows, fs=500, window="hann", axis=-1)
    psd = psd.mean(axis=0)
    floor = np.finfo(np.float32).tiny
    total = np.log(np.maximum(psd[:, (hz >= 2) & (hz <= 44)].sum(axis=1), floor))
    bands = {name: np.log(np.maximum(psd[:, (hz >= lo) & (hz < hi)].sum(axis=1), floor))
             for name, (lo, hi) in BANDS.items()}
    select = (hz >= 4) & (hz <= 40)
    x = np.log(hz[select])
    y = np.log(np.maximum(psd[:, select].mean(axis=0), floor))
    slope, intercept = np.polyfit(x, y, 1)
    residual = ((y - slope * x - intercept)**2).sum()
    variation = ((y - y.mean())**2).sum()
    rms = np.sqrt(np.einsum("wct,wct->wc", windows, windows) / windows.shape[-1])
    descriptors = dict(rms=np.median(rms), total_log_power=total.mean(), spectral_exponent=-slope,
                       spectral_fit_r2=1 - residual / variation if variation else np.nan,
                       **{f"log_{name}": v.mean() for name, v in bands.items()})
    return descriptors, {"total_power": total, "absolute_bands": np.stack(list(bands.values())).ravel()}


def load_cohort(args, dataset):
    if dataset == "epilepsy":
        config = SimpleNamespace(mode=dataset, epilepsy_setup=args.epilepsy_setup,
                                 epilepsy_data=args.epilepsy_data)
        _, cohorts, _ = clinical_inputs(config, "shared_average")
        return cohorts[dataset]
    rows, _ = prepare_cohort(dataset, args.data / dataset, 120)
    return [(s, label, rereference(x, "shared_average")) for s, label, x in rows]


def power_baseline(args):
    estimates, subjects = [], []
    for dataset in args.datasets:
        rows = load_cohort(args, dataset)
        computed = [features(x) for _, _, x in rows]
        labels = np.array([label != "control" for _, label, _ in rows])
        positive, negative = np.flatnonzero(labels), np.flatnonzero(~labels)
        for (person, label, _), (properties, _) in zip(rows, computed):
            subjects.append(dict(dataset=dataset, subject=person, clinical_label=label, **properties))
        matrices = {}
        for view in computed[0][1]:
            x = np.stack([vec[view] for _, vec in computed])
            matrix = np.empty((len(positive), len(negative)))
            for i, j in product(range(len(positive)), range(len(negative))):
                pair = [positive[i], negative[j]]
                train = np.ones(len(labels), dtype=bool)
                train[pair] = False
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1))
                model.fit(x[train], labels[train])
                a, b = model.decision_function(x[pair])
                matrix[i, j] = 1. if a > b else .5 if a == b else 0.
            matrices[view] = matrix
        estimates.extend(dict(dataset=dataset, pairs=len(positive)*len(negative), **r)
                         for r in confidence_intervals(matrices))
    pc.write_csv(args.output / "clinical_properties.csv", subjects)
    pc.write_csv(args.output / "power_baselines.csv", estimates)
    print(pd.DataFrame(estimates).round(4).to_string(index=False))


def effect(values, group):
    valid = np.isfinite(values)
    values, group = values[valid], group[valid]
    if min(group.sum(), (~group).sum()) < 2:
        return np.nan
    a, b = values[group], values[~group]
    pooled = np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(values)-2))
    return abs(a.mean()-b.mean()) / pooled if pooled > 0 else np.nan


def winning_partitions(args):
    run = args.permutation_run
    protocol = pc.read_json(run / "protocol.json")
    if protocol["reference"] != "shared_average" or protocol.get("mode", "adhd") != "adhd":
        raise ValueError("È richiesta una corsa ADHD con riferimento medio.")
    arrays, _, profiles, cfg, binding = pc.load_zuco2("TSR", ["eeg"])
    metrics = pd.read_csv(run / "permutations.csv")
    if "mode" in protocol:
        if binding != protocol["zuco_inputs"] or protocol["channels"] != COMMON_MAP:
            raise ValueError("Input o mappa ZuCo differenti dalla corsa ADHD.")
        assignments = pd.read_csv(run / "assignments.csv")
        metrics = metrics[(metrics.dataset == "adhd") & metrics.condition.eq("fit")]
    else:
        matched_path = args.matched / "protocol.json"
        if pc.engine.sha(matched_path) != protocol["matched_sha256"]:
            raise ValueError("Protocollo appaiato diverso da quello della prima corsa.")
        matched = pc.read_json(matched_path)
        if binding != matched["zuco_inputs"] or matched["channels"] != COMMON_MAP:
            raise ValueError("Input o mappa ZuCo differenti dalla prima corsa.")
        archive = pc.ZUCO2_HOLDOUT_RUN / "subjects_PROGRESS.csv"
        if pc.engine.sha(archive) != matched["archives"]["EEG_GCN"]:
            raise ValueError("Archivio degli split modificato.")
        splits = list(split_inputs(archive, protocol["splits"]))
        wpm = profiles.set_index("Subject").reading_wpm
        rows = []
        for record in metrics.itertuples():
            mapping = dict(item.split("=") for item in record.assignment.split(";"))
            values = wpm.loc[[mapping[s] for s in wpm.index]].to_numpy()
            target = pd.Series(values, index=wpm.index)
            for split, _, train, _ in splits:
                labels = target.loc[train].ge(target.loc[train].median())
                rows.extend(dict(draw=record.draw, split=split, role="train", subject=s,
                                 high=bool(labels[s])) for s in train)
        assignments = pd.DataFrame(rows)
    metrics = metrics.set_index("draw", verify_integrity=True)
    if len(metrics) != protocol["permutations"] + 1 or len(metrics) < 2:
        raise ValueError("La corsa di permutazione ADHD è incompleta.")
    picks = [[c.upper() for c in cfg["channel_labels"]].index(name) for name in COMMON_MAP.values()]
    subject = pd.DataFrame([dict(subject=s, **features(rereference(arrays[s, "eeg"][:, picks],
                            "shared_average"))[0]) for s in profiles.Subject]).set_index("subject")
    if args.reader_metadata:
        extra = pd.read_csv(args.reader_metadata, dtype={"subject": str}).set_index("subject", verify_integrity=True)
        for col in ["age", "rejected_fraction", "recording_order", "session"]:
            if col in extra:
                subject[col] = pd.to_numeric(extra[col], errors="coerce")
        if "sex" in extra and extra.sex.dropna().nunique() == 2:
            subject["sex_binary"] = extra.sex.map({v: i for i,v in enumerate(sorted(extra.sex.dropna().unique()))})
    columns = [c for c in subject if c != "spectral_fit_r2"]
    records = []
    train = assignments[assignments.role.eq("train")]
    for (draw, split), part in train.groupby(["draw", "split"]):
        group = part.high.to_numpy(dtype=bool)
        values = subject.loc[part.subject]
        records.append(dict(draw=draw, split=split, **{c: effect(values[c].to_numpy(), group) for c in columns}))
    detail = pd.DataFrame(records)
    partition = metrics.join(detail.groupby("draw")[columns].mean())
    partition["winner"] = partition.auc >= partition.loc[0, "auc"]
    null = partition.drop(index=0)
    stats = []
    clinical = pd.DataFrame([dict(subject=s, affected=label != "control", **features(x)[0])
                            for s,label,x in load_cohort(args, "adhd")])
    for column in columns:
        valid = null[[column, "auc"]].dropna()
        rho = spearmanr(valid[column], valid.auc).statistic if len(valid) >= 3 and valid[column].nunique()>1 else np.nan
        stats.append(dict(property=column, valid_draws=len(valid), rho_auc=rho,
                          winner_mean=null.loc[null.winner, column].mean(),
                          other_mean=null.loc[~null.winner, column].mean(),
                          clinical_auc=roc_auc_score(clinical.affected, clinical[column]) if column in clinical else np.nan))
    for name, table in (("reader_properties", subject.reset_index()), ("partition_properties", partition.reset_index()),
                        ("partition_split_properties", detail), ("property_summary", pd.DataFrame(stats))):
        pc.write_csv(args.output / f"{name}.csv", table)
    print(pd.DataFrame(stats).round(4).to_string(index=False))


def metadata_audit(args):
    if args.metadata is None:
        files = sorted({str(p) for p in (args.data / "adhd").rglob("*")
                        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".tsv", ".txt", ".docx", ".json"}})
        result = dict(status="participant metadata not supplied", candidate_files=files)
        pc.write_json(args.output / "metadata_inventory.json", result)
        print(result)
        return
    metadata = pd.read_csv(args.metadata, dtype={"participant_id": str}).set_index("participant_id", verify_integrity=True)
    scores = pd.read_csv(args.scores, dtype={"participant_id": str})
    scores = scores[scores.dataset.eq("adhd")]
    if scores.empty or scores.duplicated(["split", "seed", "participant_id"]).any():
        raise ValueError("Attesi punteggi WPM ADHD per partecipante, split e seed.")
    labels = scores[["participant_id", "clinical_label"]].drop_duplicates().set_index("participant_id", verify_integrity=True)
    joined = labels.join(metadata)
    joined["positive"] = joined.clinical_label.eq("adhd")
    missing = [{"field":c,"available":int(joined[c].notna().sum()) if c in joined else 0,
                "total":len(joined)} for c in ("age","sex","site","medication","condition")]
    pc.write_csv(args.output / "metadata_coverage.csv", missing)
    comparisons, strata = [], []
    if "age" in metadata:
        joined["age"] = pd.to_numeric(joined.age, errors="coerce")
        # Fixed 5-year bands. Each AUC compares scores from a single checkpoint.
        joined["age_band"] = np.floor(joined.age / 5) * 5
        a, b = (joined.loc[joined.positive.eq(k), "age"].dropna() for k in (True, False))
        if len(a) and len(b):
            comparisons.append(dict(property="age", case_median=a.median(), control_median=b.median(),
                                    p=mannwhitneyu(a,b,alternative="two-sided").pvalue))
        for (split, seed), part in scores.groupby(["split", "seed"]):
            part = part.join(joined[["age", "age_band", "positive"]], on="participant_id")
            controls = part.loc[~part.positive].dropna(subset=["age"])
            rho = spearmanr(controls.age, controls.wpm).statistic if len(controls)>=3 and controls.age.nunique()>1 else np.nan
            strata.append(dict(split=split, seed=seed, age_band="controls_age_rho", value=rho, n=len(controls)))
            for band, group in part.groupby("age_band"):
                cases = int(group.positive.sum())
                other = len(group)-cases
                if min(cases, other) >= 2:
                    strata.append(dict(split=split, seed=seed, age_band=band,
                                       value=roc_auc_score(group.positive, group.wpm), n=len(group)))
    if "sex" in metadata:
        counts = pd.crosstab(joined.positive, joined.sex)
        pc.write_csv(args.output / "sex_counts.csv", counts.reset_index())
        if counts.shape == (2,2):
            comparisons.append(dict(property="sex", p=fisher_exact(counts).pvalue))
    pc.write_csv(args.output / "metadata_comparisons.csv", comparisons)
    pc.write_csv(args.output / "age_stratified.csv", strata)
    print(pd.DataFrame(missing).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["properties","metadata","power"])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--datasets", nargs="+", choices=["adhd","mci","parkinson","epilepsy"],
                        default=["adhd","mci","parkinson","epilepsy"])
    parser.add_argument("--epilepsy-data", type=Path, default=EPILEPSY_DATA)
    parser.add_argument("--epilepsy-setup", type=Path, default=DEFAULT_TRANSFER / "summary.json")
    parser.add_argument("--permutation-run", type=Path,
                        default=pc.ROOT / "runs/paper_audits/adhd_zuco2_shared_average")
    parser.add_argument("--matched", type=Path, default=pc.ROOT / "runs/adhd_transfer_specificity")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--reader-metadata", type=Path)
    parser.add_argument("--scores", type=Path, default=pc.ROOT / "runs/clinical_initial_weights/scores.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.output = args.output or pc.ROOT / "runs/paper_audits" / args.mode
    {"properties":winning_partitions,"metadata":metadata_audit,"power":power_baseline}[args.mode](args)


if __name__ == "__main__":
    main()
