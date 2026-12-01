#!/usr/bin/env python3
"""Collect completed audit reports without requiring EEGs or checkpoints."""
import argparse
from pathlib import Path

import pandas as pd

import paper_common as pc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=pc.ROOT / "runs")
    args = parser.parse_args()
    base = args.runs / "paper_audits"
    out = base / "tables"
    sources = {
        "adhd": ["adhd_zuco2_shared_average"],
        "clinical_replicas": ["replicas_zuco2_shared_average",
                              "epilepsy_zuco2_shared_average", "epilepsy_zuco2_recorded"],
        "zuco": ["zuco_zuco2_recorded", "zuco_zuco1_recorded",
                 "matched-zuco_zuco2_shared_average", "equalized_zuco2_shared_average"],
        "training_reader_sensitivity": ["leave-one-reader-out_zuco2_shared_average"],
    }
    for table, folders in sources.items():
        reports = []
        for folder in folders:
            path = base / folder / "summary.csv"
            if path.is_file():
                protocol = pc.read_json(path.parent / "protocol.json")
                reports.append(pd.read_csv(path).assign(run=folder, model=protocol["model"],
                                                       training_seeds=";".join(map(str, protocol["seeds"]))))
        if table == "adhd":
            original = args.runs / "clinical_initial_weights/adhd_permutation_summary.json"
            initial = args.runs / "clinical_initial_weights/clinical_ci.csv"
            if original.is_file():
                raw = pc.read_json(original)
                control = pd.read_csv(initial) if initial.is_file() else pd.DataFrame()
                if not control.empty:
                    control = control.loc[control.dataset.eq("adhd") & control.contrast.eq("initial"), "estimate"]
                fold_file = args.runs / "adhd_transfer_specificity/fold_metrics.csv"
                rms = None
                if fold_file.is_file():
                    fold = pd.read_csv(fold_file)
                    match = fold[(fold.reference == "shared_average") & (fold.model == "EEG_GCN")
                                 & (fold.target == "amplitude") & (fold.seed == 0)]
                    if len(match):
                        rms = match.auc.mean()
                reports.insert(0, pd.DataFrame([dict(
                    dataset="adhd", run="original_permutation", model="EEG_GCN", training_seeds="0",
                    observed_auc=raw["wpm_auc"], rms_auc=rms, initial_auc=control.iloc[0] if not control.empty else None,
                    null_median=raw["null_median"], null_q95=raw["null_q95"], p=raw["p"],
                    permutations=200)]))
        if reports:
            result = pd.concat(reports, ignore_index=True)
            pc.write_csv(out / f"{table}.csv", result)
    for folder, filename in [
        ("properties", "property_summary.csv"), ("properties", "partition_properties.csv"),
        ("power", "power_baselines.csv"), ("metadata", "metadata_coverage.csv"),
        ("metadata", "age_stratified.csv"), ("metadata", "metadata_comparisons.csv"),
        ("leave-one-reader-out_zuco2_shared_average", "clinical_ci.csv"),
    ]:
        path = base / folder / filename
        if path.is_file() and path.read_text().strip():
            pc.write_csv(out / filename, pd.read_csv(path))
    print(f"Tabelle completate disponibili in {out}")


if __name__ == "__main__":
    main()
