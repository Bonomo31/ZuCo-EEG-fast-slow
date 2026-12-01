#!/usr/bin/env python3
"""Compare matched frontal masks, all electrode pairs, or F8/T8 and F7/T7."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from explain_epilepsy_transfer import (
    DEFAULT_DATA, DEFAULT_TRANSFER, HYDROCEL, REGIONS, clinical_scores, pc,
    read_zuco_channels, zuco_scores,
)


FRONTAL_MASKS = {
    "frontal7": REGIONS["frontale"],
    "frontal5_without_fp": tuple(channel for channel in REGIONS["frontale"] if channel not in {"FP1", "FP2"}),
}
FRONTOTEMPORAL_PAIRS = {"right": ("F8", "T8"), "left": ("F7", "T7")}


def build_masks(count):
    rng = np.random.default_rng(42)
    nonfrontal = sorted(set(HYDROCEL) - set(REGIONS["frontale"]))
    masks = {}
    for name, electrodes in FRONTAL_MASKS.items():
        masks[name] = electrodes
        alternatives = list(combinations(nonfrontal, len(electrodes)))
        for i, index in enumerate(rng.choice(len(alternatives), count, replace=False), 1):
            masks[f"{name}_control_{i:03d}"] = alternatives[index]
    return masks


def ablation_inputs(frame, domain, masks):
    scores = frame.pivot(index="subject", columns="region", values="score_ablated")
    if scores.isna().any().any() or set(scores.columns) != set(masks):
        raise ValueError(f"Predizioni incomplete per {domain}.")
    if not frame.groupby("subject")[["positive", "score_full"]].nunique().eq(1).all().all():
        raise ValueError(f"Baseline discordanti per {domain}.")
    baseline = frame.drop_duplicates("subject").set_index("subject").reindex(scores.index)
    labels = baseline.positive.to_numpy(dtype=bool)
    auc_full = roc_auc_score(labels, baseline.score_full)
    aucs = {name: roc_auc_score(labels, scores[name]) for name in masks}
    return scores, labels, auc_full, aucs


def summarize(frame, domain, masks):
    scores, labels, auc_full, aucs = ablation_inputs(frame, domain, masks)
    comparisons = []
    for name, electrodes in FRONTAL_MASKS.items():
        controls = [mask for mask in masks if mask.startswith(f"{name}_control_")]
        # Positive residual means removing frontal sensors lowers the score more
        # than removing the same number of nonfrontal sensors.
        residual = (scores[controls].mean(axis=1) - scores[name]).to_numpy()
        group_gap = residual[labels].mean() - residual[~labels].mean()
        frontal_drop = auc_full - aucs[name]
        control_drops = np.array([auc_full - aucs[key] for key in controls])
        row = dict(
            domain=domain, contrast=name, n_people=len(scores), n_channels=len(electrodes),
            control_masks=len(controls), auc_baseline=auc_full, auc_frontal_ablated=aucs[name],
            auc_drop_frontal=frontal_drop, auc_drop_control_median=float(np.median(control_drops)),
            auc_drop_control_q95=float(np.quantile(control_drops, .95)),
            controls_drop_at_least_as_much=int(np.sum(control_drops >= frontal_drop - 1e-12)),
            matched_score_drop_case_minus_control=group_gap,
        )
        if domain == "epilepsy":
            n = int(labels.sum())
            subsets = np.asarray(list(combinations(range(len(labels)), n)))
            sums = residual[subsets].sum(axis=1)
            null = sums / n - (residual.sum() - sums) / (len(labels) - n)
            row["p"] = float(np.mean(np.abs(null) >= abs(group_gap) - 1e-12))
        comparisons.append(row)
    summary = pd.DataFrame(comparisons)
    if domain == "epilepsy":
        ordered = summary.p.sort_values()
        summary["p_holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    auc_table = pd.DataFrame([dict(domain=domain, mask=name, electrodes=" ".join(masks[name]),
                                   auc_ablated=value, auc_drop=auc_full - value)
                              for name, value in aucs.items()])
    return summary, auc_table


def summarize_pairs(frame, domain, masks):
    scores, _, auc_full, aucs = ablation_inputs(frame, domain, masks)
    table = pd.DataFrame([
        dict(domain=domain, pair=name, electrode_1=electrodes[0], electrode_2=electrodes[1],
             n_people=len(scores), auc_baseline=auc_full, auc_ablated=aucs[name],
             auc_drop=auc_full - aucs[name])
        for name, electrodes in masks.items()
    ])
    table["rank_by_auc_drop"] = table.auc_drop.round(12).rank(method="min", ascending=False).astype(int)
    return table.sort_values(["rank_by_auc_drop", "pair"])


def summarize_frontotemporal(frame, domain, masks):
    scores, labels, auc_full, aucs = ablation_inputs(frame, domain, masks)
    baseline = frame.drop_duplicates("subject").set_index("subject").score_full.reindex(scores.index)
    drops = baseline.to_numpy()[:, None] - scores
    conditions = pd.DataFrame([
        dict(domain=domain, mask=name, n_people=len(scores), auc_baseline=auc_full,
             auc_ablated=aucs[name], auc_drop=auc_full - aucs[name],
             mean_score_drop_positive=drops.loc[labels, name].mean(),
             mean_score_drop_other=drops.loc[~labels, name].mean())
        for name in masks
    ])
    joint_results = []
    for side, (frontal, temporal) in FRONTOTEMPORAL_PAIRS.items():
        pair = f"{frontal}-{temporal}"
        excess = drops[pair] - drops[frontal] - drops[temporal]
        joint_results.append(dict(
            domain=domain, side=side, pair=pair,
            extra_auc_drop_vs_larger_single=min(aucs[frontal], aucs[temporal]) - aucs[pair],
            mean_excess_score_drop_positive=excess.loc[labels].mean(),
            mean_excess_score_drop_other=excess.loc[~labels].mean(),
        ))
    return conditions, pd.DataFrame(joint_results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_TRANSFER)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--controls", type=int, default=32, help="Maschere di controllo per contrasto.")
    parser.add_argument("--with-zuco", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all-pairs", action="store_true", help="Prova tutte le 171 coppie di elettrodi.")
    mode.add_argument("--f8-t8", action="store_true", help="Prova F8/T8 e F7/T7 da soli e in coppia.")
    args = parser.parse_args()
    if not (args.all_pairs or args.f8_t8) and not 1 <= args.controls <= 792:
        parser.error("--controls deve essere tra 1 e 792.")
    if args.output is None:
        if args.f8_t8:
            name = "epilepsy_frontotemporal_ablation"
        else:
            name = "epilepsy_pair_ablation" if args.all_pairs else "epilepsy_matched_ablation"
        args.output = pc.ROOT / "runs" / name

    setup = pc.read_json(args.transfer / "summary.json")
    channels = read_zuco_channels(Path(setup["zuco_config"]))
    mapping = setup["channel_map"]
    if mapping != HYDROCEL or not set(mapping.values()).issubset(channels):
        raise ValueError("Serve lo stesso insieme di 19 elettrodi del transfer originale.")
    lookup = {name: channels.index(mapped) for name, mapped in mapping.items()}
    targets = list(lookup.values())
    if args.all_pairs:
        masks = {"-".join(pair): pair for pair in combinations(sorted(mapping), 2)}
    elif args.f8_t8:
        masks = {}
        for pair in FRONTOTEMPORAL_PAIRS.values():
            masks.update({channel: (channel,) for channel in pair})
            masks["-".join(pair)] = pair
    else:
        masks = build_masks(args.controls)
    indices = {name: tuple(lookup[channel] for channel in electrodes) for name, electrodes in masks.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    pc.write_csv(args.output / "masks.csv", [
        dict(mask=name, electrodes=" ".join(electrodes)) for name, electrodes in masks.items()
    ])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary, auc_table = [], []
    domains = ["epilepsy", "zuco_tsr"] if args.with_zuco else ["epilepsy"]
    for domain in domains:
        if domain == "epilepsy":
            frame = clinical_scores(args, setup, channels, targets, indices, device)
        else:
            frame = zuco_scores(channels, targets, indices, device)
        pc.write_csv(args.output / f"{domain}_scores.csv", frame)
        if args.f8_t8:
            stats, joint = summarize_frontotemporal(frame, domain, masks)
            summary.append(stats)
            auc_table.append(joint)
            pc.write_csv(args.output / "comparison.csv", pd.concat(summary, ignore_index=True))
            pc.write_csv(args.output / "joint_effects.csv", pd.concat(auc_table, ignore_index=True))
            print(stats.round(4).to_string(index=False), flush=True)
            print(joint.round(4).to_string(index=False), flush=True)
            continue
        if args.all_pairs:
            pairs = summarize_pairs(frame, domain, masks)
            summary.append(pairs)
            pc.write_csv(args.output / "pair_auc.csv", pd.concat(summary, ignore_index=True))
            shown = pd.concat([pairs.head(5), pairs.loc[pairs.pair.eq("FP1-FP2")]]).drop_duplicates("pair")
            print(shown.round(4).to_string(index=False), flush=True)
            continue
        stats, auc = summarize(frame, domain, masks)
        summary.append(stats)
        auc_table.append(auc)
        pc.write_csv(args.output / "comparison.csv", pd.concat(summary, ignore_index=True))
        pc.write_csv(args.output / "mask_auc.csv", pd.concat(auc_table, ignore_index=True))
        print(stats.round(4).to_string(index=False), flush=True)
    if args.all_pairs and args.with_zuco:
        pairs = pd.concat(summary, ignore_index=True)
        comparison = pairs.pivot(index="pair", columns="domain", values=["auc_drop", "rank_by_auc_drop"])
        comparison.columns = [f"{metric}_{domain}" for metric, domain in comparison.columns]
        pc.write_csv(args.output / "comparison.csv", comparison.sort_values("rank_by_auc_drop_epilepsy").reset_index())
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
