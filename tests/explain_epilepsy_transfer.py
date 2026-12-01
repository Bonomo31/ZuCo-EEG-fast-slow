#!/usr/bin/env python3
"""Measure how scalp electrode groups contribute to frozen RatioWaveNet scores."""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

import paper_common as pc
from run_ratiowavenet_rdwt_zuco import plan_for
from test_epilepsy_transfer import (
    CHANNELS, DEFAULT_DATA, HYDROCEL, WINDOW, extract_windows, load_network,
    read_manifest, read_recording, read_zuco_channels,
)


REGIONS = {
    "frontale": ("FP1", "FP2", "F3", "F4", "F7", "F8", "FZ"),
    "centrale": ("C3", "C4"),
    "temporale": ("T7", "T8"),
    "parietale": ("P3", "P4", "P7", "P8", "PZ"),
    "occipitale": ("O1", "O2", "OZ"),
}
DEFAULT_TRANSFER = pc.ROOT / "runs/epilepsy_transfer_all_models" / pc.RATIO
BANDS = {"delta": (2, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma_low": (30, 46)}


def band_mask(picks, low, high):
    frequencies = np.fft.rfftfreq(WINDOW, d=1 / 500)
    remove = (frequencies >= low) & (frequencies < high)

    def apply(values):
        coefficients = np.fft.rfft(values[:, picks], axis=-1)
        coefficients[..., remove] = 0
        values[:, picks] = np.fft.irfft(coefficients, n=WINDOW, axis=-1)

    return apply


def score(network, tensor, device, dropped=()):
    scores = []
    with torch.inference_mode():
        for offset in range(0, len(tensor), 32):
            values = tensor[offset:offset + 32].copy()
            if callable(dropped):
                dropped(values)
            else:
                values[:, dropped] = 0
            logits, _ = network(torch.from_numpy(values).to(device))
            scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
    result = float(np.mean(scores))
    if not np.isfinite(result):
        raise ValueError("Punteggio del modello non finito.")
    return result


def add_participant(rows, subject, positive, tensor, network, masks, device, checkpoint_sha):
    full = score(network, tensor, device)
    for name, dropped in masks.items():
        ablated = score(network, tensor, device, dropped)
        rows.append(dict(subject=subject, positive=positive, region=name, score_full=full,
                         score_ablated=ablated, score_drop=full - ablated, checkpoint_sha256=checkpoint_sha))


def clinical_scores(args, setup, channels, targets, masks, device):
    checkpoint = Path(setup["checkpoint"])
    digest = pc.engine.sha(checkpoint)
    if digest != setup["checkpoint_sha256"]:
        raise ValueError("Checkpoint diverso da quello del transfer originale.")
    network, mean, std, model = load_network(checkpoint, None, channels, device)
    if model != pc.RATIO:
        raise ValueError("Il risultato di riferimento deve essere quello di RatioWaveNet.")
    rows = []
    active = list(setup["channel_map"])
    for row in read_manifest(args.dataset):
        subject = row["participant_id"]
        signal, names, rate, _ = read_recording(args.dataset / row["mat_file"], subject)
        chosen = signal[[names.index(name) for name in active]]
        windows = extract_windows(chosen, rate, setup["windows_per_participant"])
        tensor = np.zeros((len(windows), CHANNELS, WINDOW), dtype=np.float32)
        tensor[:, targets] = (windows * setup["amplitude_scale"] - mean[targets, None]) / std[targets, None]
        add_participant(rows, subject, row["clinical_label"] == "epilepsy", tensor, network, masks, device, digest)
        print(f"Epilessia {subject}: ablazioni completate.", flush=True)
    frame = pd.DataFrame(rows)
    group = frame.loc[frame.region.eq(next(iter(masks)))].set_index("subject")
    saved = pd.read_csv(args.transfer / "predictions.csv", dtype={"participant_id": str}).set_index("participant_id")
    if (not saved.index.is_unique or set(saved.index) != set(group.index)
            or not group.positive.eq(saved.clinical_label.eq("epilepsy").reindex(group.index)).all()
            or not np.allclose(group.score_full, saved.pred_fast_score.reindex(group.index), atol=2e-6, rtol=0)):
        raise ValueError("I punteggi senza ablazione non riproducono il transfer salvato.")
    return frame


def zuco_scores(channels, targets, masks, device):
    arrays, groups, profiles, config, _ = pc.load_zuco2("TSR", ["eeg"])
    if [name.strip().upper() for name in config["channel_labels"]] != channels:
        raise ValueError("Ordine dei canali ZuCo TSR incompatibile con il transfer.")
    reference = profiles.set_index("Subject").reading_wpm
    rows = []
    for fold in plan_for(profiles, "loso"):
        subject = fold["test_subjects"][0]
        folder = pc.RATIO_RUN / "zuco2_loso" / "TSR/eeg" / f"split_{fold['split']:03d}"
        checkpoint = folder / f"{subject}.pt"
        digest = pc.engine.sha(checkpoint)
        completion = pc.read_json(folder / f"{subject}_COMPLETE.json")
        state = pc.common.load_checkpoint(checkpoint)
        if (digest != completion["checkpoint_sha256"] or state["training_subjects"] != fold["train_subjects"]
                or not np.isclose(state["threshold_wpm"], fold["threshold_wpm"])):
            raise ValueError(f"Checkpoint LOSO incompatibile per {subject}.")
        network, mean, std, model = load_network(checkpoint, None, channels, device)
        if model != pc.RATIO:
            raise ValueError(f"Atteso RatioWaveNet per {subject}.")
        # Equal exposure per sentence, independent of its number of windows.
        sentences = groups[subject]
        starts = np.r_[0, np.flatnonzero(np.diff(sentences)) + 1, len(sentences)]
        centers = (starts[:-1] + starts[1:] - 1) // 2
        signal = arrays[subject, "eeg"][centers]
        tensor = np.zeros_like(signal)
        tensor[:, targets] = (signal[:, targets] - mean[targets, None]) / std[targets, None]
        add_participant(rows, subject, reference[subject] >= fold["threshold_wpm"],
                        tensor, network, masks, device, digest)
        print(f"ZuCo TSR {subject}: ablazioni completate.", flush=True)
    return pd.DataFrame(rows)


def summarize(frame, domain, test_groups=False):
    participants = frame.loc[frame.region.eq(next(iter(REGIONS))), "positive"].to_numpy()
    n_positive = int(participants.sum())
    if test_groups:
        subsets = np.asarray(list(itertools.combinations(range(len(participants)), n_positive)))
    results = []
    for region, part in frame.groupby("region", sort=False):
        affected = part.positive.to_numpy()
        if not np.array_equal(affected, participants):
            raise ValueError("Ordine dei partecipanti diverso fra ablazioni.")
        drop = part.score_drop.to_numpy()
        delta_positive, delta_negative = drop[affected].mean(), drop[~affected].mean()
        observed = delta_positive - delta_negative
        p = np.nan
        if test_groups:
            sums = drop[subsets].sum(axis=1)
            null = sums / n_positive - (drop.sum() - sums) / (len(drop) - n_positive)
            p = float(np.mean(np.abs(null) >= abs(observed) - 1e-12))
        auc_full = roc_auc_score(affected, part.score_full)
        auc_ablated = roc_auc_score(affected, part.score_ablated)
        results.append(dict(domain=domain, region=region, electrodes=" ".join(REGIONS[region]),
                            n_electrodes=len(REGIONS[region]), n_participants=len(part),
                            auc_full=auc_full, auc_ablated=auc_ablated, auc_drop=auc_full - auc_ablated,
                            score_drop_positive=delta_positive, score_drop_negative=delta_negative,
                            score_drop_contrast=observed, p=p))
    result = pd.DataFrame(results)
    ordered = result.p.dropna().sort_values()
    result["p_holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    return result


def save_plot(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    domains = list(table.domain.unique())
    fig, axes = plt.subplots(1, len(domains), figsize=(5.3 * len(domains), 3.9), squeeze=False)
    for axis, domain in zip(axes[0], domains):
        data = table.loc[table.domain.eq(domain)]
        axis.barh(data.region, data.auc_drop, color="#256b88")
        axis.axvline(0, color="#333333", linewidth=0.9)
        axis.invert_yaxis()
        axis.set_xlabel("AUC originale − AUC dopo ablazione")
        axis.set_title(domain)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def summarize_bands(frame, domain, test_auc=False):
    rows = []
    for condition, part in frame.groupby("region", sort=False):
        pair, band = condition.split(":")
        baseline = roc_auc_score(part.positive, part.score_full)
        ablated = roc_auc_score(part.positive, part.score_ablated)
        row = dict(domain=domain, pair=pair, band=band, participants=len(part), auc_full=baseline,
                   auc_ablated=ablated, auc_drop=baseline - ablated)
        if test_auc:
            labels = part.positive.to_numpy(dtype=bool)
            n_positive = int(labels.sum())
            subsets = np.asarray(list(itertools.combinations(range(len(labels)), n_positive)))
            # Both AUCs use the same labels, so their difference is a rank-sum contrast.
            rank_change = rankdata(part.score_full) - rankdata(part.score_ablated)
            observed = rank_change[labels].sum()
            null = rank_change[subsets].sum(axis=1)
            row["auc_drop_p"] = float(np.mean(null >= observed))
        rows.append(row)
    table = pd.DataFrame(rows)
    if test_auc:
        ordered = table.auc_drop_p.sort_values()
        table["auc_drop_p_holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--transfer", type=Path, default=DEFAULT_TRANSFER)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--with-zuco", action="store_true", help="Aggiungi verifica sui lettori ZuCo 2.0 TSR LOSO.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bands", action="store_true", help="Prova le bande su F8-T8 e F7-T7.")
    mode.add_argument("--electrodes", action="store_true", help="Rimuove ogni elettrodo intero, uno alla volta.")
    parser.add_argument("--all-regions", action="store_true", help="Con --bands, aggiunge i cinque gruppi di elettrodi.")
    args = parser.parse_args()
    if args.all_regions and not args.bands:
        parser.error("--all-regions richiede --bands.")
    if args.output is None:
        name = "epilepsy_ratio_regions"
        if args.bands:
            name = "epilepsy_ratio_all_region_bands" if args.all_regions else "epilepsy_ratio_bands"
        if args.electrodes:
            name = "epilepsy_ratio_electrodes"
        args.output = pc.ROOT / "runs" / name
    setup = pc.read_json(args.transfer / "summary.json")
    channels = read_zuco_channels(Path(setup["zuco_config"]))
    mapping = setup["channel_map"]
    if mapping != HYDROCEL or any(name not in channels for name in mapping.values()):
        raise ValueError("Attesa la mappatura originale di tutti i 19 elettrodi.")
    lookup = {name: channels.index(mapped) for name, mapped in mapping.items()}
    targets = list(lookup.values())
    if args.electrodes:
        masks = {f"{name}:full_channel": (index,) for name, index in lookup.items()}
        masks["all_off:full_channel"] = tuple(targets)
    elif args.bands:
        groups = {pair: tuple(pair.split("-")) for pair in ("F8-T8", "F7-T7")}
        if args.all_regions:
            groups.update(REGIONS)
        masks = {f"{group}:{band}": band_mask(tuple(lookup[ch] for ch in electrodes), low, high)
                 for group, electrodes in groups.items() for band, (low, high) in BANDS.items()}
    else:
        masks = {region: tuple(lookup[name] for name in names) for region, names in REGIONS.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frames = {"Epilessia vs controlli": clinical_scores(args, setup, channels, targets, masks, device)}
    args.output.mkdir(parents=True, exist_ok=True)
    pc.write_csv(args.output / "clinical_scores.csv", frames["Epilessia vs controlli"])
    if args.with_zuco:
        name = "ZuCo 2.0 TSR veloce vs lento"
        frames[name] = zuco_scores(channels, targets, masks, device)
        pc.write_csv(args.output / "zuco_scores.csv", frames[name])
    if args.electrodes:
        results = []
        for domain, frame in frames.items():
            control = frame.region.eq("all_off:full_channel")
            table = summarize_bands(frame.loc[~control], domain, test_auc=(domain == "Epilessia vs controlli"))
            table = table.rename(columns={"pair": "electrode"}).drop(columns="band")
            table["auc_drop_rank"] = table.auc_drop.round(12).rank(method="min", ascending=False).astype(int)
            results.append(table)
        table = pd.concat(results, ignore_index=True).sort_values(["domain", "auc_drop_rank"])
        controls = pd.concat([summarize_bands(frame.loc[frame.region.eq("all_off:full_channel")], domain)
                              for domain, frame in frames.items()], ignore_index=True)
        pc.write_csv(args.output / "electrodes.csv", table)
        pc.write_csv(args.output / "all_off.csv", controls)
        if args.with_zuco:
            paired = table.pivot(index="electrode", columns="domain", values=["auc_drop", "auc_drop_rank"])
            paired.columns = [f"{metric}_{domain}" for metric, domain in paired.columns]
            pc.write_csv(args.output / "comparison.csv", paired.reset_index())
        print(table.round(4).to_string(index=False))
        print(controls[["domain", "auc_ablated"]].round(4).to_string(index=False))
        print(f"Risultati: {args.output.resolve()}")
        return
    if args.bands:
        table = pd.concat([summarize_bands(frame, domain, test_auc=(domain == "Epilessia vs controlli"))
                           for domain, frame in frames.items()], ignore_index=True)
        table = table.sort_values(["domain", "auc_drop"], ascending=[True, False])
        pc.write_csv(args.output / "bands.csv", table)
        print(table.round(4).to_string(index=False))
        print(f"Risultati: {args.output.resolve()}")
        return
    table = pd.concat([summarize(frame, domain, test_groups=(index == 0))
                       for index, (domain, frame) in enumerate(frames.items())], ignore_index=True)
    pc.write_csv(args.output / "regions.csv", table)
    save_plot(table, args.output / "regions_auc.png")
    print(table.round(4).to_string(index=False))
    print(f"Risultati: {args.output.resolve()}")


if __name__ == "__main__":
    main()
