#!/usr/bin/env python3
"""Train on SEED clip valence, then test a frozen output on ZuCo reader speed."""
import argparse
from itertools import combinations
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch import nn

import paper_common as pc
from run_zuco1_random_subject_splits import load_inputs
from test_seed_transfer import COMMON_MAP, EMOTIONS, prepare_windows, seed_inputs

MODELS = [pc.RATIO, "TCFormer"]


class SharedChannels(nn.Module):
    def __init__(self, model, picks):
        super().__init__()
        self.model = model
        self.register_buffer("picks", torch.tensor(picks, dtype=torch.long))

    def forward(self, batch):
        full = batch.new_zeros((len(batch), 105, batch.shape[-1]))
        full[:, self.picks] = batch
        return self.model(full)


def make_model(name, picks):
    if name == pc.RATIO:
        from models.ratiowavenet_rdwt import RatioWaveNetRDWT
        model = RatioWaveNetRDWT(105, 250)
        model.backbone.classifiers = nn.ModuleList([nn.Linear(32, 3) for _ in range(3)])
    else:
        from models.tcformer import TCFormerModule
        model = TCFormerModule(n_channels=105, n_classes=3)
    return SharedChannels(model, picks)


def logits(model, batch):
    result = model(batch)
    return result[0] if isinstance(result, tuple) else result


def fit(name, cache, indices, labels, epochs, device, picks):
    torch.manual_seed(42)
    x = cache[indices].reshape(-1, cache.shape[2], cache.shape[3])
    y = np.repeat(labels[indices], cache.shape[1])
    mean = x.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std = x.std(axis=(0, 2), dtype=np.float64).astype(np.float32).clip(min=1e-8)
    x = (x - mean[:, None]) / std[:, None]
    data = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    loader = torch.utils.data.DataLoader(data, batch_size=32, shuffle=True)
    model = make_model(name, picks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch, target in loader:
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(logits(model, batch.to(device)), target.to(device))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"{name} epoca {epoch + 1}/{epochs}: loss={np.mean(losses):.4f}", flush=True)
    return model.eval(), mean, std


def mean_probabilities(model, windows, mean, std, device):
    with torch.inference_mode():
        probabilities = []
        for block in np.array_split(windows, (len(windows) + 31) // 32):
            x = (block - mean[:, None]) / std[:, None]
            probabilities.append(logits(model, torch.from_numpy(x).to(device)).softmax(1).cpu().numpy())
    return np.concatenate(probabilities).mean(axis=0)


def reader_test(features, labels, return_null=False):
    n = int(labels.sum())
    if min(n, len(labels) - n) < 2:
        raise ValueError("Servono almeno due lettori per classe.")
    assignments = np.zeros((1 + comb(len(labels), n), len(labels)), dtype=bool)
    assignments[0] = labels
    for i, positive in enumerate(combinations(range(len(labels)), n), 1):
        assignments[i, list(positive)] = True
    fast = assignments.astype(float)
    slow = 1 - fast
    centers_fast = (fast @ features)[:, None, :] - fast[:, :, None] * features
    centers_slow = (slow @ features)[:, None, :] - slow[:, :, None] * features
    distance_fast = np.square(features - centers_fast / (n - fast[:, :, None])).sum(axis=2)
    distance_slow = np.square(features - centers_slow / (len(labels) - n - slow[:, :, None])).sum(axis=2)
    predicted = distance_fast < distance_slow
    ba = ((predicted & assignments).sum(axis=1) / n +
          (~predicted & ~assignments).sum(axis=1) / (len(labels) - n)) / 2
    result = predicted[0], float(ba[0]), float(np.mean(ba[1:] >= ba[0]))
    return (*result, ba[1:]) if return_null else result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--task", choices=["SR", "NR", "TSR"], default="SR")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--windows", type=int, default=24)
    parser.add_argument("--controls", action="store_true",
                        help="Confronta con la stessa inizializzazione e con valenze SEED permutate per clip.")
    args = parser.parse_args()
    if min(args.epochs, args.windows) < 1:
        parser.error("Epoche e finestre devono essere positive.")
    output = args.output or pc.ROOT / "runs" / f"seed_to_zuco1_{args.task.lower()}"
    _, _, short, profiles, config, _ = load_inputs(pc.ZUCO1_COMPACT, pc.ZUCO1_WHOLE, args.task, ["eeg"])
    channels = [name.upper() for name in config["channel_labels"]]
    picks = [channels.index(name) for name in COMMON_MAP.values()]
    sessions, labels, indices, _ = seed_inputs(args.data, None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wpm = profiles.reading_wpm
    cutoff = np.array([wpm.drop(index).median() for index in wpm.index])
    truth = wpm.to_numpy() >= cutoff
    output.mkdir(parents=True, exist_ok=True)
    comparison = []
    control_results = []
    with TemporaryDirectory(dir=output) as tmp:
        cache, metadata = prepare_windows(sessions, indices, args.windows, Path(tmp) / "seed.npy")
        y = labels[metadata["clip"].to_numpy() - 1]
        # Fix a source check with both participants and clips held out.
        held_clips = [int(np.flatnonzero(labels == val)[0]) + 1 for val in range(3)]
        held_people = metadata.subject.isin([5, 10, 15])
        held_stimuli = metadata["clip"].isin(held_clips)
        train = np.flatnonzero(~held_people & ~held_stimuli)
        test = np.flatnonzero(held_people & held_stimuli)
        all_views = np.arange(len(cache))
        shuffled = np.random.default_rng(73).permutation(labels)[metadata["clip"].to_numpy() - 1]
        reader_windows = [short[subject, "eeg"][:, picks] for subject in profiles.Subject]
        for name in MODELS:
            model, mean, std = fit(name, cache, train, y, args.epochs, device, picks)
            source_pred = [mean_probabilities(model, cache[i], mean, std, device).argmax() for i in test]
            source_ba = balanced_accuracy_score(y[test], source_pred)
            print(f"{name} SEED con persone e clip escluse: BA={source_ba:.3f}", flush=True)
            del model
            model, mean, std = fit(name, cache, all_views, y, args.epochs, device, picks)
            features = np.array([mean_probabilities(model, windows, mean, std, device)
                                 for windows in reader_windows])
            pred, ba, p, trained_null = reader_test(features, truth, return_null=True)
            report = pd.DataFrame(features, columns=[f"score_{c}" for c in EMOTIONS])
            report = report.assign(subject=profiles.Subject, reading_wpm=wpm, training_median_wpm=cutoff,
                                   true_fast=truth, pred_fast=pred)
            report.to_csv(output / f"{name}_readers.csv", index=False)
            comparison.append(dict(model=name, seed_heldout_ba=source_ba, zuco_ba=ba, zuco_exact_p=p))
            if args.controls:
                del model
                for control, epochs in (("untrained", 0), ("shuffled_seed_labels", args.epochs)):
                    print(f"{name}: controllo {control}", flush=True)
                    model, mean, std = fit(name, cache, all_views, shuffled, epochs, device, picks)
                    control_features = np.array([mean_probabilities(model, windows, mean, std, device)
                                                 for windows in reader_windows])
                    _, control_ba, _, control_null = reader_test(control_features, truth, return_null=True)
                    delta = ba - control_ba
                    control_results.append(dict(model=name, control=control, valence_ba=ba,
                                                control_ba=control_ba, delta_ba=delta,
                                                paired_p=float(np.mean(trained_null - control_null >= delta - 1e-12))))
                    del model
    table = pd.DataFrame(comparison)
    ordered = table.zuco_exact_p.sort_values()
    table["zuco_p_holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    table.to_csv(output / "comparison.csv", index=False)
    print(table.to_string(index=False))
    if control_results:
        controls = pd.DataFrame(control_results)
        ordered = controls.paired_p.sort_values()
        controls["paired_p_holm"] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
        controls.to_csv(output / "controls.csv", index=False)
        print(controls.to_string(index=False))
    print(f"Risultati: {output.resolve()}")


if __name__ == "__main__":
    main()
