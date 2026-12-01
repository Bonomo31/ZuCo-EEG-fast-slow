#!/usr/bin/env python3
"""Test F8-T8 ablations within archived ZuCo 2.0 TSR holdout checkpoints."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import paper_common as pc
from test_epilepsy_transfer import HYDROCEL, load_network


def score(network, windows, groups, mean, std, keep, device):
    parts = []
    with torch.inference_mode():
        for start in range(0, len(windows), 16):
            block = (windows[start:start + 16] - mean[:, None]) / std[:, None]
            block[:, ~keep] = 0
            logits, _ = network(torch.from_numpy(block).to(device))
            parts.extend(logits.softmax(1)[:, 1].cpu().tolist())
    return float((np.bincount(groups, weights=parts) / np.bincount(groups)).mean())


def main():
    task = "TSR"
    archive = pc.RATIO_RUN / "zuco2_random"
    frame = pd.read_csv(archive / "subjects_PROGRESS.csv")
    frame = frame.loc[frame.task.eq(task) & frame.source.eq("eeg") & frame.model.eq(pc.RATIO)]
    if sorted(frame.split.unique()) != list(range(1, 11)):
        raise ValueError("Attesi i dieci split holdout TSR archiviati.")
    arrays, groups, _, cfg, _ = pc.load_zuco2(task, ["eeg"])
    channels = [name.upper() for name in cfg["channel_labels"]]
    common = np.isin(channels, list(HYDROCEL.values()))
    masks = {"full105": np.ones(105, dtype=bool), "common19": common, "zero": np.zeros(105, dtype=bool)}
    for pair in ("F8-T8", "F7-T7"):
        masks[f"without_{pair}"] = common & ~np.isin(channels, [HYDROCEL[c] for c in pair.split("-")])
    if common.sum() != 19 or any(masks[f"without_{p}"].sum() != 17 for p in ("F8-T8", "F7-T7")):
        raise ValueError("Mappatura dei 19 elettrodi incompleta.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for split, data in frame.groupby("split"):
        test = data.test_subjects.iloc[0].split(";")
        train = data.train_subjects.iloc[0].split(";")
        if len(test) != len(data) or set(test) != set(data.Subject) or set(test) & set(train):
            raise ValueError(f"Roster incompatibile nello split {split}.")
        folder = archive / task / "eeg" / f"split_{split:03d}"
        checkpoint = folder / f"{test[0]}.pt"
        saved = pc.read_json(folder / "COMPLETE.json")
        state = pc.common.load_checkpoint(checkpoint)
        if (saved["checkpoint_sha256"] != pc.engine.sha(checkpoint) or state["training_subjects"] != train
                or not np.isclose(state["threshold_wpm"], data.threshold_wpm.iloc[0])):
            raise ValueError(f"Checkpoint incompatibile nello split {split}.")
        del state
        network, mean, std, model = load_network(checkpoint, None, channels, device)
        if model != pc.RATIO:
            raise ValueError(f"Modello incompatibile nello split {split}.")
        for condition, keep in masks.items():
            scores = np.array([score(network, arrays[s, "eeg"], groups[s], mean, std, keep, device)
                               for s in data.Subject])
            if condition == "full105" and not np.allclose(scores, data.pred_prob, atol=2e-6, rtol=0):
                raise ValueError(f"Baseline non riprodotta nello split {split}.")
            if condition == "zero":
                if not np.allclose(scores, scores[0], atol=2e-6, rtol=0):
                    raise ValueError(f"Input a zero con punteggi diversi nello split {split}.")
                # Treat numerical rounding in averages of identical inputs as ties.
                scores.fill(scores[0])
            rows.append(dict(split=split, condition=condition, auc=roc_auc_score(data.y_true, scores)))
        print(f"Split {split}/10 completato.", flush=True)
    detail = pd.DataFrame(rows)
    comparison = detail.pivot(index="split", columns="condition", values="auc")
    comparison["drop_F8-T8"] = comparison.common19 - comparison["without_F8-T8"]
    comparison["drop_F7-T7"] = comparison.common19 - comparison["without_F7-T7"]
    output = pc.ROOT / "runs/zuco_tsr_within_split_ablation"
    pc.write_csv(output / "fold_metrics.csv", comparison.reset_index())
    means = comparison.mean().rename("mean_auc_or_drop")
    pc.write_csv(output / "summary.csv", means.rename_axis("metric").reset_index())
    print(means.round(4).to_string())
    print(f"Risultati: {output}")


if __name__ == "__main__":
    main()
