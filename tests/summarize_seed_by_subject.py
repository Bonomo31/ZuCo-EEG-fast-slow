#!/usr/bin/env python3
"""Summarize SEED fast/slow predictions by subject and session without rerunning EEG."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
EMOTIONS = ["negative", "neutral", "positive"]
DEFAULT_MODELS = ["EEGNet", "RatioWaveNet_RDWT_ZuCo"]


def load_predictions(path):
    keys = ["subject", "session", "clip"]
    frame = pd.read_csv(path, usecols=keys + ["clip_emotion", "pred_speed", "fast_score"])
    expected = pd.MultiIndex.from_product([range(1, 16), range(1, 4), range(1, 16)])
    actual = pd.MultiIndex.from_frame(frame[keys])
    if not actual.is_unique or set(actual) != set(expected):
        raise ValueError(f"{path}: attesa una predizione per ciascuna delle 675 visioni.")
    counts = frame.groupby(["subject", "session", "clip_emotion"]).size().unstack()
    if set(counts.columns) != set(EMOTIONS) or not counts.eq(5).all().all():
        raise ValueError(f"{path}: attese cinque clip per valenza in ogni sessione.")
    if not frame.groupby("clip").clip_emotion.nunique().eq(1).all():
        raise ValueError(f"{path}: la stessa clip ha etichette diverse.")
    if not frame.fast_score.between(0, 1).all():
        raise ValueError(f"{path}: punteggio fast mancante o fuori intervallo.")
    fast = frame.fast_score.ge(.5)
    if not frame.pred_speed.eq(np.where(fast, "fast", "slow")).all():
        raise ValueError(f"{path}: le classi non corrispondono alla soglia 0,5.")
    return frame.assign(is_fast=fast)


def aggregate(frame, keys):
    table = frame.groupby([*keys, "clip_emotion"]).agg(
        views=("is_fast", "size"), fast=("is_fast", "sum"), mean_fast_score=("fast_score", "mean"),
    )
    table["slow"] = table.views - table.fast
    table["fast_pct"] = 100 * table.fast / table.views
    return table


def compare_positive(table):
    counts = table.fast.unstack()[EMOTIONS]
    fractions = table.fast_pct.unstack()[EMOTIONS]
    counts.columns = [f"fast_{name}" for name in EMOTIONS]
    counts["positive_minus_neutral_pp"] = fractions.positive - fractions.neutral
    counts["positive_minus_negative_pp"] = fractions.positive - fractions.negative
    return counts.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/seed_transfer")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS,
                        help="Nomi dei modelli o all per tutti i risultati disponibili.")
    args = parser.parse_args()
    if args.models == ["all"]:
        models = sorted(path.parent.name for path in args.run.glob("*/predictions.csv"))
        if not models:
            parser.error(f"Nessun predictions.csv in {args.run}.")
    else:
        models = list(dict.fromkeys(args.models))

    summary = []
    for model in models:
        folder = args.run / model
        frame = load_predictions(folder / "predictions.csv")
        by_subject = aggregate(frame, ["subject"])
        by_session = aggregate(frame, ["subject", "session"])
        subject_comparison = compare_positive(by_subject)
        by_subject.to_csv(folder / "by_subject_emotion.csv")
        by_session.to_csv(folder / "by_subject_session_emotion.csv")
        subject_comparison.to_csv(folder / "subject_comparison.csv", index=False)
        print(f"\n{model} — numero di predizioni veloce su 15 visioni per valenza:")
        print(subject_comparison.round(1).to_string(index=False))
        for contrast in ("neutral", "negative"):
            delta = subject_comparison[f"positive_minus_{contrast}_pp"]
            row = dict(model=model, contrast=f"positive_vs_{contrast}", subjects=len(delta),
                       positive_higher=int(delta.gt(0).sum()), tied=int(delta.eq(0).sum()),
                       positive_lower=int(delta.lt(0).sum()), median_difference_pp=float(delta.median()))
            summary.append(row)
            print(f"Positive vs {contrast}: {row['positive_higher']} in aumento, "
                  f"{row['tied']} uguali, {row['positive_lower']} in calo.", flush=True)

    output = args.run / "subject_summary.csv"
    pd.DataFrame(summary).to_csv(output, index=False)
    print(f"Riepilogo: {output.resolve()}")


if __name__ == "__main__":
    main()
