#!/usr/bin/env python3
"""Test whether ZuCo 1.0 SR epoch duration varies with text sentiment."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
LABEL_NAMES = {-1: "negative", 0: "neutral", 1: "positive"}


def read_trials(labels_path):
    texts = json.loads(labels_path.read_text(encoding="utf-8"))
    labels = {
        hashlib.sha256(" ".join(sentence.split()).encode()).hexdigest(): int(label)
        for sentence, label in texts.items()
    }
    with (ROOT / "runs/three_tasks_SR_v1/manifest.csv").open() as stream:
        trials = list(csv.DictReader(stream))
    readers = sorted({row["Subject"] for row in trials})
    sentences = sorted({row["sentence_key"] for row in trials})
    cells = {(row["Subject"], row["sentence_key"]): row for row in trials}
    if len(cells) != len(trials) or len(cells) != len(readers) * len(sentences):
        raise ValueError("Expected one trial per reader and sentence in a complete panel.")
    if not set(sentences).issubset(labels):
        raise ValueError("Some sentences have no matching sentiment label.")

    duration = np.array([
        [float(cells[reader, sentence]["duration_s"]) for sentence in sentences]
        for reader in readers
    ])
    length = np.array([
        [int(cells[reader, sentence]["word_count"]) for sentence in sentences]
        for reader in readers
    ])
    if not np.all(length == length[0]) or np.any(length <= 0):
        raise ValueError("Word counts must be positive and identical across readers.")
    if np.any(~np.isfinite(duration)) or np.any(duration <= 0):
        raise ValueError("All epoch durations must be positive and finite.")
    return readers, duration, length[0], np.array([labels[key] for key in sentences])


def fit_sentiment(log_duration, length, sentiment):
    # For this complete, balanced panel, the sentence-level slopes and their
    # tests in a crossed random-intercept model reduce to regression on the
    # sentence means. The shared reader effect shifts only the intercept.
    means = log_duration.mean(axis=0)
    baseline = np.column_stack([np.ones(len(length)), length])
    design = np.column_stack([baseline, sentiment == -1, sentiment == 1])
    coefficients = np.linalg.lstsq(design, means, rcond=None)[0]
    residual = means - design @ coefficients
    null_residual = means - baseline @ np.linalg.lstsq(baseline, means, rcond=None)[0]
    degrees = len(means) - design.shape[1]
    rss = residual @ residual
    residual_variance = rss / degrees
    statistic = ((null_residual @ null_residual - rss) / 2) / residual_variance
    standard_error = np.sqrt(residual_variance * np.diag(np.linalg.inv(design.T @ design)))
    margin = stats.t.ppf(0.975, degrees) * standard_error
    contrasts = {}
    for column, label in enumerate(("negative", "positive"), start=2):
        estimate = coefficients[column]
        contrasts[label] = {
            "duration_change_pct": float(100 * np.expm1(estimate)),
            "ci95_pct": (100 * np.expm1([estimate - margin[column], estimate + margin[column]])).tolist(),
            "p_unadjusted": float(2 * stats.t.sf(abs(estimate / standard_error[column]), degrees)),
        }
    reader_contrasts = np.linalg.lstsq(design, log_duration.T, rcond=None)[0][2:].T
    return {
        "f_statistic": float(statistic),
        "df": [2, degrees],
        "p": float(stats.f.sf(statistic, 2, degrees)),
        "contrasts_vs_neutral": contrasts,
    }, reader_contrasts


def speed_interaction(readers, contrasts, permutations=9999):
    with (ROOT / "runs/three_tasks_NR_v1/reader_profiles.csv").open() as stream:
        reading_wpm = {row["Subject"]: float(row["reading_wpm"]) for row in csv.DictReader(stream)}
    speed = np.array([reading_wpm[reader] for reader in readers])
    # Use readers as the units of analysis. The joint statistic is the sum of
    # squared correlations, and the same WPM shuffle is used for both contrasts.
    centered_speed = speed - speed.mean()
    centered_contrasts = contrasts - contrasts.mean(axis=0)
    normalized = centered_contrasts / np.linalg.norm(centered_contrasts, axis=0)
    unit_speed = centered_speed / np.linalg.norm(centered_speed)
    observed = float(np.sum(np.square(unit_speed @ normalized)))
    rng = np.random.default_rng(2026)
    null = np.array([
        np.sum(np.square(rng.permutation(unit_speed) @ normalized))
        for _ in range(permutations)
    ])
    result = {
        "readers": len(readers),
        "permutations": permutations,
        "joint_p": float((1 + np.count_nonzero(null >= observed)) / (permutations + 1)),
        "contrasts_vs_neutral": {},
    }
    for column, label in enumerate(("negative", "positive")):
        fit = stats.linregress(speed / 50, contrasts[:, column])
        margin = stats.t.ppf(0.975, len(readers) - 2) * fit.stderr
        result["contrasts_vs_neutral"][label] = {
            "contrast_change_pct_per_50_wpm": float(100 * np.expm1(fit.slope)),
            "ci95_pct": (100 * np.expm1([fit.slope - margin, fit.slope + margin])).tolist(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="ZuCo SR sentiment_labels.json")
    args = parser.parse_args()
    readers, duration, length, sentiment = read_trials(args.labels)
    log_duration = np.log(duration)
    primary, reader_contrasts = fit_sentiment(log_duration, np.log(length), sentiment)
    linear_length, _ = fit_sentiment(log_duration, length, sentiment)
    print(json.dumps({
        "readers": len(readers),
        "observations": duration.size,
        "sentences_by_class": {name: int(np.sum(sentiment == label)) for label, name in LABEL_NAMES.items()},
        "primary_log_word_count": primary,
        "sensitivity_linear_word_count": linear_length,
        "exploratory_speed_interaction": speed_interaction(readers, reader_contrasts),
    }, indent=2))


if __name__ == "__main__":
    main()
