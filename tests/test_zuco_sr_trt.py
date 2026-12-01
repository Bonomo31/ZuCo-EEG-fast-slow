#!/usr/bin/env python3
"""Compare eye-tracking TRT with ZuCo reading-speed labels."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from analysis.test_zuco_sr_sentiment_timing import fit_sentiment
from test_zuco_sr_score_polarity import find_labels, load_sentence_labels
from run_zuco2_whole_reading import csv_write, json_write, task_folder


ROOT = Path(__file__).resolve().parent
POLARITY_CODES = {"negative": -1, "neutral": 0, "positive": 1}


def classic_trials(path, indices):
    from scipy.io import loadmat

    data = loadmat(path, squeeze_me=True, struct_as_record=False,
                   variable_names=["sentenceData"])["sentenceData"]
    trials = np.atleast_1d(data).ravel()
    for index in indices:
        trial = trials[index]
        words = [(word.content, word.TRT) for word in np.atleast_1d(trial.word).ravel()
                 if isinstance(getattr(word, "content", None), str)]
        yield index, trial.content, words


def hdf5_trials(path, indices):
    import h5py

    with h5py.File(path, "r") as file:
        def dereference(value):
            if isinstance(value, h5py.Reference):
                return file[value] if value else None
            return value

        def values(node):
            return np.asarray(node).ravel() if node is not None else []

        def read_value(node):
            node = dereference(node)
            if node is None or node.attrs.get("MATLAB_empty", 0):
                return None
            data = values(node)
            if node.attrs.get("MATLAB_class") in (b"char", "char"):
                return data.astype("<u2").tobytes().decode("utf-16-le").rstrip("\x00")
            if h5py.check_dtype(ref=node.dtype) is not None:
                if len(data) != 1:
                    raise ValueError(f"{path}: atteso un valore MATLAB scalare.")
                return read_value(data[0])
            return data

        def word_fields(node):
            node = dereference(node)
            if isinstance(node, h5py.Group):
                content_field, trt_field = node["content"], node["TRT"]
                if h5py.check_dtype(ref=content_field.dtype) is None:
                    return [(read_value(content_field), read_value(trt_field))]
                contents, trts = values(content_field), values(trt_field)
                if len(contents) != len(trts):
                    raise ValueError(f"{path}: campi word.content e word.TRT di lunghezza diversa.")
                return [(read_value(content), read_value(trt)) for content, trt in zip(contents, trts)]
            if node is None or node.attrs.get("MATLAB_empty", 0):
                return []
            return [pair for ref in values(node) for pair in word_fields(ref)]

        data = file["sentenceData"]
        if isinstance(data, h5py.Group):
            content_field, word_field = data["content"], data["word"]
            if h5py.check_dtype(ref=content_field.dtype) is None:
                if list(indices) != [0]:
                    raise ValueError(f"{path}: struttura sentenceData non corrispondente agli indici.")
                yield 0, read_value(content_field), word_fields(word_field)
                return
            texts, words = values(content_field), values(word_field)
            for index in indices:
                yield index, read_value(texts[index]), word_fields(words[index])
        else:
            references = values(data)
            for index in indices:
                trial = file[references[index]]
                yield index, read_value(trial["content"]), word_fields(trial["word"])


def read_trials(mat_dir, manifest, task):
    import h5py

    observations = []
    for reader, rows in manifest.groupby("Subject"):
        path = mat_dir / f"results{reader}_{task}.mat"
        if not path.is_file():
            raise FileNotFoundError(f"File ZuCo {task} assente: {path}")
        rows = rows.set_index("sentence_idx", verify_integrity=True)
        loader = hdf5_trials if h5py.is_hdf5(path) else classic_trials
        for index, text, words in loader(path, rows.index):
            row = rows.loc[index]
            key = hashlib.sha256(" ".join(text.split()).encode()).hexdigest() if isinstance(text, str) else None
            if key != row.sentence_key:
                raise ValueError(f"{reader}/{index}: testo MATLAB diverso dal manifest.")
            trts = []
            word_count = 0
            for word, value in words:
                if not isinstance(word, str) or not word.strip():
                    continue
                word_count += 1
                value = np.asarray(value, dtype=float)
                if value.size == 0 or (value.size == 1 and (np.isnan(value.item()) or value.item() == 0)):
                    continue
                if value.size != 1 or not np.isfinite(value.item()) or value.item() < 0:
                    raise ValueError(f"{reader}/{index}: TRT non valido per {word!r}.")
                trts.append(value.item())
            if word_count != row.word_count:
                raise ValueError(f"{reader}/{index}: numero di parole MATLAB diverso dal manifest.")
            record = dict(Subject=reader, sentence_idx=index, sentence_key=key, word_count=word_count,
                          words_with_trt=len(trts), total_trt=sum(trts))
            if task == "SR":
                record["polarity"] = row.polarity
            observations.append(record)
        print(f"{reader}: TRT estratto dalle {len(rows)} frasi del benchmark.", flush=True)
    result = pd.DataFrame(observations)
    result["mean_trt"] = result.total_trt.div(result.words_with_trt.replace(0, np.nan))
    return result


def compare_readers(trials, profiles):
    readers = trials.groupby("Subject").agg(total_trt=("total_trt", "sum"),
                                           words_with_trt=("words_with_trt", "sum"),
                                           words_shown=("word_count", "sum"))
    if not readers.index.equals(profiles.index) or readers.words_with_trt.eq(0).any():
        raise ValueError("Profili WPM e TRT incompatibili o TRT mancante per un lettore.")
    readers["reading_wpm"] = profiles.reading_wpm
    readers["mean_trt"] = readers.total_trt / readers.words_with_trt
    readers["trt_coverage"] = readers.words_with_trt / readers.words_shown
    for column in ("reading_wpm", "mean_trt"):
        readers[f"training_median_{column}"] = [
            readers[column].drop(reader).median() for reader in readers.index
        ]
    readers["fast_wpm"] = readers.reading_wpm.ge(readers.training_median_reading_wpm)
    readers["fast_trt"] = readers.mean_trt.lt(readers.training_median_mean_trt)
    readers["same_group"] = readers.fast_wpm.eq(readers.fast_trt)
    return readers


def test_trt_polarity(trials):
    outcome = trials.pivot(index="Subject", columns="sentence_key", values="mean_trt")
    full_columns = outcome.dropna(axis=1).columns
    metadata = trials.drop_duplicates("sentence_key").set_index("sentence_key").loc[full_columns]
    codes = metadata.polarity.map(POLARITY_CODES).to_numpy()
    word_count = np.log(metadata.word_count.to_numpy())
    design = np.column_stack([np.ones(len(codes)), word_count, codes == -1, codes == 1])
    if len(codes) <= 4 or np.linalg.matrix_rank(design) < 4:
        raise ValueError("Copertura insufficiente per confrontare le tre polarità.")
    outcome = outcome[full_columns]
    result, _ = fit_sentiment(np.log(outcome.to_numpy()), word_count, codes)
    return result, int(outcome.shape[1])


def run_task(task, mat_dir, run_dir, output, labels=None):
    manifest = pd.read_csv(run_dir / "manifest.csv")
    if task == "SR":
        manifest = load_sentence_labels(find_labels(labels), manifest)
    profiles = pd.read_csv(run_dir / "reader_profiles.csv").set_index("Subject").sort_index()
    panel = manifest.pivot(index="Subject", columns="sentence_key", values="word_count")
    if panel.isna().any().any() or not panel.nunique().eq(1).all() or len(profiles) < 3:
        raise ValueError(f"Serve il pannello comune di frasi e lettori del benchmark {task}.")

    print(f"ZuCo {task}: {len(profiles)} lettori e {panel.shape[1]} frasi comuni.", flush=True)
    trials = read_trials(mat_dir, manifest, task)
    readers = compare_readers(trials, profiles)
    correlation = stats.spearmanr(readers.reading_wpm, -readers.mean_trt).statistic
    matches = int(readers.same_group.sum())
    changed = readers.index[~readers.same_group].tolist()
    output.mkdir(parents=True, exist_ok=True)
    csv_write(output / "readers.csv", readers.reset_index())
    csv_write(output / "sentences.csv", trials)
    summary = dict(
        task=task, readers=len(readers), same_group=matches, changed_readers=changed,
        fast_wpm=int(readers.fast_wpm.sum()), fast_trt=int(readers.fast_trt.sum()),
        spearman_wpm_vs_negative_trt=float(correlation) if np.isfinite(correlation) else None,
        trt_denominator="word tokens with a positive finite TRT; native MAT units",
        sentences_in_manifest=panel.shape[1],
    )
    columns = ["reading_wpm", "mean_trt", "trt_coverage", "fast_wpm", "fast_trt", "same_group"]
    print(readers[columns].round(4).to_string())
    rho = f"{correlation:.3f}" if np.isfinite(correlation) else "non definito"
    print(f"{task}: stesso gruppo {matches}/{len(readers)}. Spearman WPM vs −TRT: {rho}.")
    if task == "SR":
        polarity, n_sentences = test_trt_polarity(trials)
        summary.update(polarity=polarity, sentences_in_polarity_test=n_sentences,
                       polarity_model="mean log TRT per sentence across readers ~ log(word_count) + polarity")
        print(f"Polarità e TRT: p={polarity['p']:.5f}, {n_sentences}/{panel.shape[1]} frasi con copertura completa.")
    json_write(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--mat-dir", type=Path, help="Cartella MATLAB di ZuCo 1.0 SR.")
    data.add_argument("--zuco1-root", type=Path, help="Cartella ZuCo 1.0 con i task NR e TSR.")
    data.add_argument("--zuco2-root", type=Path, help="Cartella ZuCo 2.0 con i task NR e TSR.")
    parser.add_argument("--labels", type=Path, help="CSV ufficiale o JSON locale di polarità SR.")
    parser.add_argument("--run-dir", type=Path, help="Cartella del benchmark ZuCo esistente.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.zuco1_root is not None or args.zuco2_root is not None:
        if args.labels is not None:
            parser.error("--labels si applica soltanto a ZuCo 1.0 SR.")
        zuco1 = args.zuco1_root is not None
        default_run = "runs" if zuco1 else "runs/zuco2_whole_reading_v2"
        run_dir = args.run_dir or ROOT / default_run
        output = args.output or ROOT / "runs" / ("zuco1_trt" if zuco1 else "zuco2_trt")
        results = []
        for task in ("NR", "TSR"):
            if zuco1:
                candidates = sorted({folder.resolve() for folder in args.zuco1_root.glob("task*/Matlab files")
                                     if any(folder.glob(f"results*_{task}.mat"))})
                if len(candidates) != 1:
                    parser.error(f"Serve una cartella MATLAB ZuCo 1.0 per {task} sotto {args.zuco1_root}. "
                                 f"Cartelle trovate: {candidates}")
                mat_dir = candidates[0]
                task_run = run_dir / f"three_tasks_{task}_v1"
            else:
                mat_dir = task_folder(args.zuco2_root, task) / "Matlab files"
                task_run = run_dir / task
            results.append(run_task(task, mat_dir, task_run, output / task))
        columns = ["task", "readers", "sentences_in_manifest", "same_group", "fast_wpm", "fast_trt",
                   "spearman_wpm_vs_negative_trt"]
        comparison = pd.DataFrame(results)[columns]
        csv_write(output / "comparison.csv", comparison)
        print(comparison.round(4).to_string(index=False))
    else:
        mat_dir = args.mat_dir
        if mat_dir is None:
            candidates = sorted(ROOT.glob("task1*/Matlab files"))
            if len(candidates) != 1:
                parser.error("Indicare --mat-dir con il percorso della cartella MATLAB di ZuCo SR.")
            mat_dir = candidates[0]
        run_dir = args.run_dir or ROOT / "runs/three_tasks_SR_v1"
        output = args.output or ROOT / "runs/zuco1_sr_trt"
        run_task("SR", mat_dir, run_dir, output, args.labels)
    print(f"Risultati: {output.resolve()}")


if __name__ == "__main__":
    main()
