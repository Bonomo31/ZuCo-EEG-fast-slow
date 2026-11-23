#!/usr/bin/env python3
"""Read-only duration audit: existing manifests or ZuCo results*.mat (v5/v7.3).

No training, padding, time warping, or automatic choice of window length.
MAT duration estimates assume the explicitly supplied sampling frequency;
they do not verify event alignment, channel identity, or EEG quality.
"""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd


def key(text):
    return hashlib.sha256(' '.join(text.split()).encode()).hexdigest()


def shape_info(shape, hdf5=False):
    if hdf5:
        shape = shape[::-1]  # MATLAB dimensions are reversed in HDF5.
    if len(shape) != 2 or not 16 <= shape[0] <= 256 or shape[1] < 2:
        return None, None
    return int(shape[0]), int(shape[1])


def mat_records(path, fs):
    import h5py
    if h5py.is_hdf5(path):
        with h5py.File(path, 'r') as f:
            group = f['sentenceData']
            # Supported layout: scalar struct with reference arrays for fields.
            raws = group['rawData'][()].ravel()
            texts = group['content'][()].ravel()
            if len(raws) != len(texts):
                raise ValueError('rawData/content con lunghezze diverse')
            for i, (raw_ref, text_ref) in enumerate(zip(raws, texts)):
                if not raw_ref or not text_ref:
                    continue
                raw, text = f[raw_ref], f[text_ref]
                if raw.attrs.get('MATLAB_empty', 0):
                    continue
                ch, n = shape_info(raw.shape, hdf5=True)
                content = ''.join(chr(int(c)) for c in text[()].ravel() if c)
                if n is not None and content.strip():
                    yield dict(sentence_idx=i, sentence_key=key(content),
                               word_count=len(content.split()), channels=ch,
                               duration_s=(n - 1) / fs)
    else:
        from scipy.io import loadmat
        mat = loadmat(path, squeeze_me=True, struct_as_record=False,
                      variable_names=['sentenceData'])
        for i, item in enumerate(np.atleast_1d(mat['sentenceData']).ravel()):
            content = getattr(item, 'content', '')
            ch, n = shape_info(np.shape(getattr(item, 'rawData', None)))
            if n is not None and isinstance(content, str) and content.strip():
                yield dict(sentence_idx=i, sentence_key=key(content),
                           word_count=len(content.split()), channels=ch,
                           duration_s=(n - 1) / fs)


def summarize(frame, thresholds):
    summaries, retention, common = [], [], []
    for (dataset, task), data in frame.groupby(['dataset', 'task']):
        # Repeated text occurrences are ambiguous: exclude all, never choose
        # the longest or shortest occurrence. Report that loss explicitly.
        counts = data.groupby(['Subject', 'sentence_key']).size()
        duplicate_pairs = set(counts[counts > 1].index)
        unique = data[[ (s, k) not in duplicate_pairs
                        for s, k in zip(data.Subject, data.sentence_key) ]]
        subjects = sorted(data.Subject.unique())
        sets = [set(unique.loc[unique.Subject == s, 'sentence_key']) for s in subjects]
        base_keys = set.intersection(*sets)
        for subject, rows in data.groupby('Subject'):
            d = rows.duration_s
            summaries.append(dict(dataset=dataset, task=task, Subject=subject,
                n_intervals=len(rows), min_s=d.min(), p05_s=d.quantile(.05),
                median_s=d.median(), p95_s=d.quantile(.95), max_s=d.max(),
                repeated_text_occurrences=sum((subject, k) in duplicate_pairs
                                              for k in rows.sentence_key)))
            for t in thresholds:
                keep = rows.duration_s >= t
                retention.append(dict(dataset=dataset, task=task, Subject=subject,
                    window_s=t, n_total=len(rows), n_retained=int(keep.sum()),
                    retained_fraction=float(keep.mean())))
        for t in thresholds:
            eligible = unique[unique.duration_s >= t]
            sets = [set(eligible.loc[eligible.Subject == s, 'sentence_key'])
                    for s in subjects]
            common.append(dict(dataset=dataset, task=task, window_s=t,
                n_subjects=len(subjects), common_texts_before_duration=len(base_keys),
                common_texts_after_duration=len(set.intersection(*sets))))
    return pd.DataFrame(summaries), pd.DataFrame(retention), pd.DataFrame(common)


def assignment(value):
    label, separator, path = value.partition('=')
    if not separator or not label or not path:
        raise argparse.ArgumentTypeError('Usare ETICHETTA=/percorso')
    return label, Path(path).expanduser().resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', action='append', type=assignment, default=[],
                        help='Ripetibile: ZuCo1=/cartella, ZuCo2=/cartella')
    parser.add_argument('--manifest', action='append', type=assignment, default=[],
                        help='Alternativa rapida: NR=/percorso/manifest.csv')
    parser.add_argument('--fs', type=float, required=True,
                        help='Hz assunti per i MAT; verificare nei metadati')
    parser.add_argument('--windows', nargs='+', type=float, default=[.5, 1, 2, 3, 5, 6])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.fs) or args.fs <= 0 or any(
            not np.isfinite(t) or t <= 0 for t in args.windows):
        parser.error('Frequenza e finestre devono essere finite e positive')
    if not args.dataset and not args.manifest:
        parser.error('Specificare --dataset oppure --manifest')
    frames, errors = [], []
    for task, path in args.manifest:
        data = pd.read_csv(path)
        data['task'], data['dataset'] = task, 'existing_manifest'
        frames.append(data)
    pattern = re.compile(r'results(.+)_(SR|SNR|NR|TSR)\.mat$', re.I)
    for label, root in args.dataset:
        if not root.is_dir():
            raise FileNotFoundError(root)
        seen = set()
        for path in sorted(root.rglob('results*.mat')):
            match = pattern.fullmatch(path.name)
            if not match:
                continue
            # Do not count symlinks to the same file twice.
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            subject, task = match.groups()
            task = 'SR' if task.upper() == 'SNR' else task.upper()
            print(f'{label}/{task}/{subject}: {path}', flush=True)
            try:
                rows = list(mat_records(path, args.fs))
                if not rows:
                    raise ValueError('Nessun intervallo EEG/testo leggibile')
                data = pd.DataFrame(rows)
                data['Subject'], data['task'], data['dataset'] = subject, task, label
                data['source_file'] = str(path)
                frames.append(data)
            except Exception as exc:
                errors.append(dict(dataset=label, file=str(path), error=str(exc)))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(errors, columns=['dataset', 'file', 'error']).to_csv(out/'errors.csv', index=False)
    if not frames:
        raise RuntimeError(f'Nessun dato letto. Consultare {out / "errors.csv"}')
    frame = pd.concat(frames, ignore_index=True)
    if not np.isfinite(frame.duration_s).all() or (frame.duration_s <= 0).any():
        raise ValueError('Durate non valide')
    frame.to_csv(out/'intervals.csv', index=False)
    stats, retention, common = summarize(frame, args.windows)
    stats.to_csv(out/'duration_by_subject.csv', index=False)
    retention.to_csv(out/'retention_by_subject.csv', index=False)
    common.to_csv(out/'common_texts_by_window.csv', index=False)
    (out/'LIMITS.txt').write_text(
        f'MAT: frequenza ASSUNTA {args.fs} Hz; durata=(campioni-1)/fs.\n'
        'Audit delle durate, non certificazione di qualita o sincronizzazione.\n'
        'File non leggibili elencati in errors.csv: non ignorarli.\n'
        'Testi ripetuti esclusi da tutte le intersezioni; manifest gia filtrati.\n'
        'word_count nei MAT: conteggio lessicale per spazi, non etichette WPM definitive.\n'
        'Stessa frase lunga abbastanza in tutti i soggetti: campione selezionato.\n'
        'Non scegliere la durata in base alla successiva accuracy.\n', encoding='utf-8')
    print(common.to_string(index=False))
    print(f'File con errori: {len(errors)}. Output: {out}')
    if errors:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
