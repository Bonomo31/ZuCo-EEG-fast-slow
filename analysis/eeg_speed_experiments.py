"""Exploratory E1–E5 helpers. Also embedded in the notebook for server portability."""
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

EEG_MODEL_COLS = ['EEG_theta_rel', 'EEG_alpha_rel', 'EEG_beta_rel']
EEG_BAND_LIMITS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
                   'beta': (13, 30), 'gamma': (30, 45)}


def eeg_adjust_pvalues(values, method='bh'):
    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, np.nan)
    finite = np.flatnonzero(np.isfinite(values))
    order = finite[np.argsort(values[finite])]
    if not len(order):
        return result
    if method == 'bh':
        adjusted = values[order] * len(order) / np.arange(1, len(order) + 1)
        adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    elif method == 'holm':
        adjusted = np.maximum.accumulate(values[order] * np.arange(len(order), 0, -1))
    else:
        raise ValueError('Correction must be bh or holm')
    result[order] = np.minimum(1, adjusted)
    return result


def eeg_correlations_vector(x, y, method):
    """Correlations by row; broadcasting supports bootstrap/permutation samples."""
    x, y = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(y, float))
    if method == 'spearman':
        x, y = rankdata(x, axis=1), rankdata(y, axis=1)
    elif method != 'pearson':
        raise ValueError('Use spearman or pearson')
    x, y = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    numerator = (x * y).sum(axis=1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                     where=denominator > 0)


def eeg_associations(frame, features, permutations=9999, bootstrap=2000,
                     methods=('spearman', 'pearson'), seed=42):
    """One family = all requested feature × method tests, BH across finite tests.

    Requires complete subject-level inputs. CIs are marginal percentile intervals,
    not multiplicity-corrected and not evidence from a new cohort.
    """
    if not frame.Subject.is_unique or len(frame) < 6:
        raise ValueError('Need >=6 independent subjects, one row each')
    if permutations < 1 or bootstrap < 1:
        raise ValueError('Positive permutation/bootstrap counts required')
    y = frame.reading_wpm.to_numpy(float)
    if not np.isfinite(frame[features].to_numpy(float)).all() or not np.isfinite(y).all():
        raise ValueError('Association inputs must be complete; report omitted spatial columns explicitly')
    rng = np.random.default_rng(seed)
    shuffled = np.array([rng.permutation(len(frame)) for _ in range(permutations)])
    resamples = rng.integers(0, len(frame), size=(bootstrap, len(frame)))
    rows = []
    for feature in features:
        x = frame[feature].to_numpy(float)
        for method in methods:
            correlation = float(eeg_correlations_vector(x, y, method)[0])
            if np.isfinite(correlation):
                null = eeg_correlations_vector(x, y[shuffled], method)
                pvalue = float((1 + np.sum(np.abs(null) >= abs(correlation) - 1e-12))
                               / (permutations + 1))
                samples = eeg_correlations_vector(x[resamples], y[resamples], method)
                samples = samples[np.isfinite(samples)]
                low, high = np.quantile(samples, [.025, .975]) if len(samples) else (np.nan, np.nan)
                influence = [eeg_correlations_vector(np.delete(x, i), np.delete(y, i), method)[0]
                             for i in range(len(frame))]
                influence = np.asarray(influence)
                finite_influence = influence[np.isfinite(influence)]
            else:
                pvalue, low, high = np.nan, np.nan, np.nan
                samples, finite_influence = [], []
            rows.append({'feature': feature, 'method': method, 'n_subjects': len(frame),
                         'correlation': correlation, 'permutation_p_two_sided': pvalue,
                         'bootstrap_95_low_marginal': low, 'bootstrap_95_high_marginal': high,
                         'valid_bootstrap_samples': len(samples),
                         'rho_min_omit_one_DESCRIPTIVE': min(finite_influence) if len(finite_influence) else np.nan,
                         'rho_max_omit_one_DESCRIPTIVE': max(finite_influence) if len(finite_influence) else np.nan,
                         'status': 'ok' if np.isfinite(correlation) else 'constant_variable'})
    result = pd.DataFrame(rows)
    result['q_BH_requested_family'] = eeg_adjust_pvalues(result.permutation_p_two_sided)
    return result


def eeg_loso(frame, features=EEG_MODEL_COLS):
    """Fixed EEG-only classifier and regressor. No outcome-based feature selection."""
    if not frame.Subject.is_unique or len(frame) < 6:
        raise ValueError('One row per subject and >=6 subjects required')
    if not features or any(not str(name).startswith('EEG_') for name in features):
        raise ValueError('Predictors must be explicit EEG feature columns')
    x = frame[features].to_numpy(float)
    speeds = frame.reading_wpm.to_numpy(float)
    names = frame.Subject.astype(str).to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(speeds).all() or (speeds <= 0).any():
        raise ValueError('Finite EEG and positive WPM required')
    rows = []
    for test in range(len(frame)):
        train = np.arange(len(frame)) != test
        threshold = float(np.median(speeds[train]))
        labels = (speeds[train] >= threshold).astype(int)
        if len(np.unique(labels)) != 2:
            raise ValueError('A training fold has only one class: inspect ties')
        classifier = make_pipeline(StandardScaler(), LogisticRegression(
            C=1, class_weight='balanced', max_iter=2000, random_state=42))
        classifier.fit(x[train], labels)
        probability = float(classifier.predict_proba(x[test:test + 1])[0, 1])
        regressor = make_pipeline(StandardScaler(), Ridge(alpha=1))
        regressor.fit(x[train], np.log(speeds[train]))
        predicted_wpm = float(np.exp(regressor.predict(x[test:test + 1])[0]))
        if not np.isfinite(predicted_wpm):
            raise ValueError('Unstable regression prediction')
        rows.append({'Subject': names[test], 'reading_wpm': speeds[test],
                     'threshold_wpm': threshold, 'y_true': int(speeds[test] >= threshold),
                     'pred_prob': probability, 'pred_label': int(probability >= .5),
                     'predicted_wpm': predicted_wpm, 'baseline_wpm': threshold,
                     'baseline_label': int(labels.mean() >= .5),
                     'train_subjects': ';'.join(names[train]),
                     'scaler_training_mean': json.dumps(classifier[0].mean_.tolist())})
    return pd.DataFrame(rows)


def eeg_scores(predictions):
    y, pred = predictions.y_true, predictions.pred_label
    return {
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
        'baseline_balanced_accuracy': float(balanced_accuracy_score(y, predictions.baseline_label)),
        'auc': float(roc_auc_score(y, predictions.pred_prob)) if y.nunique() == 2 else np.nan,
        'f1_fast': float(f1_score(y, pred, zero_division=0)),
        'mae_wpm': float(mean_absolute_error(predictions.reading_wpm, predictions.predicted_wpm)),
        'baseline_mae_wpm': float(mean_absolute_error(predictions.reading_wpm, predictions.baseline_wpm)),
        'r2_out_of_sample': float(r2_score(predictions.reading_wpm, predictions.predicted_wpm)),
        'rho_observed_predicted': float(eeg_correlations_vector(
            predictions.reading_wpm, predictions.predicted_wpm, 'spearman')[0]),
    }


def eeg_joint_permutations(frame, features=EEG_MODEL_COLS, repetitions=999, seed=42):
    if repetitions < 1:
        raise ValueError('At least one permutation required')
    predictions = eeg_loso(frame, features)
    observed = eeg_scores(predictions)
    rng, null_rows = np.random.default_rng(seed), []
    for iteration in range(repetitions):
        permuted = frame.copy()
        permuted['reading_wpm'] = rng.permutation(frame.reading_wpm.to_numpy())
        score = eeg_scores(eeg_loso(permuted, features))
        null_rows.append({'balanced_accuracy': score['balanced_accuracy'], 'mae_wpm': score['mae_wpm']})
        if (iteration + 1) % 200 == 0:
            print(f'E3/E4: {iteration + 1}/{repetitions} permutazioni', flush=True)
    null = pd.DataFrame(null_rows)
    tests = pd.DataFrame([
        {'metric': 'balanced_accuracy', 'role': 'primary_classification',
         'observed': observed['balanced_accuracy'],
         'permutation_p': (1 + (null.balanced_accuracy >= observed['balanced_accuracy'] - 1e-12).sum()) / (repetitions + 1)},
        {'metric': 'mae_wpm', 'role': 'secondary_regression',
         'observed': observed['mae_wpm'],
         'permutation_p': (1 + (null.mae_wpm <= observed['mae_wpm'] + 1e-12).sum()) / (repetitions + 1)},
    ])
    tests['p_Holm_two_model_tests'] = eeg_adjust_pvalues(tests.permutation_p, 'holm')
    return predictions, observed, null, tests


def eeg_rebuild_profiles(records, subject_ids, min_common=20, extra_features=()):
    """Same people and common texts; average duplicate presentations first."""
    ids = sorted(map(str, subject_ids))
    frame = records.copy()
    frame['Subject'] = frame.Subject.astype(str)
    if set(frame.Subject) != set(ids):
        raise ValueError('Missing/unexpected subjects: cohort cannot change silently')
    if frame.groupby('sentence_key').word_count.nunique().gt(1).any():
        raise ValueError('Inconsistent word counts for the same text')
    features = list(dict.fromkeys([*EEG_MODEL_COLS, *extra_features]))
    aggregation = {feature: 'mean' for feature in features}
    aggregation.update(word_count='first', elapsed_time_ms='mean', fixation_time_ms='mean')
    if 'valid_channels' in frame:
        aggregation['valid_channels'] = 'mean'
    matched = frame.groupby(['Subject', 'sentence_key'], as_index=False).agg(aggregation)
    common = set.intersection(*(set(matched.loc[matched.Subject == name, 'sentence_key']) for name in ids))
    if len(common) < min_common:
        raise ValueError(f'Only {len(common)} common texts; require {min_common}')
    matched = matched[matched.sentence_key.isin(common)].copy()
    rows = []
    for name, group in matched.groupby('Subject', sort=True):
        words, elapsed = int(group.word_count.sum()), float(group.elapsed_time_ms.sum())
        if words <= 0 or elapsed <= 0:
            raise ValueError('Invalid reading-time/word totals')
        rows.append({'Subject': name, 'reading_wpm': 60000 * words / elapsed,
                     'n_sentences': len(group), 'total_words': words,
                     'elapsed_time_s': elapsed / 1000,
                     **{feature: float(group[feature].mean()) for feature in features}})
    return pd.DataFrame(rows), matched


def eeg_first_second_power(raw, sampling_rate=500., channels=105, min_fraction=.8):
    if not np.isfinite(sampling_rate) or sampling_rate <= 90:
        raise ValueError('invalid_sampling_rate')
    width = int(round(sampling_rate))
    if not isinstance(raw, np.ndarray) or raw.ndim != 2 or raw.shape[0] != channels:
        raise ValueError('unexpected_eeg_shape')
    if raw.shape[1] < width:
        raise ValueError('less_than_one_second')
    if not np.issubdtype(raw.dtype, np.number) or np.iscomplexobj(raw):
        raise ValueError('non_numeric_eeg')
    segment = np.asarray(raw[:, :width], dtype=float)
    if not np.isfinite(segment).all():
        raise ValueError('nonfinite_first_second')
    freq, psd = welch(segment, fs=sampling_rate, window='hann', nperseg=min(256, width),
                      detrend='constant', axis=-1)
    total = psd[:, (freq >= 1) & (freq <= 45)].sum(axis=1)
    valid = np.isfinite(total) & (total > np.finfo(float).tiny)
    if valid.sum() < int(np.ceil(channels * min_fraction)):
        raise ValueError('too_many_flat_channels')
    columns, global_features = {}, {}
    for band, (low, high) in EEG_BAND_LIMITS.items():
        mask = (freq >= low) & ((freq <= high) if band == 'gamma' else (freq < high))
        if not mask.any():
            raise ValueError('insufficient_frequency_resolution')
        relative = np.full(channels, np.nan)
        relative[valid] = psd[valid][:, mask].sum(axis=1) / total[valid]
        global_features[f'EEG_{band}_rel'] = float(relative[valid].mean())
        if band in ('theta', 'alpha', 'beta'):
            columns.update({f'EEG_ch{index:03d}_{band}_rel': value for index, value in enumerate(relative)})
    return {**global_features, **columns, 'valid_channels': int(valid.sum())}


def eeg_extract_first_second(data_root, original_records, cache_dir, sampling_rate=500.,
                             channels=105, refresh=False):
    """Read one result MAT at a time; validate text, word count, and segment duration.

    Cache uses path/size/mtime, parameters and source CSV rows. Refresh after manual
    source edits that preserve size/mtime. This does not infer physical sampling rate.
    """
    root, cache = Path(data_root), Path(cache_dir)
    ids = sorted(original_records.Subject.unique())
    files = {name: root / 'task2 - NR' / 'Matlab files' / f'results{name}_NR.mat' for name in ids}
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing subject MATs: ' + ', '.join(missing))
    cache.mkdir(parents=True, exist_ok=True)
    frames, quality, identities = [], [], []
    for name, path in files.items():
        selected = original_records.loc[original_records.Subject == name].sort_values('sentence_idx')
        if selected.sentence_idx.duplicated().any():
            raise ValueError(f'Duplicate input indices for {name}')
        stat = path.stat()
        identity = {'version': 1, 'path': str(path.resolve()), 'size': stat.st_size,
                    'mtime_ns': stat.st_mtime_ns, 'sampling_rate': sampling_rate,
                    'channels': channels, 'min_valid_fraction': .8,
                    'csv_rows_sha256': hashlib.sha256(selected.to_json(orient='records').encode()).hexdigest()}
        csv_path, info_path = cache / f'{name}.csv', cache / f'{name}.json'
        if not refresh and csv_path.is_file() and info_path.is_file():
            metadata = json.loads(info_path.read_text())
            if metadata['identity'] == identity:
                cached = pd.read_csv(csv_path, dtype={'Subject': str, 'sentence_key': str})
                frames.append(cached)
                quality.append(metadata['quality'])
                identities.append(identity)
                print(f'{name}: cache, {len(cached)} frasi', flush=True)
                continue
        print(f'{name}: lettura MAT, un soggetto alla volta...', flush=True)
        try:
            data = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=['sentenceData'])
        except NotImplementedError as exc:
            raise ValueError('MAT v7.3 unsupported by this result-MAT loader') from exc
        if 'sentenceData' not in data:
            raise ValueError(f'Missing sentenceData in {path}')
        sentences = np.atleast_1d(data['sentenceData']).ravel()
        rows, rejected = [], Counter()
        for original in selected.to_dict('records'):
            index = int(original['sentence_idx'])
            if not 0 <= index < len(sentences):
                raise ValueError(f'{name}: index outside MAT, CSV/MAT mismatch')
            sentence = sentences[index]
            text = getattr(sentence, 'content', None)
            key = hashlib.sha256(' '.join(text.split()).encode()).hexdigest() if isinstance(text, str) else None
            if key != original['sentence_key']:
                raise ValueError(f'{name}/{index}: text hash mismatch, stop extraction')
            words = np.atleast_1d(getattr(sentence, 'word', [])).ravel()
            count = sum(isinstance(getattr(w, 'content', None), str) and bool(w.content.strip()) for w in words)
            if count != original['word_count']:
                raise ValueError(f'{name}/{index}: word-count mismatch')
            raw = getattr(sentence, 'rawData', None)
            if isinstance(raw, np.ndarray) and raw.ndim == 2:
                elapsed = (raw.shape[1] - 1) / sampling_rate * 1000
                if not np.isclose(elapsed, original['elapsed_time_ms'], rtol=1e-8, atol=1e-5):
                    raise ValueError(f'{name}/{index}: EEG duration differs from CSV; verify fs/data')
            try:
                feature_row = eeg_first_second_power(raw, sampling_rate, channels)
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            rows.append({**original, **feature_row})
        if not rows:
            raise ValueError(f'{name}: no first-second records; exclusions {dict(rejected)}')
        frame = pd.DataFrame(rows)
        qc = {'Subject': name, 'input_csv_sentences': len(selected), 'usable': len(rows),
              'rejected': dict(rejected), 'min_valid_channels': int(frame.valid_channels.min())}
        temporary = csv_path.with_suffix('.csv.tmp')
        frame.to_csv(temporary, index=False)
        temporary.replace(csv_path)
        temporary_info = info_path.with_suffix('.json.tmp')
        temporary_info.write_text(json.dumps({'identity': identity, 'quality': qc}, indent=2) + '\n')
        temporary_info.replace(info_path)
        frames.append(frame)
        quality.append(qc)
        identities.append(identity)
        del sentence, raw, words, sentences, data
        gc.collect()
        print(f'{name}: {len(rows)} frasi; esclusioni {dict(rejected)}', flush=True)
    return pd.concat(frames, ignore_index=True), quality, identities
