"""A single fixed spatial classifier; no tuning or full-cohort EEG selection."""
import json
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def spatial_classify_loso(frame, columns, spatial=True, return_models=False):
    """All preprocessing is fitted on training people, including missing/flat channels.

    Three PCA components and C=1 are fixed before looking at this comparison.
    Missing entries are imputed from training medians; empty/constant training
    columns are removed by a fitted VarianceThreshold, never on the full cohort.
    """
    if not frame.Subject.is_unique or len(frame) < 6:
        raise ValueError('Serve una riga per persona e almeno sei persone.')
    if not columns or len(set(columns)) != len(columns):
        raise ValueError('Lista delle feature vuota o duplicata.')
    if spatial:
        if not all(re.fullmatch(r'EEG_ch\d{3}_(theta|alpha|beta)_rel', c) for c in columns):
            raise ValueError('Il modello spaziale usa solo le potenze EEG per canale.')
    elif list(columns) != ['EEG_theta_rel', 'EEG_alpha_rel', 'EEG_beta_rel']:
        raise ValueError('La baseline usa esattamente theta/alfa/beta globali.')
    x = frame[columns].to_numpy(float)
    speeds = frame.reading_wpm.to_numpy(float)
    names = frame.Subject.astype(str).to_numpy()
    if np.isinf(x).any() or (not spatial and not np.isfinite(x).all()):
        raise ValueError('Feature non valide: inf non ammessi; NaN ammessi solo nel modello spaziale.')
    if not np.isfinite(speeds).all() or (speeds <= 0).any():
        raise ValueError('WPM non validi.')
    rows, fitted = [], []
    for test in range(len(frame)):
        train = np.arange(len(frame)) != test
        cutoff = float(np.median(speeds[train]))
        y_train = (speeds[train] >= cutoff).astype(int)
        if len(np.unique(y_train)) != 2:
            raise ValueError('Training con una sola classe: verificare i pareggi.')
        classifier = LogisticRegression(C=1, class_weight='balanced', max_iter=2000, random_state=42)
        if spatial:
            model = make_pipeline(
                SimpleImputer(strategy='median', keep_empty_features=True),
                VarianceThreshold(), StandardScaler(),
                PCA(n_components=3, svd_solver='full'), classifier)
        else:
            model = make_pipeline(StandardScaler(), classifier)
        try:
            model.fit(x[train], y_train)
        except ValueError as exc:
            raise ValueError(f'Fold {names[test]}: preprocessing/PCA non stimabili; '
                             'non modificare automaticamente il numero di componenti sul test.') from exc
        probability = float(model.predict_proba(x[test:test + 1])[0, 1])
        rows.append({
            'Subject': names[test], 'reading_wpm': speeds[test], 'threshold_wpm': cutoff,
            'y_true': int(speeds[test] >= cutoff), 'pred_prob': probability,
            'pred_label': int(probability >= .5), 'baseline_label': int(y_train.mean() >= .5),
            'train_subjects': ';'.join(names[train]),
            'training_feature_count': int(model['variancethreshold'].get_support().sum()) if spatial else len(columns),
            'training_pca_explained_variance': float(model['pca'].explained_variance_ratio_.sum()) if spatial else None,
            'scaler_training_mean': json.dumps(model['standardscaler'].mean_.tolist()),
        })
        if return_models:
            fitted.append(model)
    predictions = pd.DataFrame(rows)
    return (predictions, fitted) if return_models else predictions


def spatial_classification_scores(predictions):
    return {
        'balanced_accuracy': float(balanced_accuracy_score(predictions.y_true, predictions.pred_label)),
        'auc': float(roc_auc_score(predictions.y_true, predictions.pred_prob)) if predictions.y_true.nunique() == 2 else np.nan,
        'f1_fast': float(f1_score(predictions.y_true, predictions.pred_label, zero_division=0)),
        'correct_subjects': int((predictions.y_true == predictions.pred_label).sum()),
        'n_subjects': len(predictions),
        'baseline_balanced_accuracy': float(balanced_accuracy_score(predictions.y_true, predictions.baseline_label)),
    }


def spatial_compare_classifiers(frame, spatial_columns, repetitions=999, seed=42):
    """Same WPM permutations for both models, refitting all fold transformations.

    The max-statistic correction controls the two classifiers in this declared
    comparison; it does not correct the complete previous exploratory history,
    and is not a test that one classifier is better than the other.
    """
    if repetitions < 1:
        raise ValueError('Usa almeno una permutazione.')
    configurations = {
        'global_first_second': (['EEG_theta_rel', 'EEG_alpha_rel', 'EEG_beta_rel'], False),
        'channels_PCA3_first_second': (list(spatial_columns), True),
    }
    predictions, scores = {}, {}
    for name, (columns, use_spatial) in configurations.items():
        predictions[name] = spatial_classify_loso(frame, columns, use_spatial)
        scores[name] = spatial_classification_scores(predictions[name])
    reference, alternative = predictions.values()
    assert np.array_equal(reference.y_true, alternative.y_true)
    assert np.allclose(reference.threshold_wpm, alternative.threshold_wpm)
    rng, null_rows = np.random.default_rng(seed), []
    for iteration in range(repetitions):
        shuffled = frame.copy()
        shuffled['reading_wpm'] = rng.permutation(frame.reading_wpm.to_numpy())
        row = {}
        for name, (columns, use_spatial) in configurations.items():
            prediction = spatial_classify_loso(shuffled, columns, use_spatial)
            row[name] = spatial_classification_scores(prediction)['balanced_accuracy']
        null_rows.append(row)
        if (iteration + 1) % 100 == 0:
            print(f'Confronto canali: {iteration + 1}/{repetitions} permutazioni', flush=True)
    null = pd.DataFrame(null_rows)
    maximum = null.max(axis=1)
    result_rows = []
    for name, score in scores.items():
        observed = score['balanced_accuracy']
        result_rows.append({
            'model': name, **score,
            'permutation_p': float((1 + (null[name] >= observed - 1e-12).sum()) / (repetitions + 1)),
            'p_max_two_classifiers': float((1 + (maximum >= observed - 1e-12).sum()) / (repetitions + 1)),
        })
    return pd.DataFrame(result_rows), predictions, null
