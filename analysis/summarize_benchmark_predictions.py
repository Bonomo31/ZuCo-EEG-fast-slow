"""Descriptive, fixed-prediction uncertainty; no retraining or significance test."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def summarize(run, output, repetitions=20000, seed=20261111):
    predictions = pd.read_csv(run / 'predictions_COMPLETE.csv')
    metrics = pd.read_csv(run / 'metrics_COMPLETE.csv')
    subjects = sorted(predictions.Subject.unique())
    names = metrics.model.tolist()
    if predictions.duplicated(['model', 'Subject']).any():
        raise ValueError('Duplicate model/subject rows.')
    truth = predictions.groupby('Subject').y_true.first().loc[subjects].to_numpy()
    if predictions.groupby('Subject').y_true.nunique().max() != 1:
        raise ValueError('Targets differ between models.')
    probabilities, labels = [], []
    for name in names:
        p = predictions[predictions.model.eq(name)].set_index('Subject').loc[subjects]
        probabilities.append(p.pred_prob.to_numpy())
        labels.append(p.pred_label.to_numpy())
    probabilities, labels = np.asarray(probabilities), np.asarray(labels)
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(truth == 1), np.flatnonzero(truth == 0)
    # Same resampled people for every model. Sampling is stratified to keep
    # both classes present, conditional on this cohort's observed class sizes.
    fast = rng.choice(positive, (repetitions, len(positive)), replace=True)
    slow = rng.choice(negative, (repetitions, len(negative)), replace=True)
    ba = .5 * ((labels[:, fast] == 1).mean(axis=-1)
               + (labels[:, slow] == 0).mean(axis=-1))
    # Use explicit axes: model, bootstrap sample, fast person, slow person.
    difference = probabilities[:, fast][..., :, None] - probabilities[:, slow][..., None, :]
    auc = ((difference > 0) + .5 * (difference == 0)).mean(axis=(-1, -2))
    rows = []
    for i, name in enumerate(names):
        observed_ba = balanced_accuracy_score(truth, labels[i])
        observed_auc = roc_auc_score(truth, probabilities[i])
        pairwise_auc = ((probabilities[i, positive, None] > probabilities[i, negative])
                        + .5 * (probabilities[i, positive, None] == probabilities[i, negative])).mean()
        assert np.isclose(pairwise_auc, observed_auc)
        recorded = metrics.set_index('model').loc[name]
        assert np.isclose(observed_ba, recorded.balanced_accuracy)
        assert np.isclose(observed_auc, recorded.auc)
        rows.append({'model': name, 'balanced_accuracy': observed_ba,
                     'BA_CI95_conditional_low': np.quantile(ba[i], .025),
                     'BA_CI95_conditional_high': np.quantile(ba[i], .975),
                     'auc': observed_auc,
                     'AUC_CI95_conditional_low': np.quantile(auc[i], .025),
                     'AUC_CI95_conditional_high': np.quantile(auc[i], .975)})
    output.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(output / 'conditional_uncertainty.csv', index=False)
    details = predictions.assign(error=predictions.y_true != predictions.pred_label)
    errors = details.pivot(index='Subject', columns='model', values='error').loc[subjects, names]
    errors.to_csv(output / 'subject_error_matrix.csv')
    diagnostics = details.groupby('Subject').agg(
        reading_wpm=('reading_wpm', 'first'), y_true=('y_true', 'first'),
        errors_across_models=('error', 'sum'), evaluated_models=('model', 'nunique'))
    diagnostics.to_csv(output / 'subject_diagnostics.csv')
    (output / 'uncertainty_method.json').write_text(json.dumps({
        'method': 'Stratified subject bootstrap, same draws for every model, percentile marginal 95% intervals.',
        'repetitions': repetitions, 'seed': seed,
        'n_subjects': len(subjects), 'n_positive': len(positive), 'n_negative': len(negative),
        'limitations': [
            'Conditional on the already fitted out-of-fold predictions; no retraining.',
            'Does not account for overlapping LOSO training sets, model selection or seed variability.',
            'Intervals are not simultaneous and are not equivalence or neural permutation tests.',
            'Do not use interval exclusion of 0.5 to declare neural significance.'
        ]}, indent=2) + '\n')
    print(result.round(4).to_string(index=False))
    print('\nSubject diagnostics:\n', diagnostics.to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summarize(args.run, args.output)
