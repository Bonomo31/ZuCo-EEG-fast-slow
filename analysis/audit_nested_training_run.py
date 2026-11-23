"""Audit a downloaded nested-training run without training or changing inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_waveform_readers import classification_metrics, build_existing_model


def audit(run, output):
    method = json.loads((run / 'method.json').read_text())
    predictions = pd.read_csv(run / 'predictions_COMPLETE.csv')
    selection = pd.read_csv(run / 'inner_selection.csv')
    curves = pd.read_csv(run / 'inner_curves.csv')
    refits = pd.read_csv(run / 'refit_curves.csv')
    recorded = pd.read_csv(run / 'metrics_COMPLETE.csv').set_index('model')
    assert json.loads((run / 'status.json').read_text())['state'] == 'complete'
    assert set(predictions.model) == set(method['models'])
    assert not predictions.duplicated(['model', 'Subject']).any()
    names = np.array(sorted(predictions.Subject.unique()))
    assert len(names) == method['n_subjects']
    wpm = predictions.groupby('Subject').reading_wpm.first().sort_index()
    # Recovered rows have passed through CSV more than once: accept only
    # negligible floating-point round-trip differences, not changed targets.
    for subject, values in predictions.groupby('Subject').reading_wpm:
        np.testing.assert_allclose(values, values.iloc[0], rtol=1e-12, atol=1e-12)
    hashes = []
    for kind, base, key in [('source', ROOT, 'source_sha256'),
                            ('input', ROOT / 'runs/reading_speed_NR', 'input_sha256')]:
        for name, expected in method[key].items():
            path = base / name
            digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            hashes.append({'kind': kind, 'file': name, 'present': path.is_file(),
                           'matches': digest == expected, 'expected': expected, 'actual': digest})
    matched = pd.read_csv(ROOT / 'runs/reading_speed_NR/matched_sentences.csv')
    profiles = matched.groupby('Subject').agg(words=('word_count', 'sum'), time=('elapsed_time_ms', 'sum'))
    np.testing.assert_allclose(wpm, (60000 * profiles.words / profiles.time).loc[names], rtol=1e-12)
    diagnostics, checkpoints = [], []
    group_keys = ['model', 'heldout', 'lr', 'inner_fold']
    assert len(selection) == len(method['models']) * len(names) * 3 * len(method['learning_rates'])
    assert not selection.duplicated(group_keys).any()
    assert len(curves.groupby(group_keys)) == len(selection)
    for name in method['models']:
        pred = predictions[predictions.model.eq(name)]
        assert set(pred.Subject) == set(names)
        computed = classification_metrics(pred)
        computed['rho_score_WPM_descriptive'] = float(spearmanr(pred.pred_prob, pred.reading_wpm).statistic)
        for key, value in computed.items():
            if key == 'confusion_matrix':
                assert value == json.loads(recorded.loc[name, key])
            else:
                assert np.isclose(value, recorded.loc[name, key]), key
        for row in pred.itertuples():
            training = names[names != row.Subject]
            assert set(row.train_subjects.split(';')) == set(training)
            cutoff = float(wpm.loc[training].median())
            assert np.isclose(cutoff, row.threshold_wpm)
            assert row.y_true == int(row.reading_wpm >= cutoff)
            assert row.pred_label == int(row.pred_prob >= .5)
            assert row.baseline_label == int((wpm.loc[training] >= cutoff).mean() >= .5)
            split_labels = (wpm.loc[training] >= cutoff).astype(int)
            splits = list(StratifiedKFold(3, shuffle=True, random_state=method['seed']).split(training, split_labels))
            candidates = []
            for lr in method['learning_rates']:
                losses, sizes, epochs = [], [], []
                for fold, (a, b) in enumerate(splits):
                    fit, val = training[a], training[b]
                    selected = selection[(selection.model == name) & (selection.heldout == row.Subject)
                                         & np.isclose(selection.lr, lr) & (selection.inner_fold == fold)]
                    assert len(selected) == 1
                    s = selected.iloc[0]
                    assert set(s.training_subjects.split(';')) == set(fit)
                    assert set(s.validation_subjects.split(';')) == set(val)
                    assert row.Subject not in set(fit) | set(val)
                    assert set(fit).isdisjoint(val)
                    c = curves[(curves.model == name) & (curves.heldout == row.Subject)
                               & np.isclose(curves.lr, lr) & (curves.inner_fold == fold)].sort_values('epoch')
                    assert c.epoch.tolist() == list(range(1, len(c) + 1))
                    assert np.isfinite(c[['training_loss', 'validation_subject_loss']]).all().all()
                    best, best_epoch, wait = np.inf, 0, 0
                    for point in c.itertuples():
                        if point.validation_subject_loss < best - method['min_delta']:
                            best, best_epoch, wait = point.validation_subject_loss, point.epoch, 0
                        else:
                            wait += 1
                        assert wait < method['patience'] or point.epoch == len(c)
                    assert len(c) == method['max_epochs'] or wait >= method['patience']
                    assert best_epoch == s.best_epoch and np.isclose(best, s.best_validation_loss)
                    inner_cutoff = float(wpm.loc[fit].median())
                    truth = (wpm.loc[val] >= inner_cutoff).astype(int)
                    diagnostics.append({'model': name, 'heldout': row.Subject, 'lr': lr, 'inner_fold': fold,
                                        'training_n': len(fit), 'validation_n': len(val),
                                        'validation_n_fast': int(truth.sum()), 'inner_threshold': inner_cutoff,
                                        'labels_changed_vs_outer': int((truth != (wpm.loc[val] >= cutoff)).sum()),
                                        'best_epoch': best_epoch, 'last_epoch': len(c), 'best_validation_loss': best,
                                        'last_validation_loss': float(c.iloc[-1].validation_subject_loss),
                                        'last_training_loss': float(c.iloc[-1].training_loss),
                                        'validation_worse_than_first': bool(c.iloc[-1].validation_subject_loss > c.iloc[0].validation_subject_loss)})
                    losses.append(best); sizes.append(len(val)); epochs.append(best_epoch)
                candidates.append({'lr': lr, 'validation_loss': float(np.average(losses, weights=sizes)),
                                   'epochs': int(np.median(epochs))})
            chosen = min(candidates, key=lambda v: v['validation_loss'])
            assert np.isclose(row.learning_rate_selected, chosen['lr']) and row.epochs_selected == chosen['epochs']
            refit = refits[(refits.model == name) & (refits.heldout == row.Subject)].sort_values('epoch')
            assert refit.epoch.tolist() == list(range(1, chosen['epochs'] + 1))
            state = torch.load(run / f'{name}_heldout_{row.Subject}.pt', map_location='cpu', weights_only=True)
            assert set(state['training_subjects']) == set(training)
            assert np.isclose(state['threshold_wpm'], cutoff)
            assert set(state['selected']) == set(chosen)
            assert all(np.isclose(state['selected'][key], value, rtol=1e-12, atol=1e-12)
                       for key, value in chosen.items())
            assert state['channels'] == 105 and state['samples'] == 500
            assert state['mean'].shape == state['std'].shape == (1, 105, 1)
            assert torch.isfinite(state['mean']).all() and torch.isfinite(state['std']).all()
            assert (state['std'] > 0).all()
            architecture_error = None
            try:
                model = build_existing_model(name, 105, 500, state['model_options'], state['graph_context'])
                model.load_state_dict(state['state_dict'], strict=True)
                del model
            except (RuntimeError, ValueError, TypeError, ImportError) as exc:
                architecture_error = f'{type(exc).__name__}: {exc}'
            assert all(torch.isfinite(v).all() for v in state['state_dict'].values())
            checkpoints.append({'model': name, 'heldout': row.Subject,
                                'valid_metadata_and_finite_weights': True,
                                'compatible_with_local_architecture': architecture_error is None,
                                'architecture_error': architecture_error})
    output.mkdir(parents=True, exist_ok=True)
    detail = pd.DataFrame(diagnostics)
    detail.to_csv(output / 'curve_diagnostics.csv', index=False)
    pd.DataFrame(hashes).to_csv(output / 'hash_comparison.csv', index=False)
    pd.DataFrame(checkpoints).to_csv(output / 'checkpoint_checks.csv', index=False)
    summary = {'run': str(run.resolve()), 'status_complete': True,
               'models': method['models'], 'outer_predictions': len(predictions),
               'inner_fits': len(selection), 'curve_rows': len(curves), 'refit_rows': len(refits),
               'hash_matches': sum(r['matches'] for r in hashes), 'hash_checks': len(hashes),
               'split_selection_early_stopping_metrics_checkpoint_metadata_checks_passed': True,
               'checkpoints_compatible_with_local_architecture': sum(c['compatible_with_local_architecture'] for c in checkpoints),
               'checkpoints_checked': len(checkpoints),
               'inner_best_epoch_median': float(detail.best_epoch.median()),
               'inner_best_epoch_1': int(detail.best_epoch.eq(1).sum()),
               'inner_reached_epoch_cap': int(detail.last_epoch.eq(method['max_epochs']).sum()),
               'inner_validation_worse_at_end_than_start': int(detail.validation_worse_than_first.sum()),
               'refit_epochs_median': float(predictions.epochs_selected.median()),
               'limitations': ['No real EEG arrays or original MAT/ET events available: waveform quality, alignment, scaler values and inference not revalidated.',
                               'Stored source hashes do not prove the identity of modules loaded in the original kernel.',
                               'Notebook code itself is not hashed in method.json; audit checks saved behavior against examined code.']}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return detail


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    audit(args.run, args.output)
