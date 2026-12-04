#!/usr/bin/env python3
"""Reproduce the paper's parameter, outer-fit time, and score–WPM tables without training."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from models.benchmark_registry import (
    GRAPH_MODELS, MODEL_NAMES, graph_context_from_csv, make_benchmark_model,
)
from run_ratiowavenet_rdwt_zuco import NAME as RATIO, RatioWaveNetZuCo


ROOT = Path(__file__).resolve().parents[1]
TIME_ARCHIVE = ROOT / 'reports/article_times_20261123T173852743326Z/training_times_details.csv'
RUNS = {
    ('zuco1', 'loso'): 'whole_sentence_all_models_v1',
    ('zuco1', 'random'): 'zuco1_random_subject_splits_v1',
    ('zuco2', 'loso'): 'zuco2_whole_reading_v2',
    ('zuco2', 'random'): 'zuco2_random_subject_splits_v1',
}
PILOT_MODELS = {'BrainFormer', 'EEGGCN', 'EEG_GCN_v4'}
RATIO_RUN = 'ratiowavenet_rdwt_zuco_v1'
TASKS = {'zuco1': ('SR', 'NR', 'TSR'), 'zuco2': ('NR', 'TSR')}
KEYS = ['dataset', 'validation', 'task', 'model', 'source']


def load_predictions():
    frames = [
        pd.read_csv(ROOT / 'runs' / folder / 'subjects_PROGRESS.csv').assign(
            dataset=dataset, validation=validation
        )
        for (dataset, validation), folder in RUNS.items()
    ]
    frames.append(pd.read_csv(ROOT / 'runs' / RATIO_RUN / 'subjects_ALL.csv'))
    scores = pd.concat(frames, ignore_index=True)
    if scores[KEYS + ['Subject']].isna().any().any():
        raise ValueError('Missing prediction identifiers.')
    scores['fit'] = scores['Subject']
    repeated = scores.validation.eq('random')
    scores.loc[repeated, 'fit'] = scores.loc[repeated, 'split'].map(
        lambda split: f'split_{int(split):03d}'
    )
    if scores.duplicated(KEYS + ['fit', 'Subject']).any():
        raise ValueError('Duplicate reader within an outer fit.')
    if not scores.pred_prob.between(0, 1).all() or not np.isfinite(scores.reading_wpm).all():
        raise ValueError('Invalid score or WPM.')
    return scores


def test_readers(dataset, validation, task):
    profile_dir = f'three_tasks_{task}_v1' if dataset == 'zuco1' else f'{RUNS[dataset, "loso"]}/{task}'
    profiles = pd.read_csv(ROOT / 'runs' / profile_dir / 'reader_profiles.csv').set_index('Subject')
    if validation == 'loso':
        return profiles.reading_wpm, {subject: {subject} for subject in profiles.index}
    plan = pd.read_csv(ROOT / 'runs' / RUNS[dataset, validation] / task / 'split_plan.csv')
    return profiles.reading_wpm, {
        f'split_{row.split:03d}': set(row.test_subjects.split(';'))
        for row in plan.itertuples()
    }


def rho(score, wpm):
    if score.nunique() < 2 or wpm.nunique() < 2:
        return np.nan
    return spearmanr(score, wpm).statistic


def curve_path(row, runs):
    repeated = row.validation == 'random'
    subject = row.test_subjects.split(';')[0] if repeated else row.Subject
    if row.model == RATIO:
        split = f'split_{int(row.split):03d}'
        folder = runs / RATIO_RUN / f'{row.dataset}_{row.validation}' / row.task / row.source / split
    else:
        run = RUNS[row.dataset, row.validation]
        if (row.dataset, row.validation) == ('zuco1', 'loso') and row.model in PILOT_MODELS:
            run = 'whole_sentence_pilot_v1'
        folder = runs / run / row.task / f'{row.model}_{row.source}'
        if repeated:
            folder /= row.fit
    return folder / f'curves_{subject}.csv'


def load_fit_times(scores, time_archive, curve_runs=None):
    if time_archive is not None:
        return pd.read_csv(time_archive)
    if curve_runs is None and TIME_ARCHIVE.is_file():
        return pd.read_csv(TIME_ARCHIVE)
    runs = curve_runs if curve_runs is not None else ROOT / 'runs'
    rows, missing = [], []
    for row in scores.drop_duplicates(KEYS + ['fit']).itertuples(index=False):
        path = curve_path(row, runs)
        if not path.is_file():
            missing.append(path)
            continue
        curve = pd.read_csv(path, usecols=['epoch', 'elapsed_s'])
        if sorted(curve.epoch) != list(range(1, int(row.epochs_selected) + 1)):
            raise ValueError(f'Curve epochs do not match the recorded outer fit: {path}')
        last = curve.loc[curve.epoch.idxmax()]
        rows.append(dict(
            **{key: getattr(row, key) for key in KEYS}, fit=row.fit,
            epochs=int(last.epoch), training_minutes=float(last.elapsed_s) / 60,
        ))
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} outer-fit curves are missing under {runs}. First missing: {missing[0]}. '
            'Pass --curve-runs /path/to/original/runs or --time-archive /path/to/training_times_details.csv.'
        )
    return pd.DataFrame(rows)


def summarize(scores, times):
    times['seconds'] = times.training_minutes * 60
    if (times.duplicated(KEYS + ['fit']).any() or not np.isfinite(times.seconds).all()
            or (times.seconds < 0).any() or not np.isfinite(times.epochs).all()
            or (times.epochs < 1).any()):
        raise ValueError('Invalid or duplicate archived fit times.')
    indexed_times = times.set_index(KEYS + ['fit']).sort_index()
    scored_fits = scores[KEYS + ['fit', 'epochs_selected']].drop_duplicates()
    scored_epochs = scored_fits.set_index(KEYS + ['fit']).epochs_selected.sort_index()
    if (not indexed_times.index.equals(scored_epochs.index)
            or not np.array_equal(indexed_times.epochs, scored_epochs)):
        raise ValueError('Archived timings and outer predictions disagree on fits or epochs.')
    timing_rows, correlation_rows = [], []
    predictions = scores.groupby(KEYS)
    expected_groups = {
        (dataset, validation, task, model, source)
        for dataset, validation in RUNS for task in TASKS[dataset]
        for model in [*MODEL_NAMES, RATIO] for source in ('eeg', 'noise')
    }
    if set(predictions.groups) != expected_groups:
        raise ValueError('Prediction groups differ from the paper benchmark design.')

    for dataset, validation in RUNS:
        for task in TASKS[dataset]:
            wpm, expected_readers = test_readers(dataset, validation, task)
            for model in [*MODEL_NAMES, RATIO]:
                for source in ('eeg', 'noise'):
                    key = (dataset, validation, task, model, source)
                    group = predictions.get_group(key)
                    by_fit = group.groupby('fit')
                    readers = by_fit.Subject.agg(set).to_dict()
                    if readers != expected_readers:
                        raise ValueError(f'Unexpected test readers for {key}.')
                    np.testing.assert_allclose(group.reading_wpm, wpm.loc[group.Subject], rtol=1e-12)
                    if any(row.Subject in row.train_subjects.split(';') for row in group.itertuples()):
                        raise ValueError(f'Test reader in training for {key}.')

                    base = dict(zip(KEYS, key))
                    time = indexed_times.loc[key]
                    timing_rows.append(dict(
                        **base, n_fits=len(time), median_epochs=time.epochs.median(),
                        median_fit_s=time.seconds.median(),
                        q1_fit_s=time.seconds.quantile(.25), q3_fit_s=time.seconds.quantile(.75),
                        median_s_per_epoch=(time.seconds / time.epochs).median(),
                    ))
                    # In repeated holdout each reader gets equal weight after averaging
                    # their held-out scores. Split correlations describe within-fit ranking.
                    by_reader = group.groupby('Subject').pred_prob.agg(['mean', 'size'])
                    split_rhos = pd.Series(
                        [rho(fold.pred_prob, fold.reading_wpm) for _, fold in by_fit],
                        dtype=float,
                    ) if validation == 'random' else pd.Series(dtype=float)
                    correlation_rows.append(dict(
                        **base, n_readers=len(by_reader), n_cohort_readers=len(wpm),
                        n_predictions=len(group), n_fits=len(by_fit),
                        min_predictions_per_reader=by_reader['size'].min(),
                        max_predictions_per_reader=by_reader['size'].max(),
                        rho_reader=rho(by_reader['mean'], wpm.loc[by_reader.index]),
                        n_defined_split_rho=split_rhos.count(), mean_split_rho=split_rhos.mean(),
                    ))
    return pd.DataFrame(timing_rows), pd.DataFrame(correlation_rows)


def load_checkpoint(path):
    import torch
    from numpy.core.multiarray import _reconstruct

    # NumPy 2 records this function under numpy._core; torch 2.5 checks
    # the module and name of the allowlisted callable.
    def reconstruct_numpy2(*args):
        return _reconstruct(*args)

    reconstruct_numpy2.__module__ = 'numpy._core.multiarray'
    reconstruct_numpy2.__name__ = '_reconstruct'
    allowed = [_reconstruct, np.ndarray, np.dtype, type(np.dtype('float32'))]
    if _reconstruct.__module__ != reconstruct_numpy2.__module__:
        allowed.append(reconstruct_numpy2)
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location='cpu', weights_only=True)


def recover_v4_configuration(dataset, task):
    pilot = ROOT / 'runs/whole_sentence_pilot_v1' / task / 'protocol.json'
    zuco2 = ROOT / 'runs' / RUNS['zuco2', 'loso']
    protocol_path = pilot if dataset == 'zuco1' else zuco2 / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    config_path = ROOT / 'runs' / f'three_tasks_{task}_v1/EEG_GCN_v4_eeg/config.json'
    config = json.loads(config_path.read_text())
    source = 'models/gnn_v4.py'
    sources = protocol.get('model_sources', protocol.get('models_sha256'))
    if (sha256((ROOT / source).read_bytes()).hexdigest() != sources[source]
            or config['model_sources'][source] != sources[source]
            or config['registry_sha256'] != protocol['registry_sha256']):
        raise ValueError(f'Cannot verify the archived EEG_GCN_v4 configuration for {dataset}/{task}.')
    graph_path = ROOT / 'metadata/ZuCo2_channels_HydroCel129_template.csv'
    graph_hash = (protocol['graph_sha256'] if dataset == 'zuco1' else
                  json.loads((zuco2 / task / 'graph_binding.json').read_text())['sha256'])
    if sha256(graph_path.read_bytes()).hexdigest() != graph_hash:
        raise ValueError(f'Graph hash mismatch for {dataset}/{task}.')
    graph = graph_context_from_csv(graph_path, channels=105, verified=True)
    return make_benchmark_model('EEG_GCN_v4', 105, 250, config['model_options'], graph)


def checkpoint_parameter_counts(name, checkpoint):
    weights = checkpoint['state_dict']
    if name == 'TCFormer':
        # This archived implementation has no frozen/tied parameters. Its only
        # persistent non-parameter tensors are the BatchNorm statistics.
        source = ROOT / 'models/tcformer.py'
        if sha256(source.read_bytes()).hexdigest() != '8203570f543a87149a46a42ecef3b8020f81572a05895b2330a7ec1bdcc4866e':
            raise ValueError('Recheck TCFormer parameter and buffer definitions after a source change.')
        buffers = {'running_mean', 'running_var', 'num_batches_tracked'}
        parameters = {k: v for k, v in weights.items() if k.rsplit('.', 1)[-1] not in buffers}
        if any(k.rsplit('.', 1)[-1] not in {'weight', 'bias'} for k in parameters):
            raise ValueError('Unexpected TCFormer parameter names.')
        count = sum(tensor.numel() for tensor in parameters.values())
        return count, count
    graph = {'adjacency': weights['adjacency']} if name in GRAPH_MODELS else None
    if name == 'BrainFormer':
        graph['area_adjacency'] = weights['model.M_fixed']
    model = (
        RatioWaveNetZuCo(105, 250) if name == RATIO else
        make_benchmark_model(name, 105, 250, checkpoint['model_options'], graph)
    )
    model.load_state_dict(weights, strict=True)
    return model_parameter_counts(model)


def model_parameter_counts(model):
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


def parameter_counts(scores):
    rows = []
    recorded = scores[scores.validation.eq('loso') & scores.source.eq('eeg')]
    for (dataset, task, name), group in recorded.groupby(['dataset', 'task', 'model']):
        reader = group.sort_values('Subject').iloc[0]
        folder = ROOT / 'runs' / RUNS[dataset, 'loso'] / task / f'{name}_eeg'
        if dataset == 'zuco1' and name in PILOT_MODELS:
            folder = ROOT / 'runs/whole_sentence_pilot_v1' / task / f'{name}_eeg'
        if name == RATIO:
            folder = ROOT / 'runs' / RATIO_RUN / f'{dataset}_loso' / task / 'eeg' / f'split_{int(reader.split):03d}'
        path = folder / f'{reader.Subject}.pt'
        done = json.loads(path.with_name(f'{path.stem}_COMPLETE.json').read_text())
        hash_matches = path.is_file() and sha256(path.read_bytes()).hexdigest() == done['checkpoint_sha256']
        if hash_matches:
            checkpoint = load_checkpoint(path)
            if (checkpoint['model'], checkpoint['source']) != (name, 'eeg'):
                raise ValueError(f'Unexpected checkpoint model/source for {path}.')
            total, trainable = checkpoint_parameter_counts(name, checkpoint)
        elif name == 'EEG_GCN_v4':
            total, trainable = model_parameter_counts(recover_v4_configuration(dataset, task))
        else:
            raise ValueError(f'Checkpoint missing or hash mismatch for {path}.')
        rows.append(dict(
            model=name, dataset=dataset, task=task, channels=105, window_samples=250,
            total_parameters=total, trainable_parameters=trainable,
            evidence='verified_checkpoint' if hash_matches else 'archived_configuration',
            checkpoint=str(path.relative_to(ROOT)), expected_checkpoint_sha256=done['checkpoint_sha256'],
        ))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument('--time-archive', type=Path, help='Archived training_times_details.csv.')
    timing.add_argument('--curve-runs', type=Path,
                        help='Directory containing the original run folders. Forces reading curves.')
    parser.add_argument('--out', type=Path, required=True, help='New output directory.')
    args = parser.parse_args()
    predictions = load_predictions()
    fit_times = load_fit_times(predictions, args.time_archive, args.curve_runs)
    times, correlations = summarize(predictions, fit_times)
    parameters = parameter_counts(predictions)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in [('parameters', parameters), ('training_times', times), ('score_wpm', correlations)]:
        table.to_csv(args.out / f'{name}.csv', index=False)
    print(f'{len(parameters)} parameter checks, {times.n_fits.sum()} fit times, '
          f'{int(correlations.n_predictions.sum())} predictions. Results in {args.out.resolve()}.')


if __name__ == '__main__':
    main()
