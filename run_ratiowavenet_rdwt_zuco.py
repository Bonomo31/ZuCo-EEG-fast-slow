#!/usr/bin/env python3
"""Add an explicitly adapted RatioWaveNet to existing ZuCo whole-reading caches.

Source: Bonomo31/RatioWaveNet, BCI2a_IV/models.py::RatioWaveNet and
Conv_block_/TCN_block_, attention_models.py::mha_block. See references/ratiowavenet.
The upstream files retain their Apache-2.0 notice (Hamdi Altaheri, 2022).
This independent PyTorch implementation uses THREE internal sliding heads:
250 physical samples -> pool8 -> pool7 -> 4 tokens, so upstream five heads
would be empty. No time stretching or interpolation is used.
Includes fixed upstream RDWT after training-only scaling. No upstream L2/max-norm;
same Adam/cross-entropy policy as the other ZuCo benchmark architectures.
Separate model module: models/ratiowavenet_rdwt.py.
RDWT: db4, four rational factors, hard threshold5.5, no downsampling.
This is NOT a numerical reproduction of the published MI training recipe.
"""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import argparse
import gc
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
NAME = 'RatioWaveNet_RDWT_ZuCo'
OPTIONS = dict(channels=105, samples=250, heads=3, F1=16, D=2,
               kernel=64, pool1=8, pool2=7, cnn_dropout=.5,
               attention_heads=2, attention_key_dim=8, attention_dropout=.5,
               attention_output_dropout=.3, tcn_depth=2, tcn_kernel=4,
               tcn_filters=32, tcn_dropout=.3, fusion='average_logits',
               upstream_l2=False, upstream_max_norm=False)
SOURCE = dict(repository='https://github.com/Bonomo31/RatioWaveNet',
    local_commit='f85e1ccc9a57e425e296dd94b07d815be17bdd08',
    models_sha256='540878eb074efcc1a960a0d068f6f7806fcaffe1051a54b808916881bf66deac',
    attention_sha256='1493ab07f61d3c27288f7df6b37c30e07488871c468978c3599f492264481968')


from models.ratiowavenet_rdwt import RatioWaveNetRDWT as RatioWaveNetZuCo, RDWT_OPTIONS
OPTIONS['rdwt'] = RDWT_OPTIONS
SOURCE['rdwt_sha256'] = '0ba452779b98d8b685ce6bee1839b8e353b271a11cff83596409833dc73c377a'


@contextmanager
def installed_model():
    """Process-local factory only; do not alter registry files or old protocols."""
    import models.benchmark_registry as registry
    original = registry.make_benchmark_model
    def factory(name, channels, samples, options=None, graph_context=None):
        if name == NAME:
            if options: raise ValueError('This adaptation has fixed architecture options.')
            return RatioWaveNetZuCo(channels, samples)
        return original(name, channels, samples, options, graph_context)
    registry.make_benchmark_model = factory
    try: yield
    finally: registry.make_benchmark_model = original


def modules():
    import run_zuco2_whole_reading as engine
    import run_zuco2_random_subject_splits as common
    import run_zuco1_random_subject_splits as z1
    return engine, common, z1


def bind(path, value):
    engine, common, _ = modules()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and common.read_json(path) != value:
        raise ValueError(f'Protocol/input changed: choose a NEW --output. {path}')
    engine.json_write(path, value)


def plan_for(profiles, validation):
    _, common, _ = modules()
    if validation == 'random': return common.make_plan(profiles, repeats=10, seed=42)
    ref = profiles.set_index('Subject').reading_wpm
    names = sorted(ref.index)
    return [dict(split=i+1, train_subjects=[n for n in names if n != s],
                 test_subjects=[s], threshold_wpm=float(ref.drop(s).median()))
            for i, s in enumerate(names)]


def frozen_from_zuco1(root):
    """Learn LR/epochs from ZuCo1 EEG inner selections, never ZuCo2 scores."""
    engine, _, _ = modules()
    path = root/'zuco1_loso/subjects_PROGRESS.csv'
    if not path.exists(): raise FileNotFoundError('Complete --stage zuco1-loso first: '+str(path))
    frozen = engine.frozen_parameters(path, ['NR', 'TSR'], [NAME])
    bind(root/'frozen_zuco2_parameters.json', dict(
        zuco1_predictions_sha256=engine.sha(path), parameters=frozen.to_dict('records'),
        rule='mode of EEG inner-selected LR, tie smaller; rounded median matching epochs'))
    return frozen.set_index('task')


def summarize(root):
    from run_waveform_readers import classification_metrics
    engine, common, _ = modules()
    all_people, all_metrics = [], []
    for dataset, tasks in [('zuco1', ['SR', 'NR', 'TSR']), ('zuco2', ['NR', 'TSR'])]:
        for validation in ['loso', 'random']:
            out = root/f'{dataset}_{validation}'
            people, metrics = [], []
            for task in tasks:
                plan_path = out/task/'split_plan.json'
                if not plan_path.exists(): continue
                plan = common.read_json(plan_path)
                for source in ['eeg', 'noise']:
                    collected, split_stats = [], []
                    for split in plan:
                        done = out/task/source/f'split_{split["split"]:03d}/COMPLETE.json'
                        if not done.exists(): continue
                        item = common.read_json(done)
                        rows = item['predictions']; collected += rows
                        for r in rows:
                            people.append(dict(task=task, **r))
                        if validation == 'random':
                            stat = classification_metrics(pd.DataFrame(rows))
                            split_stats.append(dict(split=split['split'], **stat))
                    if not collected: continue
                    frame = pd.DataFrame(collected)
                    prefix = dict(dataset=dataset, validation=validation, task=task, model=NAME, source=source,
                        complete_splits=len({r['split'] for r in collected}), expected_splits=len(plan),
                        complete=len({r['split'] for r in collected}) == len(plan),
                        unique_test_subjects=frame.Subject.nunique(), test_observations=len(frame))
                    if validation == 'loso':
                        # A partial LOSO can contain only one true class. Do not
                        # report its AUC/BA as if the complete cohort were tested.
                        if not prefix['complete']:
                            metrics.append(prefix)
                            continue
                        stat = classification_metrics(frame)
                        stat['confusion_matrix'] = json.dumps(stat['confusion_matrix'])
                        metrics.append(dict(**prefix, **stat))
                    else:
                        # Overlapping splits: the SD is descriptive, not a confidence interval.
                        stats = pd.DataFrame(split_stats)
                        from sklearn.metrics import balanced_accuracy_score, roc_auc_score
                        reference_ba, reference_auc = [], []
                        for _, g in frame.groupby('split'):
                            reference_ba.append(balanced_accuracy_score(g.y_reference_LOSO, g.pred_label))
                            reference_auc.append(roc_auc_score(g.y_reference_LOSO, g.pred_prob))
                        metrics.append(dict(**prefix,
                            balanced_accuracy_mean=stats.balanced_accuracy.mean(),
                            balanced_accuracy_sd_descriptive=stats.balanced_accuracy.std(ddof=1),
                            accuracy_mean=stats.accuracy.mean(), auc_mean=stats.auc.mean(),
                            f1_weighted_mean=stats.f1_weighted.mean(),
                            balanced_accuracy_reference_LOSO_mean=np.mean(reference_ba),
                            auc_reference_LOSO_mean=np.mean(reference_auc),
                            label_changes_vs_LOSO=int(frame.label_changed_vs_LOSO.sum())))
                    if split_stats: engine.csv_write(out/task/f'{source}_split_metrics.csv', split_stats)
            if people:
                engine.csv_write(out/'subjects_PROGRESS.csv', people)
                all_people += [dict(dataset=dataset, validation=validation, **p) for p in people]
            if metrics:
                engine.csv_write(out/'metrics_PROGRESS.csv', metrics); all_metrics += metrics
    if all_people: engine.csv_write(root/'subjects_ALL.csv', all_people)
    if all_metrics:
        engine.csv_write(root/'summary_ALL.csv', all_metrics)
        cols = ['dataset', 'validation', 'task', 'source', 'complete_splits', 'expected_splits',
                'balanced_accuracy', 'balanced_accuracy_mean', 'auc', 'auc_mean']
        print(pd.DataFrame(all_metrics).reindex(columns=cols).to_string(index=False), flush=True)


def run_stage(args, stage, deadline):
    engine, common, z1 = modules()
    dataset, validation = stage.split('-')
    tasks = ['SR', 'NR', 'TSR'] if dataset == 'zuco1' else ['NR', 'TSR']
    frozen = None if dataset == 'zuco1' or args.check_only else frozen_from_zuco1(args.output)
    out = args.output/f'{dataset}_{validation}'
    for task in tasks:
        if time.monotonic() >= deadline: raise engine.BudgetExpired()
        if dataset == 'zuco1':
            arrays, groups, short, profiles, cfg, binding = z1.load_inputs(
                args.compact_root, args.whole_root, task, ['eeg', 'noise'])
        else:
            arrays, groups, profiles, cfg, binding = common.read_inputs(args.zuco2_input, task, ['eeg', 'noise'])
            short = None
        expected = 12 if dataset == 'zuco1' else 18
        if len(profiles) != expected: raise ValueError('Unexpected cohort size.')
        plan = plan_for(profiles, validation)
        bind(out/task/'input_binding.json', binding)
        bind(out/task/'split_plan.json', plan)
        engine.csv_write(out/task/'test_coverage.csv', [dict(Subject=s,
            n_tests=sum(s in p['test_subjects'] for p in plan)) for s in profiles.Subject])
        print(f'{stage}/{task}: {len(profiles)} people, {len(cfg["common_keys"])} common texts, '
              f'{len(plan)} fits per source', flush=True)
        if args.check_only: continue
        for split in plan:
            base = out/task/'inner_selection'/f'split_{split["split"]:03d}'
            selected_path = base/'selection_COMPLETE.json'
            if dataset == 'zuco1':
                base.mkdir(parents=True, exist_ok=True)
                prior = z1.inner_selection(short, profiles, split, NAME, None, base,
                                           max_epochs=100, patience=15, deadline=deadline)
            else:
                prior = SimpleNamespace(learning_rate_selected=float(frozen.loc[task, 'learning_rate_selected']),
                                        epochs_selected=int(frozen.loc[task, 'epochs_selected']))
            for source in ['eeg', 'noise']:
                folder = out/task/source/f'split_{split["split"]:03d}'
                folder.mkdir(parents=True, exist_ok=True)
                first = split['test_subjects'][0]
                checkpoint = folder/f'{first}.pt'
                trained = folder/f'{first}_COMPLETE.json'
                complete = folder/'COMPLETE.json'
                prior_binding = dict(lr=float(prior.learning_rate_selected), epochs=int(prior.epochs_selected),
                    selection_sha256=engine.sha(selected_path) if dataset == 'zuco1' else
                        engine.sha(args.output/'frozen_zuco2_parameters.json'))
                bind(folder/'parameters.json', prior_binding)
                if trained.exists():
                    if engine.sha(checkpoint) != common.read_json(trained)['checkpoint_sha256']:
                        raise ValueError('Checkpoint altered: '+str(checkpoint))
                elif checkpoint.exists():
                    raise ValueError('Checkpoint without completion marker: '+str(checkpoint))
                if complete.exists():
                    saved = common.read_json(complete)
                    if (not trained.exists() or saved['checkpoint_sha256'] != engine.sha(checkpoint)
                            or saved['training_completion_sha256'] != engine.sha(trained)):
                        raise ValueError('Completed split altered.')
                    print('ALREADY COMPLETE:', stage, task, source, split['split'], flush=True)
                    continue
                if not trained.exists():
                    if time.monotonic() >= deadline: raise engine.BudgetExpired()
                    # run_fold excludes first; the remaining IDs are exactly this split's training people.
                    ids = [*split['train_subjects'], first]
                    subset = profiles.set_index('Subject').loc[sorted(ids)].reset_index()
                    engine.run_fold(arrays, groups, subset, NAME, source, first, prior, None, folder,
                        SimpleNamespace(epoch_cap=100, batch_size=16), deadline, split['split']-1)
                rows = common.evaluate_group(checkpoint, arrays, groups, profiles, split, NAME, source, None)
                engine.json_write(complete, dict(predictions=rows, checkpoint_sha256=engine.sha(checkpoint),
                                                training_completion_sha256=engine.sha(trained)))
                summarize(args.output)
        del arrays, groups, short
        gc.collect()


def preflight():
    torch.manual_seed(42)
    model = RatioWaveNetZuCo().train()
    logits, _ = model(torch.randn(2, 105, 250))
    loss = F.cross_entropy(logits, torch.tensor([0, 1])); loss.backward()
    if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all()
                                      for p in model.parameters()):
        raise ValueError('Nonfinite synthetic preflight.')
    print(NAME, 'ready; parameters:', sum(p.numel() for p in model.parameters()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['all', 'zuco1-loso', 'zuco1-random', 'zuco2-loso', 'zuco2-random'], default='all')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/ratiowavenet_rdwt_zuco_v1')
    parser.add_argument('--compact-root', type=Path, default=ROOT/'runs')
    parser.add_argument('--whole-root', type=Path, default=ROOT/'runs/whole_sentence_pilot_v1')
    parser.add_argument('--zuco2-input', type=Path, default=ROOT/'runs/zuco2_whole_reading_v2')
    parser.add_argument('--max-hours', type=float, default=0)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--preflight-only', action='store_true', help='Synthetic model check; no cache required.')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    if args.preflight_only:
        preflight(); return
    if not np.isfinite(args.max_hours) or args.max_hours < 0: parser.error('Invalid --max-hours.')
    for name in ['output', 'compact_root', 'whole_root', 'zuco2_input']:
        setattr(args, name, getattr(args, name).resolve())
    inputs = [args.whole_root, args.zuco2_input,
              *[args.compact_root/f'three_tasks_{t}_v1' for t in ['SR', 'NR', 'TSR']]]
    if any(args.output == p or args.output in p.parents or p in args.output.parents for p in inputs):
        parser.error('Use an output separate from all input directories.')
    engine, _, _ = modules()
    dependencies = ['run_zuco1_random_subject_splits.py', 'run_zuco2_random_subject_splits.py',
                    'run_zuco2_whole_reading.py', 'run_waveform_readers.py',
                    'models/benchmark_registry.py', 'models/model_single_fixation.py',
                    'models/ratiowavenet_rdwt.py', 'models/__init__.py']
    identity = dict(script_sha256=engine.sha(Path(__file__)),
        dependencies={n: engine.sha(ROOT/n) for n in dependencies}, model=NAME, architecture=OPTIONS, source=SOURCE,
        inputs={n: str(getattr(args, n)) for n in ['compact_root', 'whole_root', 'zuco2_input']},
        lr_candidates=[.001, .0003], max_epochs=100, patience=15, batch_size=16, seed=42,
        target='fast >= median training WPM', inner='ZuCo1 EEG two-window; 3 subject folds',
        outer='whole-reading 0.5s physical windows; mean per sentence then reader',
        noise='existing matched synthetic cache; EEG-selected parameters',
        inference='exploratory extension after observing other model results; no neural p-values')
    if args.report:
        summarize(args.output); return
    from download_zuco2 import download_lock
    args.output.mkdir(parents=True, exist_ok=True)
    stages = ['zuco1-loso', 'zuco1-random', 'zuco2-loso', 'zuco2-random'] if args.stage == 'all' else [args.stage]
    deadline = math.inf if args.max_hours == 0 else time.monotonic() + args.max_hours*3600
    with download_lock(args.output), installed_model():
        bind(args.output/'protocol.json', identity)
        preflight()
        try:
            for stage in stages: run_stage(args, stage, deadline)
        except engine.BudgetExpired:
            print('BUDGET REACHED: completed fits saved; rerun the same command.', flush=True)
        finally:
            summarize(args.output)


if __name__ == '__main__': main()
