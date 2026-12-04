"""Reproduce the five ZuCo 2.0 TSR holdouts with frontopolar channel masks."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import exp2_channel_ablation as ablation
import paper_common as pc


TASK = 'TSR'
MODELS = ['TCFormer', pc.RATIO]
ARCHIVE = pc.ROOT / 'runs/paper_channel_ablation_v1'
COMPARATORS = {'full': 'archived_full', 'frontal_only': 'archived_anterior_only'}
METRICS = ['balanced_accuracy', 'auc']
SPLIT_KEY = ['model', 'split']


def prepare(input_run):
    task_dir = input_run / TASK
    reference = pc.ZUCO2_RUN / TASK
    expected_files = ['data_config.json', 'manifest.csv', 'reader_profiles.csv']
    if any(pc.engine.sha(task_dir / name) != pc.engine.sha(reference / name) for name in expected_files):
        raise ValueError('Input config, manifest, or reader profiles differ from the benchmark.')
    config = pc.read_json(task_dir / 'data_config.json')
    binding = pc.read_json(reference / 'graph_binding.json')
    montage = pc.ROOT / 'metadata/ZuCo2_channels_HydroCel129_template.csv'
    if pc.engine.sha(montage) != binding['sha256']:
        raise ValueError('Montage differs from the archived graph binding.')
    electrodes = ablation.channel_table(TASK, config, montage)
    if electrodes.channel_index.tolist() != list(range(105)):
        raise ValueError('Expected zero-based channel indices 0 to 104.')
    protocol_text = (ARCHIVE / 'protocol.json').read_text()
    old_protocol, end = json.JSONDecoder().raw_decode(protocol_text.lstrip())
    # The archived copy has a known stray closing fragment after its complete object.
    if protocol_text.lstrip()[end:].strip() not in ('', '"\n    ]\n  }\n}'):
        raise ValueError('Unexpected trailing material in archived ablation protocol.')
    if old_protocol['task'] != TASK or old_protocol['splits'] != 5:
        raise ValueError('Expected the original five-split TSR ablation archive.')
    anterior = electrodes.label.isin(old_protocol['frontal_channels']).to_numpy()
    if anterior.sum() != 34 or old_protocol['conditions']['full'] != electrodes.label.tolist():
        raise ValueError('Archived montage or anterior selection differs from the benchmark.')
    # Anterior-inferior forehead band in the bound template's head coordinates.
    # Freeze using geometry alone, before any new result is available.
    front = ((electrodes.y >= .075) & (electrodes.z <= .065)).to_numpy()
    if front.sum() != 10 or np.any(front & ~anterior):
        raise ValueError('Unexpected frontopolar geometry or overlap with the anterior mask.')
    old_masks = ablation.build_conditions(anterior, old_protocol['draws'], old_protocol['seed'])
    if any(electrodes.label[keep].tolist() != old_protocol['conditions'][name] for name, keep in old_masks.items()):
        raise ValueError('Could not reproduce the archived random masks from their seed.')
    generated = ablation.build_conditions(front, 3, old_protocol['seed'])
    conditions = {'frontopolar_excluded': ~front, 'frontopolar_only': front}
    conditions.update({key.replace('random_drop', 'random_exclusion'): mask
                       for key, mask in generated.items() if key.startswith('random_drop_')})
    if len({mask.tobytes() for mask in conditions.values()}) != len(conditions):
        raise ValueError('Duplicate channel masks.')
    profiles = pd.read_csv(task_dir / 'reader_profiles.csv').sort_values('Subject')
    plan = pc.common.make_plan(profiles, old_protocol['splits'], .3, 42)
    plan_path = pc.ZUCO2_HOLDOUT_RUN / TASK / 'split_plan.csv'
    original = pd.read_csv(plan_path).head(5)
    for split, saved in zip(plan, original.itertuples(), strict=True):
        if (split['split'] != saved.split or split['train_subjects'] != saved.train_subjects.split(';')
                or split['test_subjects'] != saved.test_subjects.split(';')
                or not np.isclose(split['threshold_wpm'], saved.threshold_wpm, rtol=0, atol=1e-10)):
            raise ValueError('Reconstructed plan differs from the archived holdouts.')
    schedules = {model: pc.frozen_params(TASK, model) for model in MODELS}
    comparisons, digests = [], {}
    for model in MODELS:
        for condition, display in COMPARATORS.items():
            path = ARCHIVE / 'results' / f'{model}_{condition}.json'
            record = pc.read_json(path)
            digests[path.name] = pc.engine.sha(path)
            for row, split in zip(record['splits'], plan, strict=True):
                if row['split'] != split['split'] or row['test_subjects'].split(';') != split['test_subjects']:
                    raise ValueError(f'Archived comparator has different test readers: {path}')
                comparisons.append(dict(model=model, condition=display,
                                        n_channels_kept=record['n_channels_kept'], **row))
    original_rows = {
        'TCFormer': pd.read_csv(pc.ZUCO2_HOLDOUT_RUN / 'subjects_PROGRESS.csv'),
        pc.RATIO: pd.read_csv(pc.RATIO_RUN / 'zuco2_random/subjects_PROGRESS.csv'),
    }
    for model, prior in schedules.items():
        predictions = original_rows[model].query("task == @TASK and model == @model and source == 'eeg'")
        for split in plan:
            completed = predictions[predictions.split.eq(split['split'])]
            if (len(completed) != len(split['test_subjects'])
                    or set(completed.Subject) != set(split['test_subjects'])
                    or set(completed.train_subjects) != {';'.join(split['train_subjects'])}
                    or set(completed.test_subjects) != {';'.join(split['test_subjects'])}
                    or set(completed.epochs_selected) != {prior.epochs_selected}
                    or set(completed.learning_rate_selected) != {prior.learning_rate_selected}):
                raise ValueError(f'Frozen training schedule mismatch for {model}.')
    protocol = dict(
        task=TASK, models=MODELS, input_hashes={name: pc.engine.sha(task_dir / name) for name in expected_files},
        montage_sha256=binding['sha256'], archived_ablation_protocol_sha256=pc.engine.sha(ARCHIVE / 'protocol.json'),
        archived_comparator_sha256=digests, split_plan_sha256=pc.engine.sha(plan_path),
        splits=[dict(**split, training_seed=141 + 100 * (split['split'] - 1)) for split in plan],
        schedules={model: vars(prior) for model, prior in schedules.items()},
        batch_size=16, mask_seed=old_protocol['seed'], random_sampling='uniform without replacement, over 105 channels',
        frontopolar_rule='template head-coordinate y >= 0.075 m and z <= 0.065 m',
        conditions={name: electrodes.label[keep].tolist() for name, keep in conditions.items()},
    )
    electrodes = electrodes.assign(frontopolar=front, archived_anterior=anterior, **conditions)
    return protocol, electrodes, conditions, plan, schedules, pd.DataFrame(comparisons)


def summary_rows(frame, keys, metrics):
    return frame.groupby(keys, sort=False)[metrics].agg(['mean', 'std']).pipe(
        lambda table: table.set_axis(['_'.join(column) for column in table.columns], axis=1)
    ).reset_index()


def latex_table(summary, path, caption, label, contrasts=None):
    lines = [r'\begin{table*}[t]', r'\centering', r'\small', f'\\caption{{{caption}}}',
             f'\\label{{{label}}}', r'\begin{tabular}{llrcc}', r'\toprule',
             r'Model & Condition & Kept & BA (\%) & AUC \\', r'\midrule']
    for row in summary.itertuples():
        model = 'RatioWaveNet' if row.model == pc.RATIO else row.model
        name = row.condition.replace('_', ' ').capitalize()
        ba = f'${row.balanced_accuracy_mean * 100:.1f} \\pm {row.balanced_accuracy_std * 100:.1f}$'
        auc = f'${row.auc_mean:.3f} \\pm {row.auc_std:.3f}$'
        lines.append(f'{model} & {name} & {row.n_channels_kept} & {ba} & {auc} ' + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    if contrasts is not None:
        lines += [r'\par\medskip', r'\begin{tabular}{lllcc}', r'\toprule',
                  r'Model & Condition & Comparator & $\Delta$BA (pp) & $\Delta$AUC \\', r'\midrule']
        for row in contrasts.itertuples():
            model = 'RatioWaveNet' if row.model == pc.RATIO else row.model
            condition = row.condition.replace('_', ' ').capitalize()
            comparator = row.comparator.replace('_', ' ')
            ba = f'${row.delta_ba_pp_mean:+.1f} \\pm {row.delta_ba_pp_std:.1f}$'
            auc = f'${row.delta_auc_mean:+.3f} \\pm {row.delta_auc_std:.3f}$'
            lines.append(f'{model} & {condition} & {comparator} & {ba} & {auc} ' + r'\\')
        lines += [r'\bottomrule', r'\end{tabular}']
    path.write_text('\n'.join([*lines, r'\end{table*}', '']))


def save_results(out, archived, results):
    new = pd.DataFrame(results)
    random = new[new.condition.str.startswith('random_exclusion_')]
    random_mean = (random.groupby(SPLIT_KEY + ['test_subjects', 'n_channels_kept'], as_index=False)[METRICS]
                   .mean().assign(condition='random_exclusion_mean'))
    per_split = pd.concat([archived, new, random_mean], ignore_index=True)
    summary = summary_rows(per_split, ['model', 'condition', 'n_channels_kept'], METRICS)
    comparisons = []
    for comparator in [*COMPARATORS.values(), 'random_exclusion_mean']:
        target = new if comparator != 'random_exclusion_mean' else new[new.condition.eq('frontopolar_excluded')]
        ref = per_split[per_split.condition.eq(comparator)]
        paired = target.merge(ref, on=[*SPLIT_KEY, 'test_subjects'], suffixes=('', '_reference'), validate='many_to_one')
        if len(paired) != len(target):
            raise ValueError('Missing paired comparator.')
        comparisons.append(paired.assign(
            comparator=comparator, delta_ba_pp=100 * (paired.balanced_accuracy - paired.balanced_accuracy_reference),
            delta_auc=paired.auc - paired.auc_reference,
        )[[*SPLIT_KEY, 'test_subjects', 'condition', 'comparator', 'delta_ba_pp', 'delta_auc']])
    paired = pd.concat(comparisons, ignore_index=True)
    contrasts = summary_rows(paired, ['model', 'condition', 'comparator'], ['delta_ba_pp', 'delta_auc'])
    pc.write_csv(out / 'per_split.csv', per_split)
    pc.write_csv(out / 'summary.csv', summary)
    pc.write_csv(out / 'paired_per_split.csv', paired)
    pc.write_csv(out / 'paired_summary.csv', contrasts)
    latex_table(summary, out / 'frontopolar_sensitivity.tex',
                'ZuCo 2.0 TSR channel sensitivity. Values are mean $\\pm$ sample SD across five shared holdouts. '
                'Random exclusion mean averages three masks within each split. '
                'Paired differences are computed within each split.',
                'tab:zuco2-tsr-frontopolar', contrasts[contrasts.condition.str.startswith('frontopolar')])


def bind_json(path, value):
    if path.exists() and pc.read_json(path) != value:
        raise ValueError(f'Existing run has a different binding: {path}. Select a new output directory.')
    if not path.exists():
        pc.write_json(path, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--input-run', type=Path, default=pc.ZUCO2_RUN,
                        help='Original whole-reading run directory containing the TSR cache.')
    parser.add_argument('--prepare-only', action='store_true', help='Export masks and archived comparators without fitting.')
    args = parser.parse_args()
    out = args.output.resolve()
    if any(out == p or p in out.parents for p in (ARCHIVE.resolve(), args.input_run.resolve())):
        parser.error('Output must be outside the original ablation and input runs.')
    protocol, electrodes, masks, plan, schedules, archived = prepare(args.input_run)
    bind_json(out / 'protocol.json', protocol)
    pc.write_csv(out / 'electrode_masks.csv', electrodes)
    pc.write_csv(out / 'archived_comparators_per_split.csv', archived)
    old_summary = summary_rows(archived, ['model', 'condition', 'n_channels_kept'], METRICS)
    pc.write_csv(out / 'archived_comparators_summary.csv', old_summary)
    latex_table(old_summary, out / 'archived_comparators.tex',
                'Archived ZuCo 2.0 TSR comparators. Mean $\\pm$ sample SD across the five shared holdouts.',
                'tab:zuco2-tsr-archived-comparators')
    if args.prepare_only:
        return
    arrays, groups, profiles, config, binding = pc.common.read_inputs(args.input_run, TASK, ['eeg'])
    tc_binding = pc.read_json(pc.ZUCO2_HOLDOUT_RUN / TASK / 'input_binding.json')['inputs']
    ratio_binding = pc.read_json(pc.RATIO_RUN / 'zuco2_random' / TASK / 'input_binding.json')
    if binding != tc_binding or binding != ratio_binding:
        raise ValueError('Window and sentence-group provenance differs from the original holdout runs.')
    import torch

    sources = [Path(__file__), pc.ROOT / 'exp2_channel_ablation.py', pc.ROOT / 'paper_common.py',
               pc.ROOT / 'run_zuco2_whole_reading.py', pc.ROOT / 'run_zuco2_random_subject_splits.py',
               pc.ROOT / 'run_ratiowavenet_rdwt_zuco.py',
               *sorted((pc.ROOT / 'models').glob('*.py'))]
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    bind_json(out / 'fit_binding.json', dict(
        input=binding, device=device, torch_version=str(torch.__version__), numpy_version=np.__version__,
        source_sha256={str(path.relative_to(pc.ROOT)): pc.engine.sha(path) for path in sources},
    ))
    results = []
    with pc.model_context(MODELS):
        for model in MODELS:
            graph = pc.graph_for(TASK, config, model)
            for condition, keep in masks.items():
                masked = pc.mask_arrays(arrays, keep)
                for split in plan:
                    number = split['split']
                    path = out / 'fits' / model / condition / f'split_{number:03d}.json'
                    if not path.exists():
                        predictions = pc.run_split(masked, groups, profiles, split, model, 'eeg', schedules[model],
                                                   graph, path.with_suffix(''), number - 1)
                        ba, auc = pc.split_metrics(predictions)
                        pc.write_json(path, dict(
                            model=model, condition=condition, split=number, n_channels_kept=int(keep.sum()),
                            test_subjects=';'.join(split['test_subjects']), balanced_accuracy=ba, auc=auc,
                            predictions=predictions,
                        ))
                    results.append({k: v for k, v in pc.read_json(path).items() if k != 'predictions'})
                    print(f'{model} {condition} split {number} complete ({len(results)}/50)', flush=True)
    save_results(out, archived, results)


if __name__ == '__main__':
    main()
