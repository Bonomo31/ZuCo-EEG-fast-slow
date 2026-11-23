#!/usr/bin/env python3
"""Extend the completed whole-reading pilot to the six remaining models.

Requires the ORIGINAL run_whole_sentence_pilot.py beside this file, the
completed pilot for NR/SR/TSR, and the previous 9-model short-window benchmark.
Reuse is read-only: original caches and three-model results are never changed.
New checkpoints/results go to runs/whole_sentence_all_models_v1.
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import run_whole_sentence_pilot as engine

PILOT_MODELS = ['EEG_GCN_v4', 'BrainFormer', 'EEGGCN']


def check_saved_prediction(row, model, source, subject, profiles, previous):
    reference = profiles.set_index('Subject').reading_wpm
    training = set(reference.index)-{subject}
    threshold = float(reference.loc[sorted(training)].median())
    if (row['model'] != model or row['source'] != source or row['Subject'] != subject
            or set(row['train_subjects'].split(';')) != training
            or not np.isclose(row['threshold_wpm'], threshold)
            or not np.isclose(row['reading_wpm'], reference[subject])
            or row['y_true'] != int(reference[subject] >= threshold)
            or not np.isfinite(row['pred_prob']) or not 0 <= row['pred_prob'] <= 1
            or row['pred_label'] != int(row['pred_prob'] >= .5)
            or row['learning_rate_selected'] != float(previous.learning_rate_selected)
            or row['epochs_selected'] != int(previous.epochs_selected)):
        raise ValueError(f'Predizione/parametri non coerenti: {model}/{source}/{subject}')


def read_done(folder, model, source, subject, profiles, previous):
    path = folder/f'{subject}_COMPLETE.json'
    if not path.is_file():
        return None
    saved = json.loads(path.read_text())
    if engine.sha(folder/f'{subject}.pt') != saved['checkpoint_sha256']:
        raise ValueError(f'Checkpoint modificato: {folder}/{subject}')
    row = saved['prediction']
    check_saved_prediction(row, model, source, subject, profiles, previous)
    return row


def check_protocol(project, task, original, pilot, graph, model_sources):
    from models.benchmark_registry import DEFAULT_OPTIONS
    cfg = json.loads((pilot/'protocol.json').read_text())
    expected = dict(script_sha256=engine.sha(Path(engine.__file__)),
        original_config_sha256=engine.sha(original/'data_config.json'),
        manifest_sha256=engine.sha(original/'manifest.csv'),
        profiles_sha256=engine.sha(original/'reader_profiles.csv'),
        registry_sha256=engine.sha(project/'models/benchmark_registry.py'),
        model_sources=model_sources, graph_sha256=engine.sha(graph),
        models=PILOT_MODELS, fs=500, samples=250, filter=[1, 45], seed=42,
        epoch_cap=100, batch_size=16, sources=['eeg', 'noise'],
        optimization='all windows; class/reader/sentence balanced loss; same updates/epoch as 2-window benchmark',
        aggregation='equal mean probability per sentence then per reader',
        hyperparameters='reuse previous EEG inner-selected parameters, separately for each outer heldout')
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f'{task}: pilota incompatibile ({key}). Non modificare gli hash: '
                             'confrontare la versione originale del file/protocollo.')
    for model in PILOT_MODELS:
        if cfg['previous_predictions_sha256'][model] != engine.sha(
                original/f'{model}_eeg'/'predictions_COMPLETE.csv'):
            raise ValueError('Predizioni del precedente benchmark modificate.')
    return cfg


def read_cache(pilot, manifest, profiles):
    """Open validated memmaps only; never regenerate or modify pilot inputs."""
    arrays, groups = {}, {}
    for subject in profiles.Subject:
        cache = pilot/'windows'
        digests = json.loads((cache/f'{subject}_COMPLETE.json').read_text())
        for source in ['eeg', 'noise', 'groups']:
            name = f'{subject}_groups.npy' if source == 'groups' else f'{subject}_{source}.npy'
            if engine.sha(cache/name) != digests[source]:
                raise ValueError(f'Cache modificata: {cache/name}')
        g = np.load(cache/f'{subject}_groups.npy')
        rows = manifest[manifest.Subject == subject]
        expected_counts = [len(engine.starts_for(int(round(d*500))+1)) for d in rows.duration_s]
        expected_groups = np.repeat(np.arange(len(rows)), expected_counts)
        if not np.array_equal(g, expected_groups):
            raise ValueError('Finestre/frasi della cache non corrispondenti al manifest.')
        groups[subject] = g
        for source in ['eeg', 'noise']:
            x = np.load(cache/f'{subject}_{source}.npy', mmap_mode='r')
            if x.shape != (len(g), 105, 250) or x.dtype != np.dtype('float32'):
                raise ValueError('Forma o tipo cache non corrispondente.')
            arrays[(subject, source)] = x
    return arrays, groups


def write_summary(output, pilot, tasks, all_models):
    from run_waveform_readers import classification_metrics
    metrics, people, coverage = [], [], []
    for task in tasks:
        for model in all_models:
            for source in ['eeg', 'noise']:
                root = pilot if model in PILOT_MODELS else output
                folder = root/task/f'{model}_{source}'
                complete = folder/'predictions_COMPLETE.csv'
                if complete.is_file():
                    table = pd.read_csv(complete)
                    stat = classification_metrics(table)
                    stat['confusion_matrix'] = json.dumps(stat['confusion_matrix'])
                    row = dict(task=task, model=model, source=source,
                               reused_pilot=model in PILOT_MODELS, **stat)
                    if source == 'eeg':
                        before = table.copy()
                        before['pred_label'] = table.previous_pred_label
                        before['pred_prob'] = table.previous_pred_prob
                        old = classification_metrics(before)
                        row.update(previous_BA=old['balanced_accuracy'],
                                   previous_auc=old['auc'],
                                   delta_BA=stat['balanced_accuracy']-old['balanced_accuracy'])
                    metrics.append(row)
                    people.extend(dict(task=task, reused_pilot=model in PILOT_MODELS, **r)
                                  for r in table.to_dict('records'))
                elif folder.is_dir():
                    for path in sorted(folder.glob('*_COMPLETE.json')):
                        saved = json.loads(path.read_text())
                        if 'prediction' in saved:
                            people.append(dict(task=task, reused_pilot=False, **saved['prediction']))
                coverage.append(dict(task=task, model=model, source=source, complete=complete.is_file()))
    engine.csv_write(output/'coverage.csv', coverage)
    if people:
        engine.csv_write(output/'subjects_PROGRESS.csv', people)
    if metrics:
        engine.csv_write(output/'comparison_COMPLETE_MODELS.csv', metrics)
        t = pd.DataFrame(metrics)
        print(t[['task', 'model', 'source', 'correct_subjects', 'n_subjects',
                 'balanced_accuracy', 'auc', 'previous_BA', 'delta_BA']].to_string(index=False), flush=True)
        eeg = t[t.source == 'eeg']
        eeg.pivot(index='model', columns='task', values='balanced_accuracy').to_csv(
            output/'table_EEG_BA.csv')
        noise = t[t.source == 'noise']
        noise.pivot(index='model', columns='task', values='balanced_accuracy').to_csv(
            output/'table_noise_BA.csv')
    return sum(r['complete'] for r in coverage), len(coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--pilot', type=Path, default=Path('runs/whole_sentence_pilot_v1'))
    parser.add_argument('--output', type=Path, default=Path('runs/whole_sentence_all_models_v1'))
    parser.add_argument('--tasks', nargs='+', choices=['NR', 'SR', 'TSR'], default=['NR', 'SR', 'TSR'])
    parser.add_argument('--graph-csv', type=Path)
    parser.add_argument('--max-hours', type=float, default=2)
    args = parser.parse_args()
    if not np.isfinite(args.max_hours) or args.max_hours <= 0 or len(set(args.tasks)) != len(args.tasks):
        parser.error('Budget positivo e task senza ripetizioni richiesti.')
    project = args.project.resolve()
    pilot = (project/args.pilot).resolve()
    output = (project/args.output).resolve()
    if output == pilot or pilot in output.parents or output in pilot.parents:
        parser.error('Usare cartelle separate per il pilota e i nuovi risultati.')
    from models.benchmark_registry import MODEL_NAMES, DEFAULT_OPTIONS, make_benchmark_model
    from analysis.task_reader_network import model_source_hashes
    from analysis.zuco_three_tasks import checked_graph
    from run_all_tasks import find_graph
    import torch
    models = list(MODEL_NAMES)
    remaining = [m for m in models if m not in PILOT_MODELS]
    # Configure the original, unchanged engine for the expanded experiment.
    engine.MODELS = models
    engine.ROLES.update({m: 'additional_model' for m in remaining})
    references = {t: engine.load_reference(project, t) for t in args.tasks}
    graph_path = find_graph(project, {t: r[1] for t, r in references.items()}, args.graph_csv)
    sources = model_source_hashes(project)
    for task, (original, cfg, manifest, profiles, previous) in references.items():
        check_protocol(project, task, original, pilot/task, graph_path, sources)
        for model in PILOT_MODELS:
            for source in ['eeg', 'noise']:
                folder = pilot/task/f'{model}_{source}'
                if not (folder/'predictions_COMPLETE.csv').is_file():
                    raise ValueError(f'Completare prima il pilota: {folder}')
                for subject in profiles.Subject:
                    if read_done(folder, model, source, subject, profiles, previous[model].loc[subject]) is None:
                        raise ValueError(f'Fold pilota mancante: {folder}/{subject}')
    graph = checked_graph(graph_path, references[args.tasks[0]][1])
    for model in remaining:
        probe = make_benchmark_model(model, 105, 250, DEFAULT_OPTIONS.get(model, {}), graph)
        logits, _ = probe(torch.randn(2, 105, 250))
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
        if not torch.isfinite(logits).all():
            raise ValueError(f'Preflight fallito: {model}')
        del probe
        print('READY:', model, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    print('Modelli gia completati, non riaddestrati:', PILOT_MODELS, flush=True)
    print('Modelli aggiuntivi:', remaining, flush=True)
    print('Cache riutilizzata senza copie:', pilot, flush=True)
    print('Device:', 'CUDA' if torch.cuda.is_available() else 'CPU', flush=True)
    # These are the fixed engine settings already used for the pilot.
    settings = argparse.Namespace(epoch_cap=100, batch_size=16)
    identity = dict(driver_sha256=engine.sha(Path(__file__)),
        engine_sha256=engine.sha(Path(engine.__file__)),
        model_sources=sources, registry_sha256=engine.sha(project/'models/benchmark_registry.py'),
        graph_sha256=engine.sha(graph_path), models=models, batch_size=16, epoch_cap=100,
        note='Exact same engine/protocol as pilot; frozen previous EEG inner-selected LR/epochs')
    identity = json.loads(json.dumps(identity))
    protocol = output/'protocol.json'
    if protocol.is_file() and json.loads(protocol.read_text()) != identity:
        raise ValueError('Codice/protocollo cambiato: usare una nuova --output.')
    engine.json_write(protocol, identity)
    deadline = time.monotonic()+args.max_hours*3600
    engine.json_write(output/'status.json', dict(state='running'))
    try:
        for task, (original, cfg, manifest, profiles, previous) in references.items():
            task_out = output/task
            task_out.mkdir(exist_ok=True)
            binding = dict(pilot_protocol_sha256=engine.sha(pilot/task/'protocol.json'),
                original_config_sha256=engine.sha(original/'data_config.json'),
                previous_predictions_sha256={m: engine.sha(original/f'{m}_eeg'/'predictions_COMPLETE.csv')
                                             for m in models})
            bound = task_out/'input_binding.json'
            if bound.is_file() and json.loads(bound.read_text()) != binding:
                raise ValueError('Dati/parametri precedenti modificati.')
            engine.json_write(bound, binding)
            arrays, groups = read_cache(pilot/task, manifest, profiles)
            graph = checked_graph(graph_path, cfg)
            for source in ['eeg', 'noise']:
                for model in remaining:
                    folder = task_out/f'{model}_{source}'
                    folder.mkdir(exist_ok=True)
                    rows = []
                    for i, subject in enumerate(profiles.Subject):
                        row = read_done(folder, model, source, subject, profiles, previous[model].loc[subject])
                        if row is None:
                            if time.monotonic() >= deadline:
                                raise engine.BudgetExpired()
                            row = engine.run_fold(arrays, groups, profiles, model, source, subject,
                                previous[model].loc[subject], graph, folder, settings, deadline, i)
                        else:
                            print('GIA COMPLETO:', task, model, source, subject, flush=True)
                        rows.append(row)
                        engine.save_report(task_out, task, model, source, rows, previous[model], len(profiles))
                    write_summary(output, pilot, args.tasks, models)
            del arrays, groups
            gc.collect()
        engine.json_write(output/'status.json', dict(state='complete'))
    except engine.BudgetExpired:
        engine.json_write(output/'status.json', dict(state='budget_reached'))
        print('BUDGET RAGGIUNTO. Rilanciare lo stesso comando: solo il fold in corso riparte.', flush=True)
    except BaseException as exc:
        engine.json_write(output/'status.json', dict(state='interrupted', reason=str(exc)))
        raise
    finally:
        complete, total = write_summary(output, pilot, args.tasks, models)
        print(f'Esperimenti completi: {complete}/{total}. Risultati: {output}', flush=True)
        (output/'READ_ME.txt').write_text(
            'Confronto esplorativo di tutti i nove modelli sulle tre task.\n'
            'Tre modelli riutilizzati dal pilota, sei aggiunti, EEG e rumore per tutti.\n'
            'Non spostare/cancellare la cartella pilota: contiene cache e checkpoint riutilizzati.\n'
            'Protocollo identico al pilota: tutte le finestre fisiche, media per frase e lettore.\n'
            'Ordine temporale fra finestre perso; durata/conteggio non forniti alla rete.\n'
            'La media a conteggio variabile puo contenere effetti indiretti della durata.\n'
            'LR/epoche riutilizzati dalla selezione interna del vecchio benchmark, senza nuova ottimizzazione.\n'
            'Nessun p-value o evidenza confermativa. Stesse 12 persone nelle tre task.\n'
            'Un esito negativo non dimostra assenza di relazione EEG-velocita.\n'
            'Budget per invocazione: ripresa dei fold completi, quello interrotto riparte.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
