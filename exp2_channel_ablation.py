#!/usr/bin/env python3
"""TEST 2 - Controllo degli artefatti oculari tramite ablazione di canali (ZuCo 2.0).

Perche': la velocita' di lettura e' legata al numero di saccadi, che contaminano
l'EEG (soprattutto i canali frontali). Se il classificatore sfrutta quelle
componenti, la prestazione dovrebbe resistere alla rimozione dei canali
posteriori e crollare senza quelli frontali. Condizioni (stesso piano holdout
dell'originale, stessi seed, stessi iperparametri congelati):

  full              105 canali (riproduce la run originale: controllo)
  no_frontal        canali frontali azzerati
  frontal_only      solo canali frontali
  random_drop_i     stesso numero di canali azzerati, scelti a caso (i = 1..D)
  random_keep_i     stesso numero di canali tenuti, scelti a caso   (i = 1..D)

Lettura: no_frontal ~ full e frontal_only ~ random_keep  => nessuna evidenza di
dipendenza dai frontali. frontal_only >> random_keep o no_frontal << random_drop
=> sospetto di segnale oculare/frontale. Limite: e' una prova indiretta; il
controllo rigoroso resta ICA/regressione EOG sui dati grezzi (se disponibili).
I file Preprocessed di ZuCo potrebbero gia' contenere una rimozione degli
artefatti: va verificato nella documentazione del dataset.

I canali frontali si scelgono dalla colonna 'region' del CSV del grafo
(--frontal-regex, default 'front') oppure con una lista esplicita --frontal-labels.
Prima esegui --check-only e controlla che i canali selezionati siano quelli giusti.

Uso:
  python -u exp2_channel_ablation.py --check-only
  python -u exp2_channel_ablation.py
  python -u exp2_channel_ablation.py --report
"""
from contextlib import ExitStack
from pathlib import Path
import argparse
import math
import time

import numpy as np
import pandas as pd

import paper_common as pc

ROOT = pc.ROOT


def channel_table(task, cfg, graph_csv):
    path = graph_csv
    if path is None:
        binding = pc.ZUCO2_RUN / task / 'graph_binding.json'
        if not binding.exists():
            raise FileNotFoundError(f'{binding} assente: indicare --graph-csv metadata/ZuCo2_channels_HydroCel129_template.csv')
        path = Path(pc.read_json(binding)['path'])
        if not path.exists():   # repository spostato: stesso CSV, nuova cartella
            alt = ROOT / 'metadata' / path.name
            print(f'Percorso registrato non trovato ({path}); uso {alt}')
            path = alt
    table = pd.read_csv(path).sort_values('channel_index').reset_index(drop=True)
    if table.label.tolist() != cfg['channel_labels']:
        raise ValueError('Ordine/etichette dei canali del CSV diversi dalla cache.')
    return table


def frontal_mask(table, regex, labels):
    if labels:
        mask = table.label.isin(labels).to_numpy()
    else:
        if 'region' not in table.columns:
            raise ValueError(f'Colonna "region" assente (colonne: {list(table.columns)}). Usare --frontal-labels.')
        mask = table.region.astype(str).str.contains(regex, case=False, regex=True).to_numpy()
    if mask.sum() == 0 or mask.sum() >= len(mask):
        raise ValueError('Selezione frontale vuota o totale. Regioni disponibili:\n'
                         + table.region.value_counts().to_string())
    return mask


def build_conditions(front, draws, seed):
    rng = np.random.default_rng(seed)
    n, k = len(front), int(front.sum())
    conds = {'full': np.ones(n, bool), 'no_frontal': ~front, 'frontal_only': front.copy()}
    for d in range(1, draws + 1):
        m = np.ones(n, bool)
        m[rng.choice(n, size=k, replace=False)] = False
        conds[f'random_drop_{d}'] = m
        m = np.zeros(n, bool)
        m[rng.choice(n, size=k, replace=False)] = True
        conds[f'random_keep_{d}'] = m
    return conds


def analyse(out, models, splits, task):
    recs = [pc.read_json(f) for f in sorted((out / 'results').glob('*.json'))]
    if not recs:
        print('Nessun risultato ancora.')
        return
    t = pd.DataFrame([{k: v for k, v in r.items() if k != 'splits'} for r in recs])
    t['balanced_accuracy_sd_splits_descriptive'] = [
        float(np.std([s['balanced_accuracy'] for s in r['splits']], ddof=1)) for r in recs]
    rows = []
    for model in models:
        m = t[t.model == model]
        stored = pc.stored_holdout(model, task, splits)
        for r in m.itertuples():
            rows.append(dict(model=model, condition=r.condition, n_channels_kept=r.n_channels_kept,
                             balanced_accuracy_mean=r.balanced_accuracy_mean, auc_mean=r.auc_mean,
                             ba_sd_splits_descriptive=r.balanced_accuracy_sd_splits_descriptive,
                             stored_original_ba=None if stored is None else stored['balanced_accuracy_mean']))
    summary = pd.DataFrame(rows)
    # media dei controlli casuali, per leggere subito il confronto
    summary['group'] = summary.condition.str.replace(r'_\d+$', '', regex=True)
    pc.write_csv(out / 'summary.csv', summary)
    print(summary.drop(columns='group').to_string(index=False))
    grouped = summary.groupby(['model', 'group']).agg(
        ba=('balanced_accuracy_mean', 'mean'), auc=('auc_mean', 'mean'), n=('condition', 'count')).reset_index()
    pc.write_csv(out / 'summary_by_group.csv', grouped)
    print('\nMedia per gruppo di condizioni:')
    print(grouped.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=['NR', 'TSR'], default='TSR')
    p.add_argument('--models', nargs='+', default=['TCFormer', pc.RATIO])
    p.add_argument('--splits', type=int, default=10)
    p.add_argument('--draws', type=int, default=2, help='estrazioni casuali per i controlli random_drop/keep')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--frontal-regex', default='front')
    p.add_argument('--frontal-labels', nargs='*', default=None, help='etichette canali, es. E1 E2 ...')
    p.add_argument('--graph-csv', type=Path, default=None)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/paper_channel_ablation_v1')
    p.add_argument('--max-hours', type=float, default=0)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--report', action='store_true')
    args = p.parse_args()
    out = args.output.resolve()
    pc.check_models(args.models)
    if args.report:
        analyse(out, args.models, args.splits, args.task)
        return
    arrays, groups, profiles, cfg, _ = pc.load_zuco2(args.task, ['eeg'])
    table = channel_table(args.task, cfg, args.graph_csv.resolve() if args.graph_csv else None)
    front = frontal_mask(table, args.frontal_regex, args.frontal_labels)
    conds = build_conditions(front, args.draws, args.seed)
    plan = pc.common.make_plan(profiles, args.splits, .3, 42)
    if 'region' in table.columns:
        print('Regioni nel CSV:\n' + table.region.value_counts().to_string())
    print(f'\nCanali "frontali" selezionati: {int(front.sum())}/{len(front)}')
    print('  ', ', '.join(table.label[front].tolist()))
    print(f'Condizioni: {list(conds)}; fit totali: {len(conds) * args.splits * len(args.models)}')
    if args.check_only:
        return
    pc.write_json(out / 'protocol.json', dict(
        task=args.task, models=args.models, splits=args.splits, draws=args.draws, seed=args.seed,
        frontal_channels=table.label[front].tolist(),
        conditions={k: table.label[v].tolist() for k, v in conds.items()}))
    deadline = math.inf if args.max_hours == 0 else time.monotonic() + args.max_hours * 3600
    with ExitStack() as stack:
        stack.enter_context(pc.model_context(args.models))
        graphs = {m: pc.graph_for(args.task, cfg, m) for m in args.models}
        for model in args.models:
            prior = pc.frozen_params(args.task, model)
            for name, keep in conds.items():
                path = out / 'results' / f'{model}_{name}.json'
                if path.exists():
                    continue
                if time.monotonic() >= deadline:
                    print('Budget raggiunto: rilanciare per riprendere.')
                    analyse(out, args.models, args.splits, args.task)
                    return
                started = time.monotonic()
                stats, _ = pc.evaluate_plan(pc.mask_arrays(arrays, keep) if name != 'full' else arrays,
                                            groups, profiles, plan, model, 'eeg', prior, graphs[model],
                                            out / '_tmp' / f'{model}_{name}', seed_base=0)
                ba = float(np.mean([s['balanced_accuracy'] for s in stats]))
                auc = float(np.mean([s['auc'] for s in stats]))
                pc.write_json(path, dict(model=model, condition=name, n_channels_kept=int(keep.sum()),
                                         balanced_accuracy_mean=ba, auc_mean=auc, splits=stats))
                print(f'{model:24s} {name:16s} canali={int(keep.sum()):3d} BA={100*ba:.1f}% AUC={auc:.3f} '
                      f'({(time.monotonic()-started)/60:.1f} min)', flush=True)
    analyse(out, args.models, args.splits, args.task)


if __name__ == '__main__':
    main()
