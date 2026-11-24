#!/usr/bin/env python3
"""TEST 3 - Trasferimento tra dataset: ZuCo2 -> ZuCo1 e ZuCo1 -> ZuCo2 (stesso task).

Si allena su TUTTI i soggetti di un dataset e si testa su TUTTI i soggetti
dell'altro (persone mai viste, sessioni e coorti diverse). E' la prova di
generalizzazione piu' forte disponibile con questi dati.

Dettagli:
  - training con engine.run_fold (stesso motore e iperparametri congelati);
    la soglia veloce/lento e' la mediana WPM della coorte di TRAINING;
  - nel test si riportano due versioni delle etichette:
      abs : soglia della coorte di training (puo' essere sbilanciata)
      rel : mediana della coorte di test (classi bilanciate)
    + AUC e correlazione di Spearman tra probabilita' e WPM (non dipendono dalla soglia,
    utili se lo shift di dominio sposta tutte le probabilita' sopra/sotto 0.5);
  - run ripetuta con --seeds seed di training diversi e, di default, anche la
    sorgente 'noise' come controllo negativo.

Prerequisito: i due dataset devono avere gli stessi 105 canali nello stesso ordine
(il test lo verifica e si ferma altrimenti).

Uso:
  python -u exp3_cross_dataset_transfer.py --check-only
  python -u exp3_cross_dataset_transfer.py
  python -u exp3_cross_dataset_transfer.py --report
"""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import argparse
import math
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import paper_common as pc

ROOT = pc.ROOT
DIRECTIONS = {'z2_to_z1': ('z2', 'z1'), 'z1_to_z2': ('z1', 'z2')}


def prefixed(arrays, groups, profiles, tag):
    """Rinomina i soggetti (z1_/z2_) per evitare collisioni nel dizionario unico."""
    a = {(f'{tag}_{s}', src): v for (s, src), v in arrays.items()}
    g = {f'{tag}_{s}': v for s, v in groups.items()}
    p = profiles[['Subject', 'reading_wpm']].copy()
    p['Subject'] = f'{tag}_' + p.Subject
    return a, g, p


def transfer_metrics(rows):
    g = pd.DataFrame(rows)
    wpm, prob = g.reading_wpm.to_numpy(float), g.pred_prob.to_numpy(float)
    y_abs = g.y_true.to_numpy()
    y_rel = (wpm >= np.median(wpm)).astype(int)
    pred = (prob >= .5).astype(int)
    rho, p_rho = spearmanr(prob, wpm)
    return dict(
        n_test=len(g),
        ba_abs=float(balanced_accuracy_score(y_abs, pred)),
        auc_abs=float(roc_auc_score(y_abs, prob)) if len(set(y_abs)) == 2 else float('nan'),
        ba_rel=float(balanced_accuracy_score(y_rel, pred)),
        auc_rel=float(roc_auc_score(y_rel, prob)),
        spearman_rho=float(rho), spearman_p=float(p_rho),
        frac_pred_fast=float(pred.mean()), frac_true_fast_abs=float(y_abs.mean()),
        prob_min=float(prob.min()), prob_max=float(prob.max()))


def run_transfer(arrays, groups, train_prof, test_prof, model, source, prior, graph, workdir, seed_index):
    # run_fold esclude un soggetto 'heldout' dal training: usiamo un soggetto del
    # dataset di test come segnaposto (non entra mai nel training), poi valutiamo
    # TUTTI i soggetti test con evaluate_group.
    dummy = test_prof.Subject.iloc[0]
    subset = pd.concat([train_prof, test_prof[test_prof.Subject == dummy]]).sort_values('Subject').reset_index(drop=True)
    run = Path(workdir)
    run.mkdir(parents=True, exist_ok=True)
    pc.engine.run_fold(arrays, groups, subset, model, source, dummy, prior, graph, run,
                       SimpleNamespace(epoch_cap=100, batch_size=16), math.inf, seed_index)
    cutoff = float(train_prof.reading_wpm.median())
    split = dict(split=1, train_subjects=sorted(train_prof.Subject), test_subjects=sorted(test_prof.Subject),
                 threshold_wpm=cutoff)
    everyone = pd.concat([train_prof, test_prof]).sort_values('Subject').reset_index(drop=True)
    rows = pc.common.evaluate_group(run / f'{dummy}.pt', arrays, groups, everyone, split, model, source, graph)
    import shutil
    shutil.rmtree(run, ignore_errors=True)
    return rows, cutoff


def analyse(out):
    recs = [pc.read_json(f) for f in sorted((out / 'results').glob('*.json'))]
    if not recs:
        print('Nessun risultato ancora.')
        return
    t = pd.DataFrame([{k: v for k, v in r.items() if k != 'rows'} for r in recs])
    pc.write_csv(out / 'per_seed.csv', t)
    cols = ['ba_abs', 'auc_abs', 'ba_rel', 'auc_rel', 'spearman_rho', 'frac_pred_fast']
    agg = t.groupby(['direction', 'model', 'source'])[cols].agg(['mean', 'std']).round(3)
    agg.columns = [f'{a}_{b}' for a, b in agg.columns]
    agg = agg.reset_index()
    agg.insert(3, 'n_seeds', t.groupby(['direction', 'model', 'source']).size().values)
    pc.write_csv(out / 'summary.csv', agg)
    print(agg.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=['NR', 'TSR'], default='TSR')
    p.add_argument('--models', nargs='+', default=['TCFormer', pc.RATIO])
    p.add_argument('--sources', nargs='+', choices=['eeg', 'noise'], default=['eeg', 'noise'])
    p.add_argument('--directions', nargs='+', choices=list(DIRECTIONS), default=list(DIRECTIONS))
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--output', type=Path, default=ROOT / 'runs/paper_transfer_v1')
    p.add_argument('--max-hours', type=float, default=0)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--report', action='store_true')
    args = p.parse_args()
    out = args.output.resolve()
    pc.check_models(args.models)
    if args.report:
        analyse(out)
        return
    a2, g2, prof2, cfg2, _ = pc.load_zuco2(args.task, args.sources)
    a1, g1, prof1, cfg1, _ = pc.load_zuco1(args.task, args.sources)
    if cfg1['channel_labels'] != cfg2['channel_labels']:
        raise ValueError('I due dataset non hanno gli stessi canali nello stesso ordine: '
                         'il trasferimento diretto non e\' valido senza rimappatura.')
    a1, g1, prof1 = prefixed(a1, g1, prof1, 'z1')
    a2, g2, prof2 = prefixed(a2, g2, prof2, 'z2')
    arrays, groups = {**a1, **a2}, {**g1, **g2}
    profs = {'z1': prof1, 'z2': prof2}
    cfgs = {'z1': cfg1, 'z2': cfg2}
    print(f'{args.task}: ZuCo1 {len(prof1)} soggetti (mediana WPM {prof1.reading_wpm.median():.1f}), '
          f'ZuCo2 {len(prof2)} soggetti (mediana WPM {prof2.reading_wpm.median():.1f}); canali identici: OK')
    for m in args.models:
        pr = pc.frozen_params(args.task, m)
        print(f'  {m}: lr={pr.learning_rate_selected}, epoche={pr.epochs_selected}')
    total = len(args.directions) * len(args.models) * len(args.sources) * args.seeds
    print(f'Fit totali: {total}')
    if args.check_only:
        return
    pc.write_json(out / 'protocol.json', dict(task=args.task, models=args.models, sources=args.sources,
                  directions=args.directions, seeds=args.seeds, threshold='median WPM of training cohort'))
    deadline = math.inf if args.max_hours == 0 else time.monotonic() + args.max_hours * 3600
    with ExitStack() as stack:
        stack.enter_context(pc.model_context(args.models))
        for direction in args.directions:
            tr, te = DIRECTIONS[direction]
            for model in args.models:
                graph = pc.graph_for(args.task, cfgs['z2'], model)
                prior = pc.frozen_params(args.task, model)
                for source in args.sources:
                    for seed in range(args.seeds):
                        path = out / 'results' / f'{direction}_{model}_{source}_s{seed}.json'
                        if path.exists():
                            continue
                        if time.monotonic() >= deadline:
                            print('Budget raggiunto: rilanciare per riprendere.')
                            analyse(out)
                            return
                        started = time.monotonic()
                        rows, cutoff = run_transfer(arrays, groups, profs[tr], profs[te], model, source,
                                                    prior, graph, out / '_tmp' / path.stem, 5000 + seed)
                        met = transfer_metrics(rows)
                        pc.write_json(path, dict(direction=direction, model=model, source=source, seed=seed,
                                                 train_threshold_wpm=cutoff, **met, rows=rows))
                        print(f'{direction} {model:24s} {source:5s} s{seed}: BA_abs={100*met["ba_abs"]:.1f}% '
                              f'BA_rel={100*met["ba_rel"]:.1f}% AUC_rel={met["auc_rel"]:.3f} '
                              f'rho={met["spearman_rho"]:.2f} ({(time.monotonic()-started)/60:.1f} min)', flush=True)
    analyse(out)


if __name__ == '__main__':
    main()
