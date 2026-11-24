#!/usr/bin/env python3
"""TEST 1 - Permutazione delle etichette dei soggetti (holdout ripetuto, ZuCo 2.0).

Domanda: l'80% di balanced accuracy ottenuto su ZuCo2 TSR e' superiore a quello
che si ottiene assegnando a caso le velocita' di lettura ai soggetti?

Procedura per ogni permutazione p = 1..N:
  1. si permutano i valori di reading_wpm tra i 18 soggetti (EEG invariato);
  2. si genera il piano di split con la STESSA funzione dell'originale (make_plan,
     stratificazione + soglia = mediana del training, due classi nel test);
  3. si allena e si valuta ogni split con lo STESSO motore e gli stessi iperparametri;
  4. statistica = media della balanced accuracy sugli split.
La permutazione 0 e' l'identita': stesso piano e stessi seed della run originale
(riproducibilita'). p-value = (1 + #{null >= osservato}) / (1 + N).
Con piu' modelli si riporta anche il p-value family-wise (massimo tra i modelli).

Costo: N x splits x modelli training. Provare prima con --n-perm 5 per stimare i tempi.
Riprendibile: rilanciando lo stesso comando si saltano i fit gia' salvati.

Uso (dalla ROOT del progetto):
  python -u exp1_permutation_test.py --check-only
  python -u exp1_permutation_test.py --n-perm 100
  python -u exp1_permutation_test.py --report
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


def permuted_profiles(profiles, perm, seed):
    """perm=0: identita'. perm>=1: stessa permutazione per tutti i modelli."""
    p = profiles.copy()
    if perm > 0:
        rng = np.random.default_rng(seed * 100003 + perm)
        p['reading_wpm'] = rng.permutation(profiles.reading_wpm.to_numpy())
    return p


def result_path(out, perm, model):
    return out / 'results' / f'perm_{perm:04d}_{model}.json'


def analyse(out, task, models, splits):
    files = sorted((out / 'results').glob('perm_*.json'))
    recs = [pc.read_json(f) for f in files]
    table = pd.DataFrame([r for r in recs if 'balanced_accuracy_mean' in r])
    if table.empty:
        print('Nessun risultato ancora.')
        return None
    summary, null_rows = [], []
    for model in models:
        t = table[table.model == model]
        obs = t[t.perm == 0]
        null = t[t.perm >= 1]
        if obs.empty or null.empty:
            continue
        o_ba, o_auc = float(obs.balanced_accuracy_mean.iloc[0]), float(obs.auc_mean.iloc[0])
        n = len(null)
        stored = pc.stored_holdout(model, task, splits)
        summary.append(dict(
            model=model, n_perm_done=n, observed_ba=o_ba, observed_auc=o_auc,
            null_ba_mean=float(null.balanced_accuracy_mean.mean()),
            null_ba_q95=float(null.balanced_accuracy_mean.quantile(.95)),
            null_ba_max=float(null.balanced_accuracy_mean.max()),
            p_ba=(1 + int((null.balanced_accuracy_mean >= o_ba - 1e-12).sum())) / (1 + n),
            p_auc=(1 + int((null.auc_mean >= o_auc - 1e-12).sum())) / (1 + n),
            stored_original_ba=None if stored is None else stored['balanced_accuracy_mean'],
            stored_original_auc=None if stored is None else stored['auc_mean']))
        null_rows += [dict(model=model, perm=int(r.perm), balanced_accuracy_mean=r.balanced_accuracy_mean,
                           auc_mean=r.auc_mean) for r in null.itertuples()]
    if not summary:
        return None
    # family-wise: solo permutazioni completate da TUTTI i modelli analizzati
    done = [m['model'] for m in summary]
    wide_ba = table[table.model.isin(done)].pivot(index='perm', columns='model', values='balanced_accuracy_mean')
    wide_ba = wide_ba.dropna()
    if len(done) > 1 and len(wide_ba) > 1:
        obs_max = float(wide_ba.loc[0].max())
        null_max = wide_ba.drop(index=0).max(axis=1)
        p_fwe = (1 + int((null_max >= obs_max - 1e-12).sum())) / (1 + len(null_max))
        for m in summary:
            m['p_ba_familywise_max_over_models'] = p_fwe
    summary = pd.DataFrame(summary)
    pc.write_csv(out / 'summary.csv', summary)
    pc.write_csv(out / 'null_distribution.csv', null_rows)
    print(summary.to_string(index=False))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        nulls = pd.DataFrame(null_rows)
        fig, axes = plt.subplots(1, len(summary), figsize=(5 * len(summary), 3.6), squeeze=False)
        for ax, row in zip(axes[0], summary.itertuples()):
            vals = 100 * nulls[nulls.model == row.model].balanced_accuracy_mean
            ax.hist(vals, bins=20, color='#9aa5b1', edgecolor='white')
            ax.axvline(100 * row.observed_ba, color='#c0392b', lw=2, label=f'osservato {100*row.observed_ba:.1f}%')
            ax.axvline(50, color='k', ls=':', lw=1)
            ax.set_title(f'{row.model}\np = {row.p_ba:.3f}  (N={row.n_perm_done})', fontsize=10)
            ax.set_xlabel('balanced accuracy media sugli split (%)')
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / 'null_distribution.png', dpi=200)
        print('Figura:', out / 'null_distribution.png')
    except ImportError:
        pass
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=['NR', 'TSR'], default='TSR')
    p.add_argument('--models', nargs='+', default=['TCFormer', pc.RATIO])
    p.add_argument('--n-perm', type=int, default=100)
    p.add_argument('--splits', type=int, default=10, help='come nell\'holdout originale')
    p.add_argument('--seed', type=int, default=1234, help='seed delle permutazioni')
    p.add_argument('--output', type=Path, default=ROOT / 'runs/paper_permutation_v1')
    p.add_argument('--max-hours', type=float, default=0, help='0 = nessun limite')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--report', action='store_true')
    args = p.parse_args()
    out = args.output.resolve()
    pc.check_models(args.models)
    if args.report:
        analyse(out, args.task, args.models, args.splits)
        return
    arrays, groups, profiles, cfg, _ = pc.load_zuco2(args.task, ['eeg'])
    print(f'{args.task}: {len(profiles)} soggetti, {len(cfg["common_keys"])} testi comuni')
    for m in args.models:
        prior = pc.frozen_params(args.task, m)
        print(f'  {m}: lr={prior.learning_rate_selected}, epoche={prior.epochs_selected}, '
              f'osservato originale={pc.stored_holdout(m, args.task, args.splits)}')
    plan0 = pc.common.make_plan(profiles, args.splits, .3, 42)
    print('Piano reale, soggetti test split 1:', plan0[0]['test_subjects'])
    print(f'Fit totali previsti: {(args.n_perm + 1) * args.splits * len(args.models)}')
    if args.check_only:
        return
    deadline = math.inf if args.max_hours == 0 else time.monotonic() + args.max_hours * 3600
    pc.write_json(out / 'protocol.json', dict(task=args.task, models=args.models, splits=args.splits,
                  seed=args.seed, n_perm_requested=args.n_perm, test_fraction=.3, plan_seed=42,
                  source='eeg', statistic='mean over splits of balanced accuracy'))
    with ExitStack() as stack:
        stack.enter_context(pc.model_context(args.models))
        graphs = {m: pc.graph_for(args.task, cfg, m) for m in args.models}
        priors = {m: pc.frozen_params(args.task, m) for m in args.models}
        t0, fits = time.monotonic(), 0
        for perm in range(0, args.n_perm + 1):
            todo = [m for m in args.models if not result_path(out, perm, m).exists()]
            if not todo:
                continue
            prof = permuted_profiles(profiles, perm, args.seed)
            try:
                plan = pc.common.make_plan(prof, args.splits, .3, 42)
            except ValueError as exc:
                for m in todo:
                    pc.write_json(result_path(out, perm, m), dict(perm=perm, model=m, skipped=str(exc)))
                continue
            for m in todo:
                if time.monotonic() >= deadline:
                    print('Budget raggiunto: rilanciare lo stesso comando per riprendere.')
                    analyse(out, args.task, args.models, args.splits)
                    return
                started = time.monotonic()
                stats, _rows = pc.evaluate_plan(arrays, groups, prof, plan, m, 'eeg', priors[m], graphs[m],
                                                out / '_tmp' / f'p{perm}_{m}', seed_base=1000 * perm)
                ba = float(np.mean([s['balanced_accuracy'] for s in stats]))
                auc = float(np.mean([s['auc'] for s in stats]))
                pc.write_json(result_path(out, perm, m), dict(
                    perm=perm, model=m, balanced_accuracy_mean=ba, auc_mean=auc, splits=stats,
                    elapsed_s=time.monotonic() - started))
                fits += 1
                done_min = (time.monotonic() - t0) / 60
                print(f'[perm {perm:4d}/{args.n_perm}] {m}: BA={100*ba:.1f}% AUC={auc:.3f} '
                      f'({time.monotonic()-started:.0f}s; {fits} blocchi, {done_min:.0f} min totali)', flush=True)
    analyse(out, args.task, args.models, args.splits)


if __name__ == '__main__':
    main()
