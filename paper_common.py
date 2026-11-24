#!/usr/bin/env python3
"""Utilita' condivise dai tre esperimenti aggiuntivi per il paper.

Posizione: ROOT del progetto, accanto a run_zuco2_whole_reading.py.
Nessun file del repository viene modificato. Si riusano cosi' come sono:
  - engine.run_fold            (training: stesso optimizer, loss, scaler, seed)
  - common.evaluate_group      (valutazione di un gruppo di soggetti test)
  - common.make_plan           (generazione degli split holdout)
  - i parametri congelati (LR, epoche) gia' salvati nei protocol.json
Cosi' i nuovi numeri sono confrontabili con quelli gia' in tabella.
"""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import json
import math
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import run_zuco2_whole_reading as engine            # noqa: E402
import run_zuco2_random_subject_splits as common    # noqa: E402

RATIO = 'RatioWaveNet_RDWT_ZuCo'
ZUCO2_RUN = ROOT / 'runs/zuco2_whole_reading_v2'            # cache finestre ZuCo2
RATIO_RUN = ROOT / 'runs/ratiowavenet_rdwt_zuco_v1'         # parametri congelati RatioWaveNet
ZUCO2_HOLDOUT_RUN = ROOT / 'runs/zuco2_random_subject_splits_v1'
ZUCO1_COMPACT = ROOT / 'runs'                               # three_tasks_{task}_v1
ZUCO1_WHOLE = ROOT / 'runs/whole_sentence_pilot_v1'         # cache finestre ZuCo1


# ----------------------------------------------------------------- file helpers
def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, default=_json_default) + '\n')
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def write_csv(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    engine.csv_write(Path(path), rows)


# ------------------------------------------------------------ modelli / parametri
def model_context(models):
    """RatioWaveNet non e' nel registro: lo installa il runner originale (solo in memoria)."""
    if RATIO in models:
        from run_ratiowavenet_rdwt_zuco import installed_model
        return installed_model()
    return nullcontext()


def check_models(models):
    from models.benchmark_registry import MODEL_NAMES
    bad = [m for m in models if m not in MODEL_NAMES and m != RATIO]
    if bad:
        raise ValueError(f'Modelli sconosciuti: {bad}. Validi: {MODEL_NAMES + [RATIO]}')


def frozen_params(task, model):
    """LR/epoche congelati (scelti sulle selezioni interne di ZuCo1, mai sui test ZuCo2)."""
    if model == RATIO:
        records = read_json(RATIO_RUN / 'frozen_zuco2_parameters.json')['parameters']
    else:
        records = read_json(ZUCO2_RUN / 'protocol.json')['frozen_parameters']
    row = [r for r in records if r['task'] == task and r['model'] == model]
    if len(row) != 1:
        raise ValueError(f'Parametri congelati non trovati/ambigui per {task}/{model}')
    return SimpleNamespace(**row[0])


# ------------------------------------------------------------------------ dati
def load_zuco2(task, sources):
    """-> arrays, groups, profiles, cfg, binding (stesso loader dell'holdout originale)."""
    return common.read_inputs(ZUCO2_RUN, task, sources)


def load_zuco1(task, sources):
    import run_zuco1_random_subject_splits as z1
    arrays, groups, _short, profiles, cfg, binding = z1.load_inputs(
        ZUCO1_COMPACT, ZUCO1_WHOLE, task, sources)
    return arrays, groups, profiles, cfg, binding


def graph_for(task, cfg, model):
    """Grafo solo per i modelli che lo richiedono (TCFormer e RatioWaveNet: None)."""
    graph, _ = common.graph_for(ZUCO2_RUN, task, cfg, [model])
    return graph


class ChannelMasked:
    """Vista in sola lettura della cache con alcuni canali azzerati.

    L'azzeramento avviene prima dello scaler: i canali mascherati hanno media 0
    e std 1 (lo scaler imposta std=1 se <1e-12), quindi arrivano al modello a 0
    e l'architettura (105 canali) resta identica.
    """
    def __init__(self, base, keep):
        self.base = base
        self.keep = np.asarray(keep, dtype=bool)
        if self.keep.shape != (base.shape[1],):
            raise ValueError('Maschera canali incompatibile con la cache.')
        self.shape = base.shape
        self.dtype = np.dtype('float32')

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        x = np.array(self.base[index], dtype='float32', copy=True)
        x[..., ~self.keep, :] = 0.0
        return x


def mask_arrays(arrays, keep):
    return {key: ChannelMasked(value, keep) for key, value in arrays.items()}


# --------------------------------------------------------------- training/eval
def run_split(arrays, groups, profiles, split, model, source, prior, graph, workdir, seed_index):
    """Un fit holdout: allena sui soggetti di training dello split, valuta i soggetti test.

    Replica esattamente la sequenza di run_zuco2_random_subject_splits.main():
    run_fold con il primo soggetto test come 'heldout' (non entra nel training),
    poi evaluate_group su tutti i soggetti test. Il checkpoint e' temporaneo.
    """
    first = split['test_subjects'][0]
    run = Path(workdir)
    run.mkdir(parents=True, exist_ok=True)
    subset = profiles[profiles.Subject.isin([*split['train_subjects'], first])].copy()
    engine.run_fold(arrays, groups, subset, model, source, first, prior, graph, run,
                    SimpleNamespace(epoch_cap=100, batch_size=16), math.inf, seed_index)
    rows = common.evaluate_group(run / f'{first}.pt', arrays, groups, profiles,
                                 split, model, source, graph)
    shutil.rmtree(run, ignore_errors=True)
    return rows


def split_metrics(rows):
    g = pd.DataFrame(rows)
    ba = float(balanced_accuracy_score(g.y_true, g.pred_label))
    auc = float(roc_auc_score(g.y_true, g.pred_prob)) if g.y_true.nunique() == 2 else float('nan')
    return ba, auc


def evaluate_plan(arrays, groups, profiles, plan, model, source, prior, graph, workdir, seed_base=0):
    """Esegue tutti gli split di un piano. seed_index = seed_base + split-1.

    Con seed_base=0 e il piano originale (make_plan(profiles,10,.3,42)) i seed sono
    gli stessi della run holdout originale: su GPU con cudnn deterministico si
    dovrebbero riottenere gli stessi numeri (controllo di riproducibilita').
    """
    stats, rows_all = [], []
    for split in plan:
        rows = run_split(arrays, groups, profiles, split, model, source, prior, graph,
                         Path(workdir) / f'split_{split["split"]:03d}',
                         seed_base + split['split'] - 1)
        ba, auc = split_metrics(rows)
        stats.append(dict(split=split['split'], balanced_accuracy=ba, auc=auc,
                          test_subjects=';'.join(split['test_subjects'])))
        rows_all.extend(rows)
    return stats, rows_all


def stored_holdout(model, task, splits):
    """Media BA/AUC (sugli split) gia' presente nelle run originali, o None."""
    if model == RATIO:
        base = RATIO_RUN / 'zuco2_random' / task / 'eeg'
    else:
        base = ZUCO2_HOLDOUT_RUN / task / f'{model}_eeg'
    ba, auc = [], []
    for s in range(1, splits + 1):
        path = base / f'split_{s:03d}' / 'COMPLETE.json'
        if not path.exists():
            return None
        b, a = split_metrics(read_json(path)['predictions'])
        ba.append(b)
        auc.append(a)
    return dict(balanced_accuracy_mean=float(np.mean(ba)), auc_mean=float(np.mean(auc)))
