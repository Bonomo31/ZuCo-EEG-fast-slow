"""Full nested EEGNet permutation test for the frozen physical-window run.

No inference on shuffled fixed predictions. WPM are permuted across readers;
every model is refitted, including inner splits, training thresholds, scaling,
learning-rate selection and stopping. First execute one computational pilot.
Do not inspect partial p-values or stop according to significance.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import time

import numpy as np
import pandas as pd

from analysis.physical_window_readers import prepare, run_reader_network


def run_permutations(project, observed, output, planned=999, max_new=1, seed=20261112):
    project, observed, output = Path(project), Path(observed), Path(output)
    if output.resolve() == observed.resolve() or output.resolve().is_relative_to(observed.resolve()):
        raise ValueError('Usare una cartella separata dalla run osservata.')
    if planned < 1 or max_new is not None and max_new < 0:
        raise ValueError('Numero di permutazioni non valido.')
    data_path = observed / 'data_config.json'
    data = json.loads(data_path.read_text())
    helper = project / 'analysis/physical_window_readers.py'
    if hashlib.sha256(helper.read_bytes()).hexdigest() != data['module_sha256']:
        raise ValueError('Il modulo non coincide con quello della run osservata.')
    sources = ['eeg', 'noise']
    configs = {s: json.loads((observed/f'neural_{s}/config.json').read_text()) for s in sources}
    for s, cfg in configs.items():
        if cfg['source'] != s or cfg['data_sha256'] != hashlib.sha256(data_path.read_bytes()).hexdigest():
            raise ValueError('Configurazione originale incoerente.')
        if cfg['model_sha256'] != hashlib.sha256((project/'models/model_single_fixation.py').read_bytes()).hexdigest():
            raise ValueError('Sorgente EEGNet cambiato.')
    for key in ['seed','max_epochs','patience','inner_folds','batch','learning_rates','target','model_sha256']:
        if configs['eeg'][key] != configs['noise'][key]:
            raise ValueError('Le sorgenti hanno configurazioni diverse.')
    output.mkdir(parents=True,exist_ok=True)
    observed_profiles = pd.read_csv(observed/'reader_profiles.csv').sort_values('Subject').reset_index(drop=True)
    plan = dict(version=1,observed=str(observed.resolve()),planned=planned,seed=seed,sources=sources,
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),configs=configs,
                profile_sha256=hashlib.sha256((observed/'reader_profiles.csv').read_bytes()).hexdigest(),
                observed_prediction_sha256={s:hashlib.sha256((observed/f'neural_{s}/predictions_COMPLETE.csv').read_bytes()).hexdigest() for s in sources},
                observed_metrics_sha256={s:hashlib.sha256((observed/f'neural_{s}/metrics_COMPLETE.csv').read_bytes()).hexdigest() for s in sources},
                primary='EEG balanced accuracy at threshold 0.5',secondary='EEG AUC',
                family='4 tests: BA/AUC for EEG and noise, Holm correction',
                limitations=['Exploratory: does not correct the history of pipelines already explored.',
                             'Does not test EEG superiority to noise directly; each statistic is tested against WPM exchangeability.'])
    plan_path=output/'plan.json'
    if plan_path.is_file() and json.loads(plan_path.read_text())!=plan:
        raise ValueError('Piano cambiato: non mescolare permutazioni di piani diversi.')
    plan_path.write_text(json.dumps(plan,indent=2))
    mapping=np.array([np.random.default_rng(seed+i).permutation(len(observed_profiles)) for i in range(planned)])
    map_path=output/'permutation_indices.npy'
    if map_path.is_file():np.testing.assert_array_equal(np.load(map_path),mapping)
    else:np.save(map_path,mapping)
    pending=[i for i in range(planned) if not (output/f'perm_{i:04d}/done.json').is_file()]
    chosen=pending if max_new is None else pending[:max_new]
    if chosen:
        signals, profiles, current_data = prepare(project,output/'inputs',fs=data['fs'],length=data['length'],count=data['count'],seed=data['seed'])
        profiles=profiles.sort_values('Subject').reset_index(drop=True)
        if current_data!=data:raise ValueError('Dati/cache diversi dalla run osservata.')
        if profiles.Subject.tolist()!=observed_profiles.Subject.tolist():raise ValueError('Coorte cambiata.')
        np.testing.assert_allclose(profiles.reading_wpm,observed_profiles.reading_wpm,rtol=1e-12,atol=1e-12)
        for i in chosen:
            folder=output/f'perm_{i:04d}';folder.mkdir(exist_ok=True)
            (folder/'data_config.json').write_bytes(data_path.read_bytes())
            shuffled=profiles.copy()
            shuffled['reading_wpm']=profiles.reading_wpm.to_numpy()[mapping[i]]
            shuffled.to_csv(folder/'permuted_profiles.csv',index=False)
            print(f'PERMUTAZIONE {i+1}/{planned}: refit completo EEG e rumore',flush=True)
            started=time.monotonic();rows=[]
            for s in sources:
                cfg=configs[s]
                metrics=run_reader_network(signals[s],shuffled,folder/f'neural_{s}',source_name=s,
                                           seed=cfg['seed'],max_epochs=cfg['max_epochs'],patience=cfg['patience'])
                row=metrics.iloc[0]
                rows.append(dict(permutation=i,source=s,balanced_accuracy=float(row.balanced_accuracy),auc=float(row.auc)))
            pd.DataFrame(rows).to_csv(folder/'null_metrics.csv',index=False)
            (folder/'done.json').write_text(json.dumps(dict(permutation=i,elapsed_seconds=time.monotonic()-started,
                                                          completed_utc=datetime.now(timezone.utc).isoformat())))
    completed=[i for i in range(planned) if (output/f'perm_{i:04d}/done.json').is_file()]
    tables=[pd.read_csv(output/f'perm_{i:04d}/null_metrics.csv') for i in completed]
    null=pd.concat(tables,ignore_index=True) if tables else pd.DataFrame()
    null.to_csv(output/'null_PROGRESS.csv',index=False)
    print(f'Permutazioni complete: {len(completed)}/{planned}',flush=True)
    if len(completed)<planned:
        if completed:
            times=[json.loads((output/f'perm_{i:04d}/done.json').read_text())['elapsed_seconds'] for i in completed]
            print(f'Tempo per permutazione in questa sessione: mediana {np.median(times)/60:.1f} minuti. '
                  'È una stima preliminare; early stopping e riavvii cambiano il costo.',flush=True)
        print('Nessun p-value parziale calcolato. Riprendere con gli stessi parametri.',flush=True)
        return None
    results=[]
    for s in sources:
        observed_metrics=pd.read_csv(observed/f'neural_{s}/metrics_COMPLETE.csv').iloc[0]
        for metric in ['balanced_accuracy','auc']:
            value=float(observed_metrics[metric]);values=null.loc[null.source.eq(s),metric].to_numpy()
            assert len(values)==planned and np.isfinite(values).all()
            results.append(dict(source=s,metric=metric,observed=value,
                                permutation_p=(1+(values>=value-1e-12).sum())/(planned+1)))
    result=pd.DataFrame(results);order=np.argsort(result.permutation_p.to_numpy())
    adjusted=result.permutation_p.to_numpy()[order]*(len(result)-np.arange(len(result)))
    result.loc[order,'p_Holm_4']=np.minimum(1,np.maximum.accumulate(adjusted))
    result.to_csv(output/'permutation_results_COMPLETE.csv',index=False)
    print(result.to_string(index=False))
    return result
