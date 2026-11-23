"""Reader-level experiments with fixed physical windows; no temporal resampling.

Window count and length are fixed. Per-window predictions are averaged; no
inter-window delay or original duration is an EEG-model input. Original WPM
is used only to define/evaluate the reader target. Negative controls are not
a proof of complete freedom from duration, eye movements or other confounds.
"""
from pathlib import Path
import gc
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, resample, welch
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, accuracy_score, roc_auc_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def physical_windows(raw, fs=500, length=250, count=2, band=(1., 45.)):
    """One centered, disjoint physical window per equal-duration stratum."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or raw.shape[1] < length * count:
        raise ValueError('Segmento troppo corto per finestre disgiunte.')
    edges = np.linspace(0, raw.shape[1], count + 1, dtype=int)
    starts = [(int(a) + int(b) - length) // 2 for a, b in zip(edges[:-1], edges[1:])]
    assert all(b >= a + length for a, b in zip(starts[:-1], starts[1:]))
    windows = np.stack([raw[:, start:start + length] for start in starts])
    if not np.isfinite(windows).all():
        raise ValueError('Finestre non finite.')
    if ((windows.std(axis=-1)>0).sum(axis=1)<np.ceil(.8*raw.shape[0])).any():
        raise ValueError('Troppi canali piatti in una finestra selezionata.')
    # Same-length filtering after cutting prevents the synthetic signal's
    # recording length from affecting filter boundaries of the model input.
    sos = butter(4, band, btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, windows, axis=-1).astype('float32'), starts


def probe_features(x):
    """Duration diagnostics only, not feature selection on human EEG."""
    if x.ndim == 2:
        x = x[None]
    centered = x - x.mean(axis=-1, keepdims=True)
    variance = np.mean(centered**2, axis=-1)
    lag = np.mean(centered[..., :-1]*centered[..., 1:], axis=-1) / np.maximum(variance, 1e-12)
    crossings = np.mean((x[..., :-1] >= 0) != (x[..., 1:] >= 0), axis=-1)
    features = np.stack([x.mean(axis=-1), np.sqrt(variance), lag, crossings], axis=-1)
    return features.mean(axis=0).ravel()


def synthetic_gate(output, n=2000, seed=42):
    """Independent synthetic records: positive control vs fixed-window probe.

    A diagnostic gate, not a significance test on the 12 real readers.
    Its seed/configuration are fixed; do not choose a favorable seed.
    """
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    durations = rng.uniform(1.1, 20., n)
    features = {'old_resampling': [], 'physical_windows': []}
    sos = butter(4, [1, 45], btype='bandpass', fs=500, output='sos')
    for i, duration in enumerate(durations):
        raw = rng.standard_normal((8, int(round(duration*500))+1)).astype('float32')
        old = resample(sosfiltfilt(sos, raw, axis=-1), 4096, axis=-1)
        fixed, _ = physical_windows(raw)
        features['old_resampling'].append(probe_features(old))
        features['physical_windows'].append(probe_features(fixed))
        if (i+1) % 500 == 0:
            print(f'Controllo sintetico: {i+1}/{n}', flush=True)
    y = (durations < 10.).astype(int)
    train, test = train_test_split(np.arange(n), test_size=.5, random_state=seed, stratify=y)
    rows = []
    for name, values in features.items():
        x = np.asarray(values)
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight='balanced', max_iter=2000))
        regressor = make_pipeline(StandardScaler(), Ridge(alpha=1))
        classifier.fit(x[train], y[train]); regressor.fit(x[train], np.log(durations[train]))
        rows.append(dict(representation=name,
                         balanced_accuracy=balanced_accuracy_score(y[test], classifier.predict(x[test])),
                         auc=roc_auc_score(y[test], classifier.predict_proba(x[test])[:, 1]),
                         r2_log_duration=r2_score(np.log(durations[test]), regressor.predict(x[test]))))
    result = pd.DataFrame(rows)
    result.to_csv(output / 'synthetic_gate.csv', index=False)
    result_path = output / 'synthetic_config.json'
    result_path.write_text(json.dumps(dict(n=n, seed=seed, fs=500, channels=8, length=250, windows=2,
                                          band=[1,45], old_points=4096, test_size=.5), indent=2))
    print(result.to_string(index=False))
    old = result.set_index('representation').loc['old_resampling']
    if old.auc < .8 or old.r2_log_duration < .5:
        raise ValueError('Il controllo positivo non rileva la scorciatoia nota: il gate non è informativo.')
    fixed = result.set_index('representation').loc['physical_windows']
    if abs(fixed.auc-.5) > .07 or abs(fixed.balanced_accuracy-.5) > .07 or fixed.r2_log_duration > .05:
        raise ValueError('Il probe segnala un possibile indizio di durata: fermarsi e indagare, non cambiare seed.')
    print('Nessun forte indizio rilevato da questi probe sintetici; non è una garanzia universale.')
    return result


def prepare(project, output, fs=500, length=250, count=2, seed=42):
    project, output = Path(project), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report=json.loads((project/'runs/reading_speed_NR/report.json').read_text())
    if (report.get('task')!='NR' or report.get('speed_source')!='elapsed'
            or report['extraction']['sampling_rate']!=fs or report['extraction']['channels']!=105):
        raise ValueError('Questo esperimento richiede ZuCo 1 NR, 105 canali, tempi frase e fs verificata a 500 Hz.')
    matched = pd.read_csv(project/'runs/reading_speed_NR/matched_sentences.csv')
    original = pd.read_csv(project/'runs/reading_speed_NR/sentences.csv')
    rows = original.merge(matched[['Subject','sentence_key']], on=['Subject','sentence_key'], validate='one_to_one')
    subjects = sorted(rows.Subject.unique())
    if len(subjects) < 8 or not rows.groupby('sentence_key').word_count.nunique().eq(1).all():
        raise ValueError('Coorte/testi non coerenti.')
    cache = project/'runs/cache_physical_windows_NR_v1'; cache.mkdir(parents=True, exist_ok=True)
    data, identities, metadata, qc = {}, [], {}, []
    for subject in subjects:
        path = project/'task2 - NR/Matlab files'/f'results{subject}_NR.mat'
        selected = rows[rows.Subject.eq(subject)].sort_values('sentence_key')
        identity = dict(version=1, path=str(path.resolve()), size=path.stat().st_size,
                        mtime=path.stat().st_mtime_ns, fs=fs, length=length, count=count,
                        band=[1,45], seed=seed, csv_sha256=hashlib.sha256(selected.to_json(orient='records').encode()).hexdigest())
        info_path, array_path = cache/f'{subject}.json', cache/f'{subject}.npz'
        info = json.loads(info_path.read_text()) if info_path.is_file() else None
        if not (info and info['identity']==identity and array_path.is_file()):
            print(subject, ': estrazione finestre fisiche...', flush=True)
            mat = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=['sentenceData'])
            items = np.atleast_1d(mat['sentenceData']).ravel()
            real, noise, records, rejected = [], [], [], []
            for row in selected.itertuples():
                item = items[int(row.sentence_idx)]
                text = ' '.join(str(item.content).split())
                if hashlib.sha256(text.encode()).hexdigest()!=row.sentence_key:
                    raise ValueError('Testo/indice diverso dal CSV.')
                raw = np.asarray(item.rawData)
                if (raw.ndim!=2 or raw.shape[0]!=105 or raw.shape[1]<length*count
                        or np.iscomplexobj(raw) or not np.issubdtype(raw.dtype,np.number)
                        or not np.isfinite(raw).all()):
                    rejected.append(int(row.sentence_idx)); continue
                active = raw.std(axis=1)>0
                if active.sum()<84:
                    rejected.append(int(row.sentence_idx)); continue
                duration = (raw.shape[1]-1)/fs
                words = sum(isinstance(getattr(w,'content',None),str) and bool(w.content.strip())
                            for w in np.atleast_1d(item.word).ravel())
                if words!=row.word_count or not np.isclose(duration*1000,row.elapsed_time_ms):
                    raise ValueError('Conteggio parole/durata diverso dal CSV.')
                try:
                    windows, starts = physical_windows(raw,fs,length,count)
                except ValueError:
                    rejected.append(int(row.sentence_idx)); continue
                stable_seed = int(hashlib.sha256(f'{subject}|{row.sentence_key}|{seed}'.encode()).hexdigest()[:16],16)
                synthetic = np.random.default_rng(stable_seed).standard_normal(raw.shape).astype('float32')
                synthetic[~active]=0
                controls, _ = physical_windows(synthetic,fs,length,count)
                real.append(windows); noise.append(controls)
                records.append(dict(Subject=subject,sentence_key=row.sentence_key,sentence_idx=int(row.sentence_idx),
                                    word_count=words,duration_s=duration,starts=starts))
            if not records:
                raise ValueError(f'{subject}: nessuna finestra valida.')
            temporary=cache/f'{subject}.partial.npz'
            np.savez_compressed(temporary,eeg=np.stack(real),noise=np.stack(noise))
            temporary.replace(array_path)
            info=dict(identity=identity,rows=records,rejected=rejected)
            info_path.write_text(json.dumps(info,indent=2))
            del mat,items,raw,synthetic,real,noise
            gc.collect()
        with np.load(array_path,allow_pickle=False) as saved:
            data[subject]={name:saved[name] for name in ['eeg','noise']}
        metadata[subject]=pd.DataFrame(info['rows']);identities.append(identity)
        qc.append(dict(Subject=subject,valid_texts=len(info['rows']),rejected=len(info['rejected'])))
        print(subject, data[subject]['eeg'].shape, flush=True)
    keys=sorted(set.intersection(*(set(metadata[s].sentence_key) for s in subjects)))
    if len(keys)<20:raise ValueError('Meno di 20 testi comuni.')
    signals={'eeg':{},'noise':{}};profiles=[];manifest=[]
    for subject in subjects:
        meta=metadata[subject];pos=meta.set_index('sentence_key',drop=False).loc[keys]
        index=dict(zip(meta.sentence_key,range(len(meta))));indices=[index[k] for k in keys]
        for source in signals:
            x=data[subject][source][indices]
            assert x.shape==(len(keys),count,105,length) and np.isfinite(x).all()
            signals[source][subject]=x.reshape(-1,105,length)
        profiles.append(dict(Subject=subject,reading_wpm=60*pos.word_count.sum()/pos.duration_s.sum(),n_sentences=len(keys)))
        manifest.append(pos)
    config=dict(version='physical_windows_v1',fs=fs,length=length,count=count,seed=seed,band=[1,45],
                common_keys=keys,identities=identities,
                target='reader WPM over common texts; fast >= training-reader median',
                module_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    cfg=output/'data_config.json'
    if cfg.is_file() and json.loads(cfg.read_text())!=config:
        raise ValueError('Dati/configurazione cambiati: scegliere una nuova OUTPUT.')
    cfg.write_text(json.dumps(config,indent=2));pd.concat(manifest).to_csv(output/'manifest.csv',index=False)
    pd.DataFrame(qc).to_csv(output/'quality.csv',index=False)
    profiles=pd.DataFrame(profiles);profiles.to_csv(output/'reader_profiles.csv',index=False)
    return signals,profiles,config


def band_profiles(signals, profiles, fs=500):
    result=[]
    for source,people in signals.items():
        for subject,x in people.items():
            f,p=welch(x,fs=fs,nperseg=x.shape[-1],axis=-1,detrend='constant')
            total=p[..., (f>=1)&(f<=45)].sum(axis=-1)
            valid=total>np.finfo(float).tiny
            row=dict(source=source,Subject=subject)
            for name,low,high in [('theta',4,8),('alpha',8,13),('beta',13,30)]:
                numerator=p[..., (f>=low)&(f<high)].sum(axis=-1)
                ratio=np.divide(numerator,total,out=np.full_like(total,np.nan),where=valid)
                row[name]=float(np.nanmean(ratio,axis=1).mean())
            if not np.isfinite([row[k] for k in ['theta','alpha','beta']]).all():raise ValueError('Bande non valide.')
            result.append(row)
    return pd.DataFrame(result).merge(profiles,on='Subject',validate='many_to_one')


def correlations(features, output, permutations=9999, seed=42):
    rng=np.random.default_rng(seed);rows=[]
    for source,g in features.groupby('source',sort=False):
        y=g.reading_wpm.to_numpy();perms=np.array([rng.permutation(y) for _ in range(permutations)])
        ry=rankdata(perms,axis=1);ry-=ry.mean(axis=1,keepdims=True)
        for band in ['theta','alpha','beta']:
            x=g[band].to_numpy();rx=rankdata(x);rx-=rx.mean()
            denominator=np.linalg.norm(ry,axis=1)*np.linalg.norm(rx)
            if np.linalg.norm(rx)==0:raise ValueError('Feature costante.')
            observed=float(spearmanr(x,y).statistic)
            null=(ry@rx)/denominator
            bootstrap=rng.integers(0,len(y),size=(2000,len(y)))
            bx=rankdata(x[bootstrap],axis=1);by=rankdata(y[bootstrap],axis=1)
            bx-=bx.mean(axis=1,keepdims=True);by-=by.mean(axis=1,keepdims=True)
            norm=np.linalg.norm(bx,axis=1)*np.linalg.norm(by,axis=1)
            boot=np.divide((bx*by).sum(axis=1),norm,out=np.full(len(norm),np.nan),where=norm>0)
            low,high=np.quantile(boot[np.isfinite(boot)],[.025,.975])
            rows.append(dict(source=source,band=band,rho=observed,
                             p_permutation=(1+(np.abs(null)>=abs(observed)-1e-12).sum())/(permutations+1),
                             CI95_low_marginal=low,CI95_high_marginal=high))
    result=pd.DataFrame(rows);order=np.argsort(result.p_permutation.to_numpy())
    q=result.p_permutation.to_numpy()[order]*len(result)/np.arange(1,len(result)+1)
    result.loc[order,'q_FDR_6']=np.minimum(1,np.minimum.accumulate(q[::-1])[::-1])
    result.to_csv(Path(output)/'band_correlations.csv',index=False)
    return result


def classical_loso(features, output, permutations=999, seed=42):
    predictions=[];metrics=[]
    for source,g in features.groupby('source',sort=False):
        g=g.sort_values('Subject').reset_index(drop=True)
        x=g[['theta','alpha','beta']].to_numpy();wpm=g.reading_wpm.to_numpy()
        for test in range(len(g)):
            train=np.arange(len(g))!=test;cutoff=float(np.median(wpm[train]));labels=(wpm[train]>=cutoff).astype(int)
            classifier=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=2000))
            regressor=make_pipeline(StandardScaler(),Ridge(alpha=1))
            classifier.fit(x[train],labels);regressor.fit(x[train],np.log(wpm[train]))
            probability=float(classifier.predict_proba(x[[test]])[0,1])
            predictions.append(dict(source=source,Subject=g.Subject.iloc[test],wpm=wpm[test],threshold=cutoff,
                                    y_true=int(wpm[test]>=cutoff),pred_prob=probability,pred_label=int(probability>=.5),
                                    baseline_label=int(labels.mean()>=.5),pred_wpm=float(np.exp(regressor.predict(x[[test]])[0])),
                                    baseline_wpm=float(np.median(wpm[train]))))
    predictions=pd.DataFrame(predictions)
    for source,g in predictions.groupby('source',sort=False):
        metrics.append(dict(source=source,n_subjects=len(g),balanced_accuracy=balanced_accuracy_score(g.y_true,g.pred_label),
                            auc=roc_auc_score(g.y_true,g.pred_prob),baseline_BA=balanced_accuracy_score(g.y_true,g.baseline_label),
                            mae_wpm=mean_absolute_error(g.wpm,g.pred_wpm),baseline_mae_wpm=mean_absolute_error(g.wpm,g.baseline_wpm),
                            r2=r2_score(g.wpm,g.pred_wpm),rho_observed_predicted=spearmanr(g.wpm,g.pred_wpm).statistic))
    predictions.to_csv(Path(output)/'classical_predictions.csv',index=False)
    result=pd.DataFrame(metrics)
    if permutations:
        sources=result.source.tolist()
        aligned=[features[features.source.eq(s)].sort_values('Subject') for s in sources]
        reference=aligned[0].reading_wpm.to_numpy()
        for g in aligned[1:]:
            np.testing.assert_allclose(g.reading_wpm,reference)
        rng=np.random.default_rng(seed);null=np.empty((permutations,len(sources)))
        for repetition in range(permutations):
            shuffled=rng.permutation(reference)
            for column,g in enumerate(aligned):
                x=g[['theta','alpha','beta']].to_numpy();truth=[];predicted=[]
                for test in range(len(g)):
                    train=np.arange(len(g))!=test;cutoff=np.median(shuffled[train])
                    classifier=make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=2000))
                    classifier.fit(x[train],(shuffled[train]>=cutoff).astype(int))
                    truth.append(int(shuffled[test]>=cutoff));predicted.append(int(classifier.predict(x[[test]])[0]))
                null[repetition,column]=balanced_accuracy_score(truth,predicted)
            if (repetition+1)%100==0:print(f'Permutazioni classificatori semplici: {repetition+1}/{permutations}',flush=True)
        for column in range(len(sources)):
            observed=result.iloc[column].balanced_accuracy
            result.loc[column,'permutation_p_BA']=(1+(null[:,column]>=observed-1e-12).sum())/(permutations+1)
            result.loc[column,'p_max_two_sources_BA']=(1+(null.max(axis=1)>=observed-1e-12).sum())/(permutations+1)
        pd.DataFrame(null,columns=sources).to_csv(Path(output)/'classical_permutation_null.csv',index=False)
    result.to_csv(Path(output)/'classical_metrics.csv',index=False)
    return result


def _recover(run, output, namespace):
    import numpy as np
    import pandas as pd
    import torch
    files = {'prediction_rows': 'predictions_PROGRESS.csv', 'selection_rows': 'inner_selection.csv', 'curve_rows': 'inner_curves.csv', 'refit_rows': 'refit_curves.csv'}
    tables = {}
    for key, filename in files.items():
        path = run / filename
        if not path.is_file():
            raise FileNotFoundError(f'Manca {path}. Conservare la run originale e controllare il percorso.')
        tables[key] = pd.read_csv(path)
    pred = tables['prediction_rows']
    if pred.duplicated(['model', 'Subject']).any():
        raise ValueError('Predizioni duplicate nella run da recuperare.')
    profiles = namespace['reader_profiles'].set_index('Subject').reading_wpm
    names = set(profiles.index)
    allowed = set(namespace['MODEL_NAMES'])
    if not set(pred.model).issubset(allowed):
        raise ValueError('I modelli salvati non appartengono alla configurazione del notebook.')
    done = set()
    for row in pred.itertuples():
        key = (row.model, str(row.Subject))
        training = names - {row.Subject}
        checkpoint = run / f'{row.model}_heldout_{row.Subject}.pt'
        selection = tables['selection_rows']
        selected = selection[(selection.model == row.model) & (selection.heldout == row.Subject)]
        curves = tables['curve_rows']
        selected_curves = curves[(curves.model == row.model) & (curves.heldout == row.Subject)]
        refits = tables['refit_rows']
        selected_refits = refits[(refits.model == row.model) & (refits.heldout == row.Subject)]
        expected = namespace['INNER_FOLDS'] * len(namespace['LEARNING_RATES'])
        if not checkpoint.is_file() or len(selected) != expected or selected.duplicated(['lr', 'inner_fold']).any() or (selected_curves.groupby(['lr', 'inner_fold']).ngroups != expected) or (len(selected_refits) != row.epochs_selected):
            print(f'Fold incompleto, verra ripetuto: {key}', flush=True)
            continue
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if set(row.train_subjects.split(';')) != training or set(state['training_subjects']) != training or row.Subject not in names or (not np.isclose(row.reading_wpm, profiles[row.Subject], rtol=1e-10)) or (not np.isclose(row.threshold_wpm, profiles.loc[sorted(training)].median())) or (not np.isclose(state['threshold_wpm'], row.threshold_wpm)) or (not np.isclose(state['selected']['lr'], row.learning_rate_selected)) or (state['selected']['epochs'] != row.epochs_selected) or (state['model_options'] != namespace['MODEL_OPTIONS'].get(row.model, {})):
            raise ValueError(f'Provenienza/configurazione incompatibile per {key}.')
        for s in selected.itertuples():
            fit, val = (set(s.training_subjects.split(';')), set(s.validation_subjects.split(';')))
            if fit & val or fit | val != training:
                raise ValueError(f'Split incompatibili per {key}.')
        mean, std = namespace['fit_channel_scaler'](namespace['signals'], sorted(training))
        np.testing.assert_allclose(state['mean'].numpy(), mean, rtol=1e-05, atol=1e-06)
        np.testing.assert_allclose(state['std'].numpy(), std, rtol=1e-05, atol=1e-06)
        model = namespace['build_existing_model'](row.model, state['channels'], state['samples'], namespace['MODEL_OPTIONS'].get(row.model, {}), namespace['graph_context'])
        model.load_state_dict(state['state_dict'], strict=True)
        shutil.copy2(checkpoint, output / checkpoint.name) if checkpoint.resolve() != (output / checkpoint.name).resolve() else None
        done.add(key)
        del state, model
    recovered = {}
    for key, table in tables.items():
        subject_col = 'Subject' if key == 'prediction_rows' else 'heldout'
        mask = [(str(m), str(s)) in done for m, s in zip(table.model, table[subject_col])]
        table = table.loc[mask].copy()
        table.to_csv(output / files[key], index=False)
        recovered[key] = table.to_dict('records')
    print(f'Recuperati {len(done)} fold esterni; gli altri saranno eseguiti.', flush=True)
    return (done, recovered)

def run_reader_network(signals, reader_profiles, output, source_name, seed=42, max_epochs=100, patience=15):
    """Same existing EEGNet, nested reader-level validation, average fixed windows.

    Fixed count of windows per common text makes this an equal-text/reader
    average, not weighting longer readings by their number of samples.
    """
    import shutil
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import StratifiedKFold
    from run_waveform_readers import fit_channel_scaler, build_existing_model, NonSingletonBatches, classification_metrics
    OUTPUT=Path(output); OUTPUT.mkdir(parents=True,exist_ok=True)
    MODEL_NAMES=['EEGNet'];MODEL_OPTIONS={};graph_context=None
    SEED=seed;MAX_EPOCHS=max_epochs;PATIENCE=patience;MIN_DELTA=.0001
    INNER_FOLDS=3;BATCH_SIZE=16;LEARNING_RATES=[.001,.0003]
    DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    reader_profiles=reader_profiles.sort_values('Subject').reset_index(drop=True)
    if set(signals)!=set(reader_profiles.Subject) or len({v.shape for v in signals.values()})!=1:
        raise ValueError('Servono le stesse finestre per tutte le persone.')
    parent_cfg=OUTPUT.parent/'data_config.json'
    if not parent_cfg.is_file():raise FileNotFoundError('Manca data_config.json del nuovo esperimento.')
    from run_waveform_readers import __file__ as runner_file
    model_file=Path(runner_file).parent/'models/model_single_fixation.py'
    cfg=dict(source=source_name,seed=SEED,max_epochs=MAX_EPOCHS,patience=PATIENCE,
             inner_folds=3,batch=16,learning_rates=LEARNING_RATES,target='reader',
             model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
             data_sha256=hashlib.sha256(parent_cfg.read_bytes()).hexdigest())
    cfg_path=OUTPUT/'config.json'
    if cfg_path.is_file() and json.loads(cfg_path.read_text())!=cfg:
        raise ValueError('Configurazione NN diversa: nuova OUTPUT necessaria.')
    cfg_path.write_text(json.dumps(cfg,indent=2))
    def make_training(name, train_ids, learning_rate, seed):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        reference = reader_profiles.set_index('Subject').reading_wpm
        cutoff = float(reference.loc[train_ids].median())
        labels = (reference.loc[train_ids].to_numpy() >= cutoff).astype(int)
        if len(np.unique(labels)) != 2:
            raise ValueError('Training con una sola classe.')
        mean, std = fit_channel_scaler(signals, train_ids)
        x = np.concatenate([(signals[s] - mean) / std for s in train_ids]).astype('float32')
        y = np.concatenate([np.full(len(signals[s]), label, dtype=np.int64) for s, label in zip(train_ids, labels)])
        loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_sampler=NonSingletonBatches(len(y), BATCH_SIZE, torch.Generator().manual_seed(seed)))
        channels, samples = x.shape[1:]
        model = build_existing_model(name, channels, samples, MODEL_OPTIONS.get(name, {}), graph_context).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        counts = np.bincount(y, minlength=2)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(len(y) / (2 * counts), dtype=torch.float32, device=DEVICE))
        return (model, optimizer, criterion, loader, mean, std, cutoff)

    def train_one_epoch(model, optimizer, criterion, loader):
        model.train()
        total_loss, count = (0.0, 0)
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x.to(DEVICE))
            loss = criterion(logits, y.to(DEVICE))
            if not torch.isfinite(loss):
                raise ValueError('Loss non finita.')
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(y)
            count += len(y)
        return total_loss / count

    def predict_people(model, mean, std, ids):
        model.eval()
        scores = []
        with torch.no_grad():
            for subject in ids:
                x = torch.from_numpy(((signals[subject] - mean) / std).astype('float32'))
                probabilities = []
                for start in range(0, len(x), BATCH_SIZE):
                    logits, _ = model(x[start:start + BATCH_SIZE].to(DEVICE))
                    probabilities.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
                scores.append(float(np.mean(probabilities)))
        scores = np.asarray(scores)
        if not np.isfinite(scores).all():
            raise ValueError('Punteggi non finiti.')
        return scores

    def choose_epochs(name, train_ids, validation_ids, learning_rate, seed):
        assert set(train_ids).isdisjoint(validation_ids)
        model, optimizer, criterion, loader, mean, std, cutoff = make_training(name, train_ids, learning_rate, seed)
        truth = (reader_profiles.set_index('Subject').loc[validation_ids, 'reading_wpm'].to_numpy() >= cutoff).astype(int)
        best_loss, best_epoch, wait, curve = (np.inf, 0, 0, [])
        for epoch in range(1, MAX_EPOCHS + 1):
            training_loss = train_one_epoch(model, optimizer, criterion, loader)
            scores = np.clip(predict_people(model, mean, std, validation_ids), 1e-07, 1 - 1e-07)
            validation_loss = float(-(truth * np.log(scores) + (1 - truth) * np.log1p(-scores)).mean())
            curve.append({'epoch': epoch, 'training_loss': training_loss, 'validation_subject_loss': validation_loss})
            if validation_loss < best_loss - MIN_DELTA:
                best_loss, best_epoch, wait = (validation_loss, epoch, 0)
            else:
                wait += 1
            if epoch % 10 == 0:
                print(f'    epoca {epoch}: train={training_loss:.4f}, validation={validation_loss:.4f}', flush=True)
            if wait >= PATIENCE:
                break
        del model, optimizer, loader
        gc.collect()
        if DEVICE.type == 'cuda':
            torch.cuda.empty_cache()
        return (best_epoch, best_loss, curve)

    namespace=dict(globals());namespace.update(locals())
    files=['predictions_PROGRESS.csv','inner_selection.csv','inner_curves.csv','refit_curves.csv']
    if all((OUTPUT/f).is_file() for f in files):
        RESUME_DONE,RESUME_ROWS=_recover(OUTPUT,OUTPUT,namespace)
    else:
        RESUME_DONE=set();RESUME_ROWS={k:[] for k in ['prediction_rows','selection_rows','curve_rows','refit_rows']}
    # CELLA 5 — LOSO esterna + scelta interna di learning rate ed epoche
    names = reader_profiles.Subject.to_numpy()
    speed_by_subject = reader_profiles.set_index('Subject').reading_wpm
    prediction_rows, selection_rows, curve_rows, refit_rows = (RESUME_ROWS[k] for k in ['prediction_rows','selection_rows','curve_rows','refit_rows'])
    (OUTPUT / 'status.json').write_text(json.dumps({'state': 'running'}))
    try:
        for name in MODEL_NAMES:
            for outer_index, test_subject in enumerate(names):
                if (name, str(test_subject)) in RESUME_DONE:
                    print(f'GIA SALVATO: {name} / {test_subject}', flush=True)
                    continue
                outer_ids = names[names != test_subject]
                split_labels = (speed_by_subject.loc[outer_ids] >= speed_by_subject.loc[outer_ids].median()).astype(int)
                if split_labels.value_counts().min() < INNER_FOLDS:
                    raise ValueError('Troppi pochi soggetti per tre split interni stratificati.')
                splitter = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED)
                splits = list(splitter.split(outer_ids, split_labels))
                candidates = []
                print(f'\n{name}: TEST ESTERNO {test_subject}', flush=True)
                for lr in LEARNING_RATES:
                    fold_losses, fold_sizes, fold_epochs = [], [], []
                    for inner_index, (train_index, val_index) in enumerate(splits):
                        train_ids, val_ids = outer_ids[train_index].tolist(), outer_ids[val_index].tolist()
                        assert test_subject not in train_ids + val_ids
                        print(f'  lr={lr}, split interno {inner_index + 1}', flush=True)
                        epoch, val_loss, curve = choose_epochs(name, train_ids, val_ids, lr,
                            SEED + 100 * outer_index + inner_index)
                        fold_losses.append(val_loss); fold_sizes.append(len(val_ids)); fold_epochs.append(epoch)
                        selection_rows.append({'model': name, 'heldout': test_subject, 'lr': lr,
                            'inner_fold': inner_index, 'best_epoch': epoch, 'best_validation_loss': val_loss,
                            'training_subjects': ';'.join(train_ids), 'validation_subjects': ';'.join(val_ids)})
                        curve_rows.extend({'model': name, 'heldout': test_subject, 'lr': lr,
                            'inner_fold': inner_index, **row} for row in curve)
                    candidates.append({'lr': lr, 'validation_loss': float(np.average(fold_losses, weights=fold_sizes)),
                                       'epochs': int(np.median(fold_epochs))})
                selected = min(candidates, key=lambda row: row['validation_loss'])
                print('  Refit su tutti gli 11 training con:', selected, flush=True)
                model, optimizer, criterion, loader, mean, std, cutoff = make_training(
                    name, outer_ids.tolist(), selected['lr'], SEED + 100 * outer_index + 99)
                for epoch in range(1, selected['epochs'] + 1):
                    loss = train_one_epoch(model, optimizer, criterion, loader)
                    refit_rows.append({'model': name, 'heldout': test_subject, 'epoch': epoch, 'training_loss': loss})
                # Prima e unica valutazione del test esterno, dopo tutte le scelte.
                score = float(predict_people(model, mean, std, [test_subject])[0])
                prediction_rows.append({'model': name, 'Subject': test_subject,
                    'reading_wpm': float(speed_by_subject.loc[test_subject]), 'threshold_wpm': cutoff,
                    'y_true': int(speed_by_subject.loc[test_subject] >= cutoff),
                    'pred_prob': score, 'pred_label': int(score >= .5),
                    'baseline_label': int((speed_by_subject.loc[outer_ids] >= cutoff).mean() >= .5),
                    'learning_rate_selected': selected['lr'], 'epochs_selected': selected['epochs'],
                    'train_subjects': ';'.join(outer_ids)})
                torch.save({'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    'model_name': name, 'model_options': MODEL_OPTIONS.get(name, {}),
                    'channels': mean.shape[1], 'samples': signals[test_subject].shape[-1],
                    'mean': torch.from_numpy(mean), 'std': torch.from_numpy(std), 'graph_context': graph_context,
                    'threshold_wpm': cutoff, 'training_subjects': outer_ids.tolist(), 'selected': selected},
                    OUTPUT / f'{name}_heldout_{test_subject}.pt')
                pd.DataFrame(prediction_rows).to_csv(OUTPUT / 'predictions_PROGRESS.csv', index=False)
                pd.DataFrame(selection_rows).to_csv(OUTPUT / 'inner_selection.csv', index=False)
                pd.DataFrame(curve_rows).to_csv(OUTPUT / 'inner_curves.csv', index=False)
                pd.DataFrame(refit_rows).to_csv(OUTPUT / 'refit_curves.csv', index=False)
                del model, optimizer, loader
                gc.collect()
                if DEVICE.type == 'cuda':
                    torch.cuda.empty_cache()
        (OUTPUT / 'status.json').write_text(json.dumps({'state': 'complete'}))
    except BaseException:
        pd.DataFrame(curve_rows).to_csv(OUTPUT / 'inner_curves_PROGRESS.csv', index=False)
        (OUTPUT / 'status.json').write_text(json.dumps({'state': 'incomplete'}))
        raise


    predictions=pd.DataFrame(prediction_rows)
    assert len(predictions)==len(reader_profiles) and predictions.Subject.is_unique
    summary=classification_metrics(predictions)
    summary['confusion_matrix']=json.dumps(summary['confusion_matrix'])
    result=pd.DataFrame([dict(source=source_name,**summary)])
    predictions.to_csv(OUTPUT/'predictions_COMPLETE.csv',index=False)
    result.to_csv(OUTPUT/'metrics_COMPLETE.csv',index=False)
    return result
