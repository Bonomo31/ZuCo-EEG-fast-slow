#!/usr/bin/env python3
"""ZuCo 2.0: whole-reading LOSO replication of the ZuCo 1 window engine.

No time warping. Every sample covered by physical 250-sample windows.
Average probabilities equally per sentence then reader. Duration is not an
explicit input; variable-count averaging can retain indirect duration cues.
Requires the existing project models and verified Preprocessed EEG metadata.
Hyperparameters frozen from ZuCo 1 inner selections, never ZuCo 2 test scores.
"""
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import argparse
import gc
import hashlib
import json
import math
import re
import shutil
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def iter_sentences(path):
    """Read sentenceData in classic or HDF5 MATLAB; HDF5 reads one trial at a time."""
    import h5py
    if not h5py.is_hdf5(path):
        from scipy.io import loadmat
        data = loadmat(path, squeeze_me=True, struct_as_record=False,
                       variable_names=['sentenceData'])['sentenceData']
        for index, item in enumerate(np.atleast_1d(data).ravel()):
            text = getattr(item, 'content', '')
            words = sum(isinstance(getattr(w, 'content', None), str)
                        and bool(w.content.strip())
                        for w in np.atleast_1d(getattr(item, 'word', [])).ravel())
            yield index, text, np.asarray(getattr(item, 'rawData', None)), words
        return
    with h5py.File(path, 'r') as f:
        def read(obj):
            if isinstance(obj, h5py.Reference):
                return read(f[obj]) if obj else None
            if isinstance(obj, h5py.Group):
                return obj
            if obj.attrs.get('MATLAB_empty', 0):
                return None
            cls = obj.attrs.get('MATLAB_class', b'')
            if cls in (b'char', 'char'):
                return np.asarray(obj, dtype='<u2').ravel(order='F').tobytes().decode('utf-16-le').rstrip('\x00')
            a = np.asarray(obj)
            if h5py.check_dtype(ref=a.dtype) is not None:
                values = [read(r) for r in a.ravel(order='F')]
                return values[0] if len(values) == 1 else values
            return a.T

        def count_words(obj):
            if isinstance(obj, h5py.Group):
                if 'content' not in obj:
                    return 0
                values = read(obj['content'])
                values = values if isinstance(values, list) else [values]
                return sum(isinstance(v, str) and bool(v.strip()) for v in values)
            if isinstance(obj, list):
                return sum(count_words(v) for v in obj)
            return 0

        data = f['sentenceData']
        if isinstance(data, h5py.Group):
            for i in range(data['content'].size):
                def field(name):
                    node = data[name]
                    if h5py.check_dtype(ref=node.dtype) is None:
                        raise ValueError(f'Campo HDF5 non a riferimenti: {name}')
                    return read(np.asarray(node).ravel(order='F')[i])
                yield i, field('content'), np.asarray(field('rawData')), count_words(field('word'))
        else:
            for i, ref in enumerate(np.asarray(data).ravel(order='F')):
                obj = f[ref]
                yield i, read(obj['content']), np.asarray(read(obj['rawData'])), count_words(read(obj['word']))


def task_folder(root, task):
    prefix = 'task1' if task == 'NR' else 'task2'
    folders = [p.parent for p in root.glob(prefix+'*/Matlab files')]
    if len(folders) != 1:
        raise ValueError(f'Cartella MATLAB {task} non univoca: {folders}')
    return folders[0]


def audit_metadata(folder, subjects):
    from analysis.zuco_three_tasks import metadata
    labels, rows, covered = None, [], set()
    paths = sorted((folder/'Preprocessed').rglob('*_EEG.mat'))
    # Resolve aliases so an original plus a symlink is checked only once.
    for path in dict.fromkeys(p.resolve() for p in paths):
        fs, current = metadata(path)
        if fs != 500 or len(current) != 105 or len(set(current)) != 105 or not all(current):
            raise ValueError(f'Attesi 500 Hz e 105 canali univoci: {path}')
        if labels is not None and labels != current:
            raise ValueError(f'Ordine canali diverso: {path}')
        labels = current
        for subject in subjects:
            if subject in path.parts or re.search('_'+re.escape(subject)+'_', path.name):
                covered.add(subject)
        rows.append(dict(file=str(path), fs=fs, labels=current,
                         size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns))
    if set(subjects)-covered:
        raise ValueError(f'Preprocessed/metadati mancanti per: {sorted(set(subjects)-covered)}')
    return labels, rows


def valid_trial(text, raw, words):
    return (isinstance(text, str) and bool(text.strip()) and words > 0
            and raw.ndim == 2 and raw.shape[0] == 105 and raw.shape[1] >= 500
            and np.issubdtype(raw.dtype, np.number) and not np.iscomplexobj(raw)
            and np.isfinite(raw).all() and (raw.std(axis=1) > 0).sum() >= 84)


def prepare(root, task, output, sources, max_cache_gb):
    from scipy.signal import butter, sosfiltfilt
    folder = task_folder(root, task)
    files = sorted((folder/'Matlab files').glob(f'results*_{task}.mat'))
    names = {re.fullmatch(rf'results(.+)_{task}\.mat', p.name).group(1): p for p in files}
    if len(names) < 8:
        raise ValueError('Servono almeno 8 partecipanti: verificare download completo.')
    labels, metadata = audit_metadata(folder, names)
    identities = {s: dict(file=str(p.resolve()), sha256=sha(p)) for s, p in names.items()}
    binding = dict(task=task, identities=identities, metadata=metadata, sources=sources,
                   script_sha256=sha(Path(__file__)), fs=500, samples=250,
                   band=[1,45], seed=42, duplicate_policy='exclude_all_occurrences')
    output.mkdir(parents=True, exist_ok=True)
    bound = output/'input_binding.json'
    if bound.exists() and json.loads(bound.read_text()) != binding:
        raise ValueError('Input/codice cambiati: usare una nuova --output, non modificare gli hash.')
    json_write(bound, binding)
    manifest_path = output/'manifest.csv'
    if manifest_path.exists():
        provenance = json.loads((output/'manifest_COMPLETE.json').read_text())
        if sha(manifest_path) != provenance['sha256']:
            raise ValueError('Manifest modificato.')
        manifest = pd.read_csv(manifest_path)
    else:
        all_rows, qc = [], []
        for subject, path in names.items():
            print('Scansione MATLAB:', task, subject, flush=True)
            rows, seen = [], Counter()
            for index, text, raw, words in iter_sentences(path):
                if isinstance(text, str) and text.strip():
                    key = hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
                    seen[key] += 1
                    if valid_trial(text, raw, words):
                        rows.append(dict(Subject=subject, sentence_idx=index, sentence_key=key,
                            word_count=words, samples=raw.shape[1], duration_s=(raw.shape[1]-1)/500))
            kept = [r for r in rows if seen[r['sentence_key']] == 1]
            qc.append(dict(Subject=subject, valid_unique=len(kept),
                           repeated_texts=sum(n>1 for n in seen.values()), total=sum(seen.values())))
            all_rows.extend(kept)
            gc.collect()
        manifest = pd.DataFrame(all_rows)
        if manifest.empty or set(manifest.Subject) != set(names):
            raise ValueError('Un partecipante non ha letture valide; vedere i MATLAB prima di escluderlo.')
        common = set.intersection(*(set(manifest.loc[manifest.Subject == s,'sentence_key']) for s in names))
        if len(common) < 20:
            raise ValueError(f'Solo {len(common)} testi comuni: analizzare QC prima di addestrare.')
        manifest = manifest[manifest.sentence_key.isin(common)].sort_values(['Subject','sentence_key'])
        if not manifest.groupby('sentence_key').word_count.nunique().eq(1).all():
            raise ValueError('Conteggio parole diverso per lo stesso testo.')
        csv_write(manifest_path, manifest)
        json_write(output/'manifest_COMPLETE.json',dict(sha256=sha(manifest_path)))
        csv_write(output/'quality.csv', qc)
    profiles = pd.DataFrame([dict(Subject=s, reading_wpm=60*r.word_count.sum()/r.duration_s.sum(),
                                n_sentences=len(r)) for s,r in manifest.groupby('Subject',sort=True)])
    csv_write(output/'reader_profiles.csv', profiles)
    json_write(output/'data_config.json', dict(task=task, fs=500, channel_labels=labels,
        common_keys=sorted(manifest.sentence_key.unique()), target='reader fast >= outer-training median',
        timing='provided sentence EEG interval (n_samples-1)/500; not independent trigger validation'))
    cache = output/'windows'; cache.mkdir(exist_ok=True)
    expected = sum(len(starts_for(int(n))) for n in manifest.samples)*105*250*4*len(sources)
    print(f'{task}: {len(profiles)} persone, {profiles.n_sentences.iloc[0]} testi comuni; cache {expected/1e9:.2f} GB', flush=True)
    if expected > max_cache_gb*1e9:
        raise ValueError('Cache oltre --max-cache-gb. Manifest salvato; nessuna finestra generata.')
    missing = sum(sum(len(starts_for(int(n))) for n in r.samples)*105*250*4*len(sources)
                  for s,r in manifest.groupby('Subject') if not (cache/f'{s}_COMPLETE.json').exists())
    if shutil.disk_usage(cache).free < missing + 1024**3:
        raise OSError('Spazio insufficiente per cache e 1 GiB di margine.')
    sos = butter(4,[1,45],btype='bandpass',fs=500,output='sos')
    arrays, groups = {}, {}
    for subject, path in names.items():
        rows = manifest[manifest.Subject == subject]
        expected_groups = np.repeat(np.arange(len(rows)),[len(starts_for(int(n))) for n in rows.samples])
        done = cache/f'{subject}_COMPLETE.json'
        if not done.exists():
            print('Esportazione intera lettura:',task,subject,flush=True)
            writers = {src: np.lib.format.open_memmap(cache/f'{subject}_{src}.partial.npy',mode='w+',
                       dtype='float32',shape=(len(expected_groups),105,250)) for src in sources}
            # Original trial order differs from sorted common-text order.
            selected = {int(r.sentence_idx):(i,r) for i,r in enumerate(rows.itertuples())}
            offsets = np.r_[0,np.cumsum(np.bincount(expected_groups))]
            for index,text,raw,words in iter_sentences(path):
                if index not in selected: continue
                i,r = selected[index]
                if (hashlib.sha256(' '.join(text.split()).encode()).hexdigest() != r.sentence_key
                        or raw.shape != (105,int(r.samples))):
                    raise ValueError('MATLAB/manifest non corrispondenti.')
                starts = starts_for(raw.shape[1])
                for src in sources:
                    signal = raw
                    if src == 'noise':
                        seed=int(hashlib.sha256(f'{subject}|{r.sentence_key}|42'.encode()).hexdigest()[:16],16)
                        signal=np.random.default_rng(seed).standard_normal(raw.shape).astype('float32')
                        signal[raw.std(axis=1)==0]=0
                    for j in range(0,len(starts),64):
                        x=np.stack([signal[:,k:k+250] for k in starts[j:j+64]])
                        x=sosfiltfilt(sos,x,axis=-1).astype('float32')
                        if not np.isfinite(x).all(): raise ValueError('Finestre non finite.')
                        writers[src][offsets[i]+j:offsets[i]+j+len(x)]=x
            for writer in writers.values(): writer.flush()
            writers.clear();del writer
            for src in sources:
                (cache/f'{subject}_{src}.partial.npy').replace(cache/f'{subject}_{src}.npy')
            np.save(cache/f'{subject}_groups.npy',expected_groups.astype('int32'))
            json_write(done,{src:sha(cache/f'{subject}_{src}.npy') for src in [*sources,'groups']})
        digests=json.loads(done.read_text())
        for src in [*sources,'groups']:
            if sha(cache/f'{subject}_{src}.npy') != digests[src]: raise ValueError('Cache alterata.')
        groups[subject]=np.load(cache/f'{subject}_groups.npy')
        if not np.array_equal(groups[subject],expected_groups): raise ValueError('Gruppi non corrispondenti.')
        for src in sources:
            x=np.load(cache/f'{subject}_{src}.npy',mmap_mode='r')
            if x.shape != (len(expected_groups),105,250): raise ValueError('Forma cache errata.')
            arrays[subject,src]=x
    return arrays,groups,profiles,labels

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()

def json_write(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

def csv_write(path, rows):
    temporary = path.with_suffix(path.suffix + '.partial')
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)

def starts_for(n, length=250):
    if n < length:
        raise ValueError('Frase troppo corta per una finestra fisica.')
    count = math.ceil(n / length)
    starts = np.linspace(0, n - length, count, dtype=int)
    assert starts[0] == 0 and starts[-1] + length == n
    assert count == 1 or np.diff(starts).max() <= length
    return starts

class BudgetExpired(Exception):
    pass

def scaler(arrays, groups, ids, source):
    # Equal reader and sentence contributions, independent of reading duration.
    means, seconds = [], []
    for subject in ids:
        data, labels = arrays[(subject, source)], groups[subject]
        mu, sq = [], []
        for sentence in np.unique(labels):
            block = np.asarray(data[labels == sentence], dtype='float64')
            mu.append(block.mean(axis=(0, 2)))
            sq.append(np.square(block).mean(axis=(0, 2)))
        means.append(np.mean(mu, axis=0))
        seconds.append(np.mean(sq, axis=0))
    mean = np.mean(means, axis=0)
    std = np.sqrt(np.maximum(np.mean(seconds, axis=0)-mean**2, 0))
    std[std < 1e-12] = 1
    return mean.astype('float32')[None, :, None], std.astype('float32')[None, :, None]

def run_fold(arrays, groups, profiles, model_name, source, heldout, prior,
             graph, folder, args, deadline, outer_index):
    import torch
    from models.benchmark_registry import make_benchmark_model, DEFAULT_OPTIONS
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ids = [s for s in profiles.Subject if s != heldout]
    reference = profiles.set_index('Subject').reading_wpm
    cutoff = float(reference.loc[ids].median())
    labels = {s: int(reference[s] >= cutoff) for s in ids}
    learning_rate = float(prior.learning_rate_selected)
    epochs = min(int(prior.epochs_selected), args.epoch_cap)
    seed = 42 + 100 * outer_index + 99
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(seed)
    mean, std = scaler(arrays, groups, ids, source)
    model = make_benchmark_model(model_name, 105, 250, DEFAULT_OPTIONS.get(model_name, {}), graph).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    entries, weights, truth = [], [], []
    class_counts = np.bincount([labels[s] for s in ids], minlength=2)
    for person, s in enumerate(ids):
        g = groups[s]
        counts = np.bincount(g)
        entries.extend((person, i) for i in range(len(g)))
        # Normalized below: equal weight per reader, per sentence, per class.
        w = 1 / (len(counts) * counts[g]) / class_counts[labels[s]]
        weights.extend(w)
        truth.extend([labels[s]] * len(g))
    entries = np.asarray(entries)
    weights = np.asarray(weights, dtype='float64')
    weights /= weights.sum()
    truth = np.asarray(truth, dtype='int64')
    # Match the number of optimizer updates of a two-window epoch. All full
    # reading windows are visited, using microbatch gradient accumulation.
    updates = math.ceil(2 * sum(len(np.unique(groups[s])) for s in ids) / 16)
    updates = min(updates, len(entries))
    print(f'{model_name}/{source}/{heldout}: lr={learning_rate}, epoche={epochs}, '
          f'finestre training={len(entries)}, update/epoca={updates}', flush=True)
    curves = []
    started = time.monotonic()
    for epoch in range(1, epochs+1):
        model.train()
        order = rng.permutation(len(entries))
        epoch_loss = 0.
        for chunk in np.array_split(order, updates):
            if time.monotonic() >= deadline:
                raise BudgetExpired()
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(chunk), args.batch_size):
                take = chunk[start:start+args.batch_size]
                # Avoid singleton training batches for architecture batch norms.
                fetch = take if len(take) > 1 else np.repeat(take, 2)
                x = np.stack([arrays[(ids[p], source)][i] for p, i in entries[fetch]])
                x = torch.from_numpy(((x-mean)/std).astype('float32')).to(device)
                y = torch.tensor(truth[fetch], device=device)
                logits, _ = model(x)
                losses = torch.nn.functional.cross_entropy(logits, y, reduction='none')
                if len(take) == 1:
                    losses = losses.mean().reshape(1)
                w = torch.tensor(weights[take], dtype=losses.dtype, device=device)
                objective = (losses*w).sum()
                if not torch.isfinite(objective):
                    raise ValueError('Loss non finita.')
                (objective * updates).backward()
                epoch_loss += float(objective.detach())
            optimizer.step()
        elapsed = time.monotonic()-started
        curves.append(dict(epoch=epoch, weighted_training_loss=epoch_loss, elapsed_s=elapsed))
        csv_write(folder/f'curves_{heldout}.csv', curves)
        print(f'  epoca {epoch}/{epochs}: loss={epoch_loss:.4f}, {elapsed/60:.1f} min', flush=True)
    model.eval()
    scores = []
    with torch.no_grad():
        data = arrays[(heldout, source)]
        for start in range(0, len(data), args.batch_size):
            x = np.asarray(data[start:start+args.batch_size])
            x = torch.from_numpy(((x-mean)/std).astype('float32')).to(device)
            logits, _ = model(x)
            scores.extend(logits.softmax(dim=1)[:, 1].cpu().tolist())
    labels_test = groups[heldout]
    scores = np.asarray(scores)
    sentence_scores = np.bincount(labels_test, weights=scores)/np.bincount(labels_test)
    probability = float(sentence_scores.mean())
    if not np.isfinite(probability):
        raise ValueError('Previsione non finita.')
    row = dict(model=model_name, source=source, Subject=heldout,
               reading_wpm=float(reference[heldout]), threshold_wpm=cutoff,
               y_true=int(reference[heldout] >= cutoff), pred_prob=probability,
               pred_label=int(probability >= .5), baseline_label=1,
               learning_rate_selected=learning_rate, epochs_selected=epochs,
               train_subjects=';'.join(ids), elapsed_seconds=time.monotonic()-started)
    row['correct'] = int(row['pred_label'] == row['y_true'])
    checkpoint = folder/f'{heldout}.pt'
    temporary = checkpoint.with_suffix('.partial')
    torch.save(dict(model=model_name, source=source,
                    model_options=DEFAULT_OPTIONS.get(model_name, {}),
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                    mean=mean, std=std, threshold_wpm=cutoff, training_subjects=ids,
                    lr=learning_rate, epochs=epochs,
                    aggregation='mean probability per sentence, then per reader'), temporary)
    temporary.replace(checkpoint)
    json_write(folder/f'{heldout}_COMPLETE.json', dict(prediction=row, checkpoint_sha256=sha(checkpoint)))
    del model, optimizer
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return row


def frozen_parameters(path, tasks, models):
    table=pd.read_csv(path)
    required={'task','model','source','Subject','learning_rate_selected','epochs_selected'}
    if not required.issubset(table.columns):
        raise ValueError(f'CSV ZuCo1 richiesto con colonne: {sorted(required)}')
    table=table[table.source.eq('eeg')]
    if table.duplicated(['task','model','Subject']).any():
        raise ValueError('CSV di riferimento ambiguo: scegliere un solo benchmark ZuCo1 completo.')
    rows=[]
    for task in tasks:
        for model in models:
            t=table[table.task.eq(task)&table.model.eq(model)]
            if len(t)!=12 or t.Subject.nunique()!=12:
                raise ValueError(f'Riferimento ZuCo1 incompleto: {task}/{model}, {len(t)} righe.')
            if not t.learning_rate_selected.isin([.001,.0003]).all() or not t.epochs_selected.between(1,100).all():
                raise ValueError('Parametri di riferimento fuori protocollo.')
            # Count hyperparameter selections only; never inspect accuracy or AUC.
            lr=float(t.learning_rate_selected.mode().min())
            epochs=max(1,int(np.rint(t.loc[t.learning_rate_selected.eq(lr),'epochs_selected'].median())))
            rows.append(dict(task=task,model=model,learning_rate_selected=lr,epochs_selected=epochs))
    return pd.DataFrame(rows)


def report(output, tasks, models, sources):
    from run_waveform_readers import classification_metrics
    people,metrics,coverage=[],[],[]
    for task in tasks:
        profile=output/task/'reader_profiles.csv'
        n=len(pd.read_csv(profile)) if profile.exists() else 0
        for model in models:
            for src in sources:
                folder=output/task/f'{model}_{src}'
                rows=[json.loads(p.read_text())['prediction'] for p in sorted(folder.glob('*_COMPLETE.json'))]
                people.extend(dict(task=task,**r) for r in rows)
                complete=n>0 and len(rows)==n
                coverage.append(dict(task=task,model=model,source=src,folds=len(rows),expected=n,complete=complete))
                if complete:
                    csv_write(folder/'predictions_COMPLETE.csv',rows)
                    stat=classification_metrics(pd.DataFrame(rows))
                    stat['confusion_matrix']=json.dumps(stat['confusion_matrix'])
                    metrics.append(dict(task=task,model=model,source=src,**stat))
                    csv_write(folder/'metrics_COMPLETE.csv',[metrics[-1]])
    csv_write(output/'coverage.csv',coverage)
    if people: csv_write(output/'subjects_PROGRESS.csv',people)
    if metrics:
        csv_write(output/'metrics_COMPLETE_MODELS.csv',metrics)
        t=pd.DataFrame(metrics)
        print(t[['task','model','source','correct_subjects','n_subjects','balanced_accuracy','auc']].to_string(index=False),flush=True)
        for src in sources:
            t[t.source.eq(src)].pivot(index='model',columns='task',values='balanced_accuracy').to_csv(output/f'table_{src}_BA.csv')
    print('Esperimenti completi:',sum(r['complete'] for r in coverage),'/',len(coverage),flush=True)


def choose_graph(path, labels):
    from models.benchmark_registry import graph_context_from_csv
    if path is not None:
        candidates=[path]
    else:
        candidates=sorted(set(ROOT.glob('**/*channels*.csv')) | set(ROOT.glob('**/*montage*.csv')))
    for p in candidates:
        try:
            table=pd.read_csv(p).sort_values('channel_index')
            if table.label.tolist()!=labels: continue
            graph=graph_context_from_csv(p,channels=105,verified=True)
            if 'area_adjacency' not in graph: continue
            return p,graph
        except (ValueError,KeyError,OSError):
            if path is not None: raise
    raise ValueError('Mappa compatibile non trovata: indicare --graph-csv con coordinate in metri e region.')


def main():
    from models.benchmark_registry import MODEL_NAMES,DEFAULT_OPTIONS,GRAPH_MODELS,make_benchmark_model
    from analysis.task_reader_network import model_source_hashes
    import torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT.parent/'ZuCo2.0')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/zuco2_whole_reading_v1')
    parser.add_argument('--reference',type=Path,default=ROOT/'runs/whole_sentence_all_models_v1/subjects_PROGRESS.csv')
    parser.add_argument('--tasks',nargs='+',choices=['NR','TSR'],default=['NR','TSR'])
    parser.add_argument('--models',nargs='+',choices=MODEL_NAMES,default=MODEL_NAMES)
    parser.add_argument('--sources',nargs='+',choices=['eeg','noise'],default=['eeg','noise'])
    parser.add_argument('--graph-csv',type=Path)
    parser.add_argument('--max-cache-gb',type=float,default=40,help='Limite per task, GB decimali; non RAM.')
    parser.add_argument('--max-hours',type=float,default=0,help='Budget di training per invocazione; 0 = senza limite (default). Preparazione esclusa.')
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--report',action='store_true')
    args=parser.parse_args()
    if (not np.isfinite(args.max_hours) or args.max_hours<0 or not np.isfinite(args.max_cache_gb)
            or args.max_cache_gb<=0 or any(len(v)!=len(set(v)) for v in [args.tasks,args.models,args.sources])):
        parser.error('max-hours >= 0, max-cache-gb > 0 e selezioni senza duplicati richiesti.')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True)
    if args.report:
        protocol=json.loads((args.output/'protocol.json').read_text())
        report(args.output,protocol['tasks'],protocol['models'],protocol['sources']);return
    from download_zuco2 import download_lock
    with download_lock(args.output):
        reference=args.reference.resolve()
        params=frozen_parameters(reference,args.tasks,args.models)
        protocol=dict(dataset='ZuCo2.0 OSF 2urht',script_sha256=sha(Path(__file__)),
            models_sha256=model_source_hashes(ROOT),registry_sha256=sha(ROOT/'models/benchmark_registry.py'),
            metadata_helper_sha256=sha(ROOT/'analysis/zuco_three_tasks.py'),
            metrics_helper_sha256=sha(ROOT/'run_waveform_readers.py'),
            reference_sha256=sha(reference),frozen_parameters=params.to_dict('records'),
            tasks=args.tasks,models=args.models,sources=args.sources,
            target='reader fast >= median WPM of outer-training readers',validation='LOSO',
            fs=500,samples=250,filter=[1,45],batch_size=16,seed=42,
            aggregation='mean probabilities per sentence then reader',
            hyperparameters='per task/model modal ZuCo1 inner-selected LR; median epochs among folds choosing that LR; tie smaller LR',
            optimization='all windows; class/reader/sentence balanced loss; same updates/epoch as two-window engine')
        protocol=json.loads(json.dumps(protocol))
        path=args.output/'protocol.json'
        if path.exists() and json.loads(path.read_text())!=protocol:
            raise ValueError('Protocollo diverso: usare nuova --output. Non modificare gli hash.')
        json_write(path,protocol);csv_write(args.output/'frozen_parameters.csv',params)
        settings=SimpleNamespace(epoch_cap=100,batch_size=16)
        training_remaining=float('inf') if args.max_hours==0 else args.max_hours*3600
        json_write(args.output/'status.json',dict(state='preparing'))
        try:
            for task in args.tasks:
                arrays,groups,profiles,labels=prepare(args.data_root.resolve(),task,args.output/task,args.sources,args.max_cache_gb)
                graph=None;graph_path=None
                if set(args.models)&GRAPH_MODELS:
                    graph_path,graph=choose_graph(args.graph_csv,labels)
                    graph_identity=dict(path=str(graph_path.resolve()),sha256=sha(graph_path),labels=labels)
                    gp=args.output/task/'graph_binding.json'
                    if gp.exists() and json.loads(gp.read_text())!=graph_identity:
                        raise ValueError('Mappa grafo modificata.')
                    json_write(gp,graph_identity)
                # Verify forward/backward before launching a long run.
                for model in args.models:
                    probe=make_benchmark_model(model,105,250,DEFAULT_OPTIONS.get(model,{}),graph)
                    logits,_=probe(torch.randn(2,105,250))
                    loss=torch.nn.functional.cross_entropy(logits,torch.tensor([0,1]));loss.backward()
                    if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all() for p in probe.parameters()):
                        raise ValueError(f'Preflight fallito: {model}')
                    del probe
                    print('READY:',model,flush=True)
                if args.prepare_only:
                    del arrays,groups;gc.collect();continue
                deadline=time.monotonic()+training_remaining
                json_write(args.output/'status.json',dict(state='running',task=task))
                for model in args.models:
                    prior=SimpleNamespace(**params[params.task.eq(task)&params.model.eq(model)].iloc[0].to_dict())
                    for src in args.sources:
                        folder=args.output/task/f'{model}_{src}';folder.mkdir(exist_ok=True)
                        for index,subject in enumerate(profiles.Subject):
                            done=folder/f'{subject}_COMPLETE.json'
                            if done.exists():
                                saved=json.loads(done.read_text());row=saved['prediction']
                                if sha(folder/f'{subject}.pt')!=saved['checkpoint_sha256']:
                                    raise ValueError('Checkpoint modificato.')
                                ref=profiles.set_index('Subject').reading_wpm
                                cutoff=float(ref.drop(subject).median())
                                if (row['model']!=model or row['source']!=src or row['Subject']!=subject
                                    or set(row['train_subjects'].split(';'))!=set(ref.index)-{subject}
                                    or not np.isclose(row['threshold_wpm'],cutoff)
                                    or row['y_true']!=int(ref[subject]>=cutoff)
                                    or row['learning_rate_selected']!=prior.learning_rate_selected
                                    or row['epochs_selected']!=prior.epochs_selected):
                                    raise ValueError('Fold salvato incompatibile.')
                                print('GIA COMPLETO:',task,model,src,subject,flush=True)
                                continue
                            if time.monotonic()>=deadline: raise BudgetExpired()
                            run_fold(arrays,groups,profiles,model,src,subject,prior,graph,folder,settings,deadline,index)
                            report(args.output,args.tasks,args.models,args.sources)
                training_remaining=max(0,deadline-time.monotonic())
                del arrays,groups;gc.collect()
            json_write(args.output/'status.json',dict(state='prepared' if args.prepare_only else 'complete'))
        except BudgetExpired:
            json_write(args.output/'status.json',dict(state='budget_reached'))
            print('Budget raggiunto: rilanciare lo stesso comando. Solo il fold interrotto riparte.',flush=True)
        except BaseException as exc:
            json_write(args.output/'status.json',dict(state='interrupted',reason=str(exc)))
            raise
        finally:
            report(args.output,args.tasks,args.models,args.sources)


if __name__=='__main__':
    main()

