"""Task-independent ZuCo 1 preparation and bounded model execution.

No dataset deletion, downloads, temporal resampling or automatic model selection.
Compact input exports permit reproduction of this sampled-window benchmark
without keeping raw MATs; they do not permit new whole-signal analyses.
"""
from pathlib import Path
from collections import Counter
import argparse
import gc
import hashlib
import json
import re
import shutil

import numpy as np
import pandas as pd
from scipy.io import loadmat

from analysis.physical_window_readers import physical_windows
from analysis.task_reader_network import run_reader_network, sha256

TASKS = {'SR': 'task1', 'NR': 'task2', 'TSR': 'task3'}


def metadata(path):
    import h5py
    if h5py.is_hdf5(path):
        with h5py.File(path, 'r') as stream:
            groups = [v for v in stream.values() if isinstance(v, h5py.Group)
                      and 'srate' in v and 'chanlocs' in v]
            if len(groups) != 1:
                raise ValueError(f'Struttura EEG non riconosciuta: {path}')
            eeg = groups[0]
            fs = float(np.asarray(eeg['srate']).squeeze())
            locs = eeg['chanlocs']
            if not isinstance(locs, h5py.Group) or 'labels' not in locs:
                raise ValueError(f'Formato chanlocs da controllare: {path}')
            labels = []
            for ref in np.asarray(locs['labels']).ravel(order='F'):
                values = np.asarray(stream[ref]).ravel(order='F')
                labels.append(''.join(chr(int(v)) for v in values if v))
            return fs, labels
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    candidates = [v for k, v in mat.items() if not k.startswith('__')
                  and hasattr(v, 'srate') and hasattr(v, 'chanlocs')]
    if len(candidates) != 1:
        raise ValueError(f'Struttura EEG non riconosciuta: {path}')
    eeg = candidates[0]
    return float(eeg.srate), [str(loc.labels).strip()
                             for loc in np.atleast_1d(eeg.chanlocs).ravel()]


def load_inputs(output):
    output = Path(output)
    cfg = json.loads((output/'data_config.json').read_text())
    profiles = pd.read_csv(output/'reader_profiles.csv')
    if cfg['preparer_sha256'] != sha256(Path(__file__)):
        raise ValueError('Codice di preparazione cambiato; conservare la versione originale.')
    if cfg['window_module_sha256'] != sha256(Path(__file__).with_name('physical_window_readers.py')):
        raise ValueError('Funzione finestre modificata rispetto ai dati salvati.')
    for filename, expected in cfg['input_sha256'].items():
        if sha256(output/filename) != expected:
            raise ValueError(f'Input esportato diverso/corrotto: {filename}')
    signals = {'eeg': {}, 'noise': {}}
    for subject in profiles.Subject:
        with np.load(output/'inputs'/f'{subject}.npz', allow_pickle=False) as saved:
            for source in signals:
                x = saved[source]
                expected = (int(profiles.set_index('Subject').loc[subject,'n_sentences'])*2,105,250)
                if x.shape != expected or not np.isfinite(x).all():
                    raise ValueError(f'Forma/valori input non validi: {subject}/{source}')
                signals[source][subject] = x
    return signals, profiles, cfg


def prepare_task(project, task, output=None):
    """Read one MAT at a time; fixed 2 x 0.5 s, common valid texts per task."""
    project = Path(project).resolve()
    if task not in TASKS: raise ValueError(task)
    output = Path(output or project/'runs'/f'three_tasks_{task}_v1').resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'data_config.json').is_file():
        result = load_inputs(output)
        if result[2]['task'] != task: raise ValueError('Task diversa nella OUTPUT.')
        print('Input compatti verificati e recuperati:', output)
        return result
    folders = sorted(project.glob(TASKS[task]+'*/Matlab files'))
    if len(folders) != 1: raise ValueError(f'Cartella {task} non univoca: {folders}')
    mat_dir = folders[0]
    files = sorted(mat_dir.glob(f'results*_{task}.mat'))
    subjects = [re.fullmatch(rf'results(.+)_{task}\.mat',p.name).group(1) for p in files]
    if len(subjects)<8 or len(set(subjects))!=len(subjects):
        raise ValueError('Servono almeno 8 soggetti univoci.')
    header_rows, labels, covered = [], None, set()
    for path in sorted((mat_dir.parent/'Preprocessed').rglob('*_EEG.mat')):
        fs, current = metadata(path)
        if fs!=500 or len(current)!=105 or len(set(current))!=105 or not all(current):
            raise ValueError(f'Frequenza/canali non validi: {path}')
        if labels is None: labels=current
        if current!=labels: raise ValueError(f'Ordine canali diverso: {path}')
        match=re.search(rf'_([^_]+)_{task}\d+_EEG\.mat$',path.name)
        if match:covered.add(match.group(1))
        header_rows.append(dict(file=str(path.relative_to(project)),fs=fs,channels=105,
                               size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns))
    if not header_rows or set(subjects)-covered:
        raise ValueError(f'Metadati EEG mancanti per: {set(subjects)-covered}')
    pd.DataFrame(header_rows).to_csv(output/'metadata_check.csv',index=False)
    people, meta, quality, identities = {}, {}, [], []
    for subject,path in zip(subjects,files):
        print(f'{task}/{subject}: lettura MAT',flush=True)
        identities.append(dict(file=str(path.relative_to(project)),size=path.stat().st_size,
                               mtime_ns=path.stat().st_mtime_ns))
        mat=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=['sentenceData'])
        real,noise,records,seen,rejected=[],[],[],set(),Counter()
        items = np.atleast_1d(mat['sentenceData']).ravel()
        text_counts = Counter(
            ' '.join(item.content.split())
            for item in items
            if isinstance(getattr(item, 'content', None), str)
            and item.content.strip()
        )
        for index,item in enumerate(items):
            content=getattr(item,'content',None)
            if not isinstance(content,str) or not content.strip():
                rejected['missing_text']+=1;continue
            text=' '.join(content.split());key=hashlib.sha256(text.encode()).hexdigest()
            if text_counts[text] > 1:
                rejected['repeated_text_all_occurrences'] += 1
                continue
            seen.add(key)
            raw=np.asarray(getattr(item,'rawData',None))
            if (raw.ndim!=2 or raw.shape[0]!=105 or raw.shape[1]<500
                    or not np.issubdtype(raw.dtype,np.number) or np.iscomplexobj(raw)
                    or not np.isfinite(raw).all()):
                rejected['invalid_eeg']+=1;continue
            words=sum(isinstance(getattr(w,'content',None),str) and bool(w.content.strip())
                      for w in np.atleast_1d(getattr(item,'word',[])).ravel())
            active=raw.std(axis=1)>0
            if not words or active.sum()<84:
                rejected['missing_words_or_flat_channels']+=1;continue
            try:windows,starts=physical_windows(raw,500,250,2)
            except ValueError:rejected['invalid_windows']+=1;continue
            seed=int(hashlib.sha256(f'{subject}|{key}|42'.encode()).hexdigest()[:16],16)
            synthetic=np.random.default_rng(seed).standard_normal(raw.shape).astype('float32')
            synthetic[~active]=0
            control,_=physical_windows(synthetic,500,250,2)
            real.append(windows);noise.append(control)
            records.append(dict(Subject=subject,sentence_key=key,sentence_idx=index,
                                word_count=int(words),duration_s=(raw.shape[1]-1)/500,
                                starts=starts))
        if not records:raise ValueError(f'{subject}: nessuna frase valida.')
        people[subject]={'eeg':np.stack(real),'noise':np.stack(noise)}
        meta[subject]=pd.DataFrame(records)
        quality.append(dict(Subject=subject,valid_texts=len(records),rejected=json.dumps(rejected)))
        del mat,real,noise
        gc.collect()
    keys=sorted(set.intersection(*(set(meta[s].sentence_key) for s in subjects)))
    if len(keys)<20:raise ValueError(f'Solo {len(keys)} testi comuni.')
    manifests=[];profiles=[];signals={'eeg':{},'noise':{}}
    (output/'inputs').mkdir(exist_ok=True)
    for subject in subjects:
        selected=meta[subject].set_index('sentence_key',drop=False).loc[keys]
        positions=dict(zip(meta[subject].sentence_key,range(len(meta[subject]))))
        indices=[positions[k] for k in keys]
        for source in signals:
            signals[source][subject]=people[subject][source][indices].reshape(-1,105,250)
        target=output/'inputs'/f'{subject}.npz'
        temporary=target.with_suffix('.partial')
        with temporary.open('wb') as f:
            np.savez_compressed(f,**{s:signals[s][subject] for s in signals})
        temporary.replace(target)
        manifests.append(selected.reset_index(drop=True))
        profiles.append(dict(Subject=subject,reading_wpm=60*selected.word_count.sum()/selected.duration_s.sum(),n_sentences=len(keys)))
        del people[subject]
    manifest=pd.concat(manifests,ignore_index=True)
    if not manifest.groupby('sentence_key').word_count.nunique().eq(1).all():
        raise ValueError('Conteggi parole discordanti tra soggetti.')
    profiles=pd.DataFrame(profiles)
    manifest.to_csv(output/'manifest.csv',index=False)
    profiles.to_csv(output/'reader_profiles.csv',index=False)
    pd.DataFrame(quality).to_csv(output/'quality.csv',index=False)
    preserved=[output/'manifest.csv',output/'reader_profiles.csv',output/'metadata_check.csv',output/'quality.csv']+sorted((output/'inputs').glob('*.npz'))
    config=dict(version='three_tasks_v1',task=task,fs=500,length=250,count=2,seed=42,band=[1,45],
                common_keys=keys,channel_labels=labels,identities=identities,
                target='reader WPM over task common texts; fast >= training-reader median',
                timing='(rawData samples-1)/500; provided ZuCo sentence interval, not independent trigger verification',
                window_module_sha256=sha256(Path(__file__).with_name('physical_window_readers.py')),
                preparer_sha256=sha256(Path(__file__)),
                input_sha256={str(p.relative_to(output)):sha256(p) for p in preserved})
    (output/'data_config.json').write_text(json.dumps(config,indent=2))
    print(f'{task}: {len(subjects)} persone, {len(keys)} testi comuni; input salvati {sum(p.stat().st_size for p in (output/"inputs").glob("*.npz"))/1e9:.3f} GB')
    return signals,profiles,config


def checked_graph(path, config):
    from models.benchmark_registry import graph_context_from_csv
    if path is None:return None
    table=pd.read_csv(path).sort_values('channel_index')
    if table.label.tolist()!=config['channel_labels']:
        raise ValueError('Mappa grafo: nomi/ordine diversi dai metadati della task.')
    # Caller supplies the existing coordinate map previously verified in metres.
    return graph_context_from_csv(path,channels=105,verified=True)


def run_one(signals,profiles,config,output,model='EEGNet',source='eeg',graph_csv=None):
    from models.benchmark_registry import MODEL_NAMES,DEFAULT_OPTIONS,make_benchmark_model
    import torch
    if model not in MODEL_NAMES or source not in ('eeg','noise'):raise ValueError('Modello/sorgente sconosciuti.')
    graph=checked_graph(graph_csv,config)
    options=DEFAULT_OPTIONS.get(model,{})
    # Computational compatibility only: no human EEG or target used here.
    probe=make_benchmark_model(model,105,250,options,graph)
    probe.train()
    logits,_=probe(torch.randn(2,105,250))
    loss=torch.nn.functional.cross_entropy(logits,torch.tensor([0,1]))
    if not torch.isfinite(loss):raise ValueError('Preflight: loss non finita.')
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in probe.parameters()):
        raise ValueError('Preflight: gradienti non finiti.')
    del probe
    destination=Path(output)/f'{model}_{source}'
    # Trainer expects data_config.json in the parent folder.
    return run_reader_network(signals[source],profiles,destination,source,
                              seed=42,max_epochs=100,patience=15,
                              model_name=model,model_options=options,graph_context=graph)


def summary(project):
    project=Path(project);rows=[]
    for task in TASKS:
        for path in sorted((project/'runs'/f'three_tasks_{task}_v1').glob('*/metrics_COMPLETE.csv')):
            frame=pd.read_csv(path);frame.insert(0,'task',task)
            frame['run_path']=str(path.parent.relative_to(project));rows.append(frame)
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','train','summary'])
    parser.add_argument('--project',type=Path,default=Path(__file__).parents[1])
    parser.add_argument('--task',choices=TASKS,default='TSR')
    parser.add_argument('--model',default='EEGNet')
    parser.add_argument('--source',choices=['eeg','noise'],default='eeg')
    parser.add_argument('--graph-csv',type=Path)
    args=parser.parse_args()
    if args.action=='summary':print(summary(args.project).to_string(index=False));return
    output=args.project/'runs'/f'three_tasks_{args.task}_v1'
    signals,profiles,config=prepare_task(args.project,args.task,output)
    if args.action=='train':print(run_one(signals,profiles,config,output,args.model,args.source,args.graph_csv).to_string(index=False))

def transfer_task(project, training_task, target_task, model='EEGNet', source='eeg'):
    """Inference only. Each source-task checkpoint excludes the same test person.

    Primary target: relative speed within the target task, using only the other
    target readers for its median. No target EEG/labels fit or tune the model.
    Do not choose between target definitions after inspecting the result.
    """
    import torch
    from run_waveform_readers import build_existing_model,classification_metrics
    project=Path(project)
    if training_task==target_task:raise ValueError('Scegliere due task diverse.')
    source_run=project/'runs'/f'three_tasks_{training_task}_v1'
    target_run=project/'runs'/f'three_tasks_{target_task}_v1'
    signals,profiles,target_cfg=load_inputs(target_run)
    source_cfg=json.loads((source_run/'data_config.json').read_text())
    if source_cfg['task']!=training_task or target_cfg['task']!=target_task:
        raise ValueError('Task nei manifest diverse dai percorsi richiesti.')
    if source_cfg['channel_labels']!=target_cfg['channel_labels']:
        raise ValueError('Canali/ordine diversi tra task.')
    source_profiles=pd.read_csv(source_run/'reader_profiles.csv')
    if set(profiles.Subject)!=set(source_profiles.Subject):
        raise ValueError('Coorti diverse: dichiarare prima una politica per i soggetti mancanti.')
    names=set(profiles.Subject);speed=profiles.set_index('Subject').reading_wpm
    rows=[]
    for subject in sorted(names):
        path=source_run/f'{model}_{source}'/f'{model}_heldout_{subject}.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        if set(state['training_subjects'])!=names-{subject}:
            raise ValueError(f'Checkpoint non esclude correttamente {subject}.')
        if state['model_name']!=model or state['channels']!=105 or state['samples']!=250:
            raise ValueError('Architettura/input checkpoint incompatibili.')
        network=build_existing_model(model,105,250,state['model_options'],state['graph_context'])
        network.load_state_dict(state['state_dict'],strict=True);network.eval()
        mean=state['mean'].numpy();std=state['std'].numpy()
        x=(signals[source][subject]-mean)/std
        probabilities=[]
        with torch.no_grad():
            for start in range(0,len(x),16):
                logits,_=network(torch.from_numpy(x[start:start+16].astype('float32')))
                probabilities.extend(logits.softmax(dim=1)[:,1].tolist())
        score=float(np.mean(probabilities));threshold=float(speed.drop(subject).median())
        if not np.isfinite(score):raise ValueError('Predizione non finita.')
        rows.append(dict(model=model,source=source,Subject=subject,reading_wpm=float(speed[subject]),
                         threshold_wpm=threshold,y_true=int(speed[subject]>=threshold),
                         pred_prob=score,pred_label=int(score>=.5),
                         baseline_label=int((speed.drop(subject)>=threshold).mean()>=.5),
                         training_task=training_task,target_task=target_task,
                         source_training_threshold_wpm=state['threshold_wpm'],
                         checkpoint_sha256=sha256(path),train_subjects=';'.join(sorted(names-{subject}))))
    destination=project/'runs'/f'transfer_{training_task}_to_{target_task}_{model}_{source}'
    destination.mkdir(exist_ok=True)
    identity=dict(training_task=training_task,target_task=target_task,model=model,source=source,
                  target_definition='target-task WPM >= median other target readers; source model unchanged',
                  source_data_sha256=sha256(source_run/'data_config.json'),
                  target_data_sha256=sha256(target_run/'data_config.json'),code_sha256=sha256(Path(__file__)))
    frozen=destination/'config.json'
    if frozen.exists() and json.loads(frozen.read_text())!=identity:raise ValueError('Transfer config diversa.')
    frozen.write_text(json.dumps(identity,indent=2))
    pred=pd.DataFrame(rows);pred.to_csv(destination/'predictions_COMPLETE.csv',index=False)
    result=classification_metrics(pred);result['confusion_matrix']=json.dumps(result['confusion_matrix'])
    result=pd.DataFrame([dict(training_task=training_task,target_task=target_task,model=model,source=source,**result)])
    result.to_csv(destination/'metrics_COMPLETE.csv',index=False)
    return result


if __name__=="__main__":main()
