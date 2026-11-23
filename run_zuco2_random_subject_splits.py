#!/usr/bin/env python3
"""Repeated subject-disjoint holdout on the frozen ZuCo2 whole-reading cache.

Same immutable training engine, hyperparameters, signals and negative control
as the completed LOSO experiment. No MAT downloads or regeneration of windows.
Only sampling of training/test participants changes. These repeated tests do
not add independent people or prove superiority to LOSO.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import gc
import json
import math
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import balanced_accuracy_score,roc_auc_score

import run_zuco2_whole_reading as engine

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text())


def make_plan(profiles, repeats=10, test_fraction=.3, seed=42):
    """Stratify by cohort speed for allocation; use TRAIN median for labels.

    This allocation is decided from behavioral labels before any EEG model is
    fit. Accept unique splits with both training-relative test classes, so AUC
    exists. No predictions or EEG performance enters split selection.
    """
    p=profiles.sort_values('Subject').reset_index(drop=True)
    names=p.Subject.to_numpy();speed=p.reading_wpm.to_numpy(float)
    if len(set(names)) != len(names) or len(names)<8 or not np.isfinite(speed).all():
        raise ValueError('Profili soggetto non validi.')
    strata=(speed>=np.median(speed)).astype(int)
    if np.bincount(strata,minlength=2).min()<3:
        raise ValueError('Servono almeno tre soggetti per strato di velocità.')
    splitter=StratifiedShuffleSplit(n_splits=max(1000,repeats*100),test_size=test_fraction,random_state=seed)
    result=[];seen=set()
    for attempt,(tr,te) in enumerate(splitter.split(names,strata),1):
        key=tuple(sorted(names[te]))
        if key in seen: continue
        cutoff=float(np.median(speed[tr]))
        if len(np.unique(speed[te]>=cutoff))!=2: continue
        seen.add(key)
        result.append(dict(split=len(result)+1,allocation_attempt=attempt,
            train_subjects=sorted(names[tr].tolist()),test_subjects=list(key),threshold_wpm=cutoff))
        if len(result)==repeats:return result
    raise ValueError('Impossibile costruire gli split richiesti con due classi test. Ridurre --splits.')


def read_inputs(root,task,sources):
    folder=root/task
    cfg=read_json(folder/'data_config.json')
    manifest_path=folder/'manifest.csv'
    if engine.sha(manifest_path)!=read_json(folder/'manifest_COMPLETE.json')['sha256']:
        raise ValueError('Manifest originale alterato.')
    manifest=pd.read_csv(manifest_path)
    profiles=pd.read_csv(folder/'reader_profiles.csv').sort_values('Subject').reset_index(drop=True)
    if cfg['task']!=task or cfg['fs']!=500 or len(cfg['channel_labels'])!=105:
        raise ValueError('Task/frequenza/canali diversi dal benchmark.')
    if set(profiles.Subject)!=set(manifest.Subject) or profiles.Subject.duplicated().any():
        raise ValueError('Coorte non coerente.')
    arrays,groups,identities={},{},{}
    for row in profiles.itertuples():
        rows=manifest[manifest.Subject.eq(row.Subject)].sort_values('sentence_key')
        if (set(rows.sentence_key)!=set(cfg['common_keys'])
                or rows.sentence_key.duplicated().any()
                or not np.isclose(row.reading_wpm,60*rows.word_count.sum()/rows.duration_s.sum())):
            raise ValueError('Testi/WPM non corrispondenti ai profili.')
        cache=folder/'windows';done=cache/f'{row.Subject}_COMPLETE.json'
        hashes=read_json(done);identities[row.Subject]=engine.sha(done)
        for source in [*sources,'groups']:
            path=cache/f'{row.Subject}_{source}.npy'
            if engine.sha(path)!=hashes[source]:raise ValueError(f'Cache alterata: {path}')
        g=np.load(cache/f'{row.Subject}_groups.npy',allow_pickle=False)
        expected=np.repeat(np.arange(len(rows)),[len(engine.starts_for(int(n))) for n in rows.samples])
        if not np.array_equal(g,expected):raise ValueError('Gruppi frase non coerenti.')
        groups[row.Subject]=g
        for source in sources:
            x=np.load(cache/f'{row.Subject}_{source}.npy',mmap_mode='r',allow_pickle=False)
            if x.shape!=(len(g),105,250) or x.dtype!=np.dtype('float32'):
                raise ValueError('Forma/tipo cache errati.')
            arrays[row.Subject,source]=x
    binding=dict(config_sha256=engine.sha(folder/'data_config.json'),
        manifest_sha256=engine.sha(manifest_path),profiles_sha256=engine.sha(folder/'reader_profiles.csv'),
        windows_completion_sha256=identities)
    return arrays,groups,profiles,cfg,binding


def graph_for(input_root,task,cfg,models):
    from models.benchmark_registry import GRAPH_MODELS,graph_context_from_csv
    if not set(models)&GRAPH_MODELS:return None,None
    binding=read_json(input_root/task/'graph_binding.json')
    path=Path(binding['path'])
    if engine.sha(path)!=binding['sha256']:raise ValueError('Mappa originale modificata.')
    table=pd.read_csv(path).sort_values('channel_index')
    if table.label.tolist()!=cfg['channel_labels']:raise ValueError('Ordine canali della mappa diverso.')
    return graph_context_from_csv(path,channels=105,verified=True),binding['sha256']


def load_checkpoint(path):
    import torch
    # The engine stores NumPy scaler arrays alongside a plain tensor state_dict.
    # Allow only their types instead of enabling unrestricted pickle loading.
    from numpy.core.multiarray import _reconstruct
    with torch.serialization.safe_globals([_reconstruct,np.ndarray,np.dtype,type(np.dtype('float32'))]):
        return torch.load(path,map_location='cpu',weights_only=True)


def evaluate_group(checkpoint,arrays,groups,profiles,split,model,source,graph,batch=16):
    import torch
    from models.benchmark_registry import make_benchmark_model,DEFAULT_OPTIONS
    state=load_checkpoint(checkpoint)
    if (state['training_subjects']!=split['train_subjects']
            or not np.isclose(state['threshold_wpm'],split['threshold_wpm'])
            or state['model']!=model or state['source']!=source):
        raise ValueError('Checkpoint non corrispondente allo split.')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    network=make_benchmark_model(model,105,250,DEFAULT_OPTIONS.get(model,{}),graph).to(device)
    network.load_state_dict(state['state_dict']);network.eval()
    ref=profiles.set_index('Subject').reading_wpm
    rows=[]
    with torch.no_grad():
        for subject in split['test_subjects']:
            data=arrays[subject,source];scores=[]
            for start in range(0,len(data),batch):
                x=((np.asarray(data[start:start+batch])-state['mean'])/state['std']).astype('float32')
                logits,_=network(torch.from_numpy(x).to(device))
                scores.extend(logits.softmax(dim=1)[:,1].cpu().tolist())
            g=groups[subject]
            probability=float((np.bincount(g,weights=scores)/np.bincount(g)).mean())
            if not np.isfinite(probability):raise ValueError('Previsione non finita.')
            truth=int(ref[subject]>=split['threshold_wpm'])
            # Reference truth from the original LOSO definition, for a transparent
            # diagnostic if a near-median participant changes class across splits.
            reference_truth=int(ref[subject]>=float(ref.drop(subject).median()))
            rows.append(dict(split=split['split'],model=model,source=source,Subject=subject,
                reading_wpm=float(ref[subject]),threshold_wpm=split['threshold_wpm'],
                y_true=truth,y_reference_LOSO=reference_truth,label_changed_vs_LOSO=int(truth!=reference_truth),
                pred_prob=probability,pred_label=int(probability>=.5),correct=int((probability>=.5)==truth),
                baseline_label=1,learning_rate_selected=state['lr'],epochs_selected=state['epochs'],
                train_subjects=';'.join(split['train_subjects']),test_subjects=';'.join(split['test_subjects'])))
    del network;gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    return rows


def summarize(output,protocol):
    from run_waveform_readers import classification_metrics
    predictions=[];metrics=[]
    for task in protocol['tasks']:
        for model in protocol['models']:
            for source in protocol['sources']:
                for split in range(1,protocol['splits']+1):
                    path=output/task/f'{model}_{source}'/f'split_{split:03d}'/'COMPLETE.json'
                    if not path.exists():continue
                    item=read_json(path)
                    rows=item['predictions'];g=pd.DataFrame(rows)
                    predictions.extend(dict(task=task,**r) for r in rows)
                    stat=classification_metrics(g);stat['confusion_matrix']=json.dumps(stat['confusion_matrix'])
                    metrics.append(dict(task=task,model=model,source=source,split=split,
                        n_test=len(g),label_changes_vs_LOSO=int(g.label_changed_vs_LOSO.sum()),
                        balanced_accuracy_reference_LOSO=balanced_accuracy_score(g.y_reference_LOSO,g.pred_label),
                        auc_reference_LOSO=roc_auc_score(g.y_reference_LOSO,g.pred_prob),**stat))
    if predictions:engine.csv_write(output/'subjects_PROGRESS.csv',predictions)
    if metrics:
        engine.csv_write(output/'split_metrics_PROGRESS.csv',metrics)
        m=pd.DataFrame(metrics);pred=pd.DataFrame(predictions);summary=[]
        for keys,g in m.groupby(['task','model','source'],sort=False):
            task,model,source=keys
            people=pred[pred.task.eq(task)&pred.model.eq(model)&pred.source.eq(source)]
            summary.append(dict(task=task,model=model,source=source,
                complete_splits=len(g),expected_splits=protocol['splits'],
                unique_test_subjects=people.Subject.nunique(),test_observations=len(people),
                balanced_accuracy_mean=g.balanced_accuracy.mean(),
                balanced_accuracy_sd_descriptive=g.balanced_accuracy.std(ddof=1),
                auc_mean=g.auc.mean(),
                balanced_accuracy_reference_LOSO_mean=g.balanced_accuracy_reference_LOSO.mean(),
                auc_reference_LOSO_mean=g.auc_reference_LOSO.mean(),
                label_changes_vs_LOSO=int(g.label_changes_vs_LOSO.sum())))
        engine.csv_write(output/'summary_PROGRESS.csv',summary)
        print(pd.DataFrame(summary).to_string(index=False),flush=True)
        original_metrics=Path(protocol['input_run'])/'metrics_COMPLETE_MODELS.csv'
        if original_metrics.exists():
            old=pd.read_csv(original_metrics)
            if old.duplicated(['task','model','source']).any():raise ValueError('Riepilogo LOSO ambiguo.')
            old=old[['task','model','source','balanced_accuracy','auc']].rename(columns={
                'balanced_accuracy':'LOSO_balanced_accuracy','auc':'LOSO_auc'})
            comparison=pd.DataFrame(summary).merge(old,on=['task','model','source'],validate='one_to_one')
            comparison['complete']=comparison.complete_splits.eq(protocol['splits'])
            # AUC on six-person subsets has a different set of rank pairs from
            # the pooled 18-person LOSO AUC: no inferential difference is claimed.
            comparison['delta_BA_reference_descriptive']=np.where(comparison.complete,
                comparison.balanced_accuracy_reference_LOSO_mean-comparison.LOSO_balanced_accuracy,np.nan)
            engine.csv_write(output/'comparison_with_LOSO.csv',comparison)
    print(f'Split completi: {len(metrics)}/{len(protocol["tasks"])*len(protocol["models"])*len(protocol["sources"])*protocol["splits"]}',flush=True)


def main():
    from models.benchmark_registry import MODEL_NAMES,DEFAULT_OPTIONS,make_benchmark_model
    from analysis.task_reader_network import model_source_hashes
    from download_zuco2 import download_lock
    import torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-run',type=Path,default=ROOT/'runs/zuco2_whole_reading_v2')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/zuco2_random_subject_splits_v1')
    parser.add_argument('--tasks',nargs='+',choices=['NR','TSR'],default=['NR','TSR'])
    parser.add_argument('--models',nargs='+',choices=MODEL_NAMES,default=MODEL_NAMES)
    parser.add_argument('--sources',nargs='+',choices=['eeg','noise'],default=['eeg','noise'])
    parser.add_argument('--splits',type=int,default=10)
    parser.add_argument('--test-fraction',type=float,default=.3)
    parser.add_argument('--seed',type=int,default=42,help='Seed del piano di split; training usa il seed immutato dell’engine per indice split.')
    parser.add_argument('--max-hours',type=float,default=0,help='0=nessun limite di training.')
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--report',action='store_true')
    args=parser.parse_args()
    if (args.splits<1 or not 0<args.test_fraction<.6 or not np.isfinite(args.max_hours)
            or args.max_hours<0 or any(len(v)!=len(set(v)) for v in [args.tasks,args.models,args.sources])):
        parser.error('Richiesti splits>=1, 0<test-fraction<0.6, max-hours>=0 e selezioni univoche.')
    original=args.input_run.resolve();output=args.output.resolve()
    if original==output or original in output.parents or output in original.parents:
        parser.error('Output nuova e separata dalla run LOSO.')
    if args.report:
        summarize(output,read_json(output/'protocol.json'));return
    old=read_json(original/'protocol.json')
    if (old['dataset']!='ZuCo2.0 OSF 2urht' or old['validation']!='LOSO'
            or old['script_sha256']!=engine.sha(Path(engine.__file__))
            or old['models_sha256']!=model_source_hashes(ROOT)):
        raise ValueError('Engine/modelli diversi dalla run LOSO. Ripristinare le versioni originali, non cambiare gli hash.')
    params={(r['task'],r['model']):SimpleNamespace(**r) for r in old['frozen_parameters']}
    if not set(args.tasks).issubset(old['tasks']) or not set(args.models).issubset(old['models']) or not set(args.sources).issubset(old['sources']):
        raise ValueError('Task/modelli/sorgenti assenti dalla run originale.')
    output.mkdir(parents=True,exist_ok=True)
    with download_lock(output):
        protocol=dict(version='random_subject_splits_v1',script_sha256=engine.sha(Path(__file__)),
            input_run=str(original),
            original_protocol_sha256=engine.sha(original/'protocol.json'),
            engine_sha256=engine.sha(Path(engine.__file__)),models_sha256=model_source_hashes(ROOT),
            tasks=args.tasks,models=args.models,sources=args.sources,splits=args.splits,
            test_fraction=args.test_fraction,split_seed=args.seed,batch_size=16,
            target='fast >= training-subject median WPM; same rule as LOSO, threshold changes with training group',
            allocation='unique stratified random subject splits; both training-relative test classes required',
            aggregation='mean windows per sentence then sentences per subject',
            inference='descriptive repeated holdout; overlapping splits are not independent subjects')
        bound=output/'protocol.json'
        if bound.exists() and read_json(bound)!=protocol:raise ValueError('Configurazione cambiata: nuova --output richiesta.')
        engine.json_write(bound,protocol)
        remaining=math.inf if args.max_hours==0 else args.max_hours*3600
        try:
            for task in args.tasks:
                arrays,groups,profiles,cfg,binding=read_inputs(original,task,args.sources)
                graph,graph_hash=graph_for(original,task,cfg,args.models)
                plan=make_plan(profiles,args.splits,args.test_fraction,args.seed)
                folder=output/task;folder.mkdir(exist_ok=True)
                identity=dict(inputs=binding,graph_sha256=graph_hash,plan=plan)
                path=folder/'input_binding.json'
                if path.exists() and read_json(path)!=identity:raise ValueError('Input/piano cambiato: nuova output.')
                engine.json_write(path,identity)
                engine.csv_write(folder/'split_plan.csv',[dict(split=r['split'],threshold_wpm=r['threshold_wpm'],train_subjects=';'.join(r['train_subjects']),test_subjects=';'.join(r['test_subjects'])) for r in plan])
                counts=pd.Series([s for r in plan for s in r['test_subjects']]).value_counts()
                engine.csv_write(folder/'test_coverage.csv',[dict(Subject=s,times_test=int(counts.get(s,0))) for s in profiles.Subject])
                print(task, len(profiles),'persone;',len(plan[0]['train_subjects']),'training,',len(plan[0]['test_subjects']),'test;',args.splits,'split; persone test coperte',len(counts),flush=True)
                if args.plan_only:
                    del arrays,groups;gc.collect();continue
                deadline=time.monotonic()+remaining
                for model in args.models:
                    probe=make_benchmark_model(model,105,250,DEFAULT_OPTIONS.get(model,{}),graph)
                    logits,_=probe(torch.randn(2,105,250));torch.nn.functional.cross_entropy(logits,torch.tensor([0,1])).backward()
                    if not torch.isfinite(logits).all():raise ValueError('Preflight non finito.')
                    del probe
                    for source in args.sources:
                        for split in plan:
                            run=folder/f'{model}_{source}'/f'split_{split["split"]:03d}';run.mkdir(parents=True,exist_ok=True)
                            first=split['test_subjects'][0];checkpoint=run/f'{first}.pt'
                            trained=run/f'{first}_COMPLETE.json';complete=run/'COMPLETE.json'
                            if complete.exists():
                                saved=read_json(complete)
                                if engine.sha(checkpoint)!=saved['checkpoint_sha256']:raise ValueError('Checkpoint modificato.')
                                if engine.sha(trained)!=saved['training_completion_sha256']:raise ValueError('Record training modificato.')
                                print('GIA COMPLETO:',task,model,source,split['split'],flush=True);continue
                            if not trained.exists():
                                if time.monotonic()>=deadline:raise engine.BudgetExpired()
                                subset=profiles[profiles.Subject.isin([*split['train_subjects'],first])].copy()
                                print('TRAIN SPLIT',task,model,source,split['split'],'test:',split['test_subjects'],flush=True)
                                engine.run_fold(arrays,groups,subset,model,source,first,params[task,model],graph,run,
                                    SimpleNamespace(epoch_cap=100,batch_size=16),deadline,split['split']-1)
                            saved=read_json(trained)
                            if engine.sha(checkpoint)!=saved['checkpoint_sha256']:raise ValueError('Checkpoint training alterato.')
                            rows=evaluate_group(checkpoint,arrays,groups,profiles,split,model,source,graph)
                            engine.json_write(complete,dict(predictions=rows,checkpoint_sha256=engine.sha(checkpoint),training_completion_sha256=engine.sha(trained)))
                            summarize(output,protocol)
                remaining=max(0,deadline-time.monotonic())
                del arrays,groups;gc.collect()
            engine.json_write(output/'status.json',dict(state='planned' if args.plan_only else 'complete'))
        except engine.BudgetExpired:
            engine.json_write(output/'status.json',dict(state='budget_reached'))
            print('Budget raggiunto. Rilanciare lo stesso comando.',flush=True)
        except BaseException as exc:
            engine.json_write(output/'status.json',dict(state='interrupted',reason=str(exc)))
            raise
        finally:summarize(output,protocol)


if __name__=='__main__':main()
