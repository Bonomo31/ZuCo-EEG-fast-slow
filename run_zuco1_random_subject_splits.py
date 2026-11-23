#!/usr/bin/env python3
"""ZuCo1 repeated subject holdout: 8 training / 4 test, whole-reading EEG.

Inner selection uses the original two-window inputs of the EIGHT training
people only (same representation used to select the previous whole-reading
LOSO hyperparameters). The outer refit/test covers the entire reading.
EEG and matched noise share EEG-selected hyperparameters for each split.
Never reads old test scores to select a configuration. Never changes LOSO runs.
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
from sklearn.model_selection import StratifiedKFold

import run_zuco2_whole_reading as engine
import run_zuco2_random_subject_splits as common

ROOT=Path(__file__).resolve().parent


def load_inputs(compact_root,whole_root,task,sources):
    folder=compact_root/f'three_tasks_{task}_v1';cache=whole_root/task/'windows'
    provenance=whole_root/task/'protocol.json'
    required=[folder/n for n in ['data_config.json','manifest.csv','reader_profiles.csv']]+[provenance]
    missing=[str(p) for p in required if not p.is_file()]
    if missing:raise FileNotFoundError('Input ZuCo1 mancanti: '+', '.join(missing))
    cfg=common.read_json(folder/'data_config.json')
    profiles=pd.read_csv(folder/'reader_profiles.csv').sort_values('Subject').reset_index(drop=True)
    manifest=pd.read_csv(folder/'manifest.csv').sort_values(['Subject','sentence_key'])
    if (cfg['task']!=task or cfg['fs']!=500 or len(cfg['channel_labels'])!=105
            or len(profiles)!=12 or profiles.Subject.nunique()!=12
            or set(profiles.Subject)!=set(manifest.Subject)):
        raise ValueError('Coorte/configurazione ZuCo1 non corrispondente.')
    required=[folder/'inputs'/f'{s}.npz' for s in profiles.Subject]
    required += [cache/f'{s}_{src}.npy' for s in profiles.Subject for src in [*sources,'groups']]
    required += [cache/f'{s}_COMPLETE.json' for s in profiles.Subject]
    missing=[str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Cache necessarie assenti (nessun training avviato):\n'+'\n'.join(missing[:20])+
            '\nLe inputs/*.npz sono le due finestre, non sostituiscono la cache windows dell’intera lettura.\n'
            'Indicare --whole-root se spostata. Se cancellata, serve ricostruirla dai MATLAB originali.')
    recorded=cfg['input_sha256']
    for name in ['manifest.csv','reader_profiles.csv']:
        if name not in recorded or engine.sha(folder/name)!=recorded[name]:
            raise ValueError('Manifest/profili originali modificati: '+name)
    old=common.read_json(provenance)
    for key,name in [('original_config_sha256','data_config.json'),
                     ('manifest_sha256','manifest.csv'),('profiles_sha256','reader_profiles.csv')]:
        if old.get(key)!=engine.sha(folder/name):
            raise ValueError('La cache intera lettura proviene da input diversi: '+name)
    arrays,groups,short={}, {}, {}
    identity=dict(config_sha256=engine.sha(folder/'data_config.json'),
                  whole_protocol_sha256=engine.sha(provenance),
                  manifest_sha256=recorded['manifest.csv'],profiles_sha256=recorded['reader_profiles.csv'],subjects={})
    for subject in profiles.Subject:
        rows=manifest[manifest.Subject.eq(subject)]
        if (rows.sentence_key.duplicated().any() or set(rows.sentence_key)!=set(cfg['common_keys'])
                or not np.isclose(profiles.set_index('Subject').loc[subject,'reading_wpm'],
                                  60*rows.word_count.sum()/rows.duration_s.sum())):
            raise ValueError('Testi o WPM non coerenti: '+subject)
        npz=folder/'inputs'/f'{subject}.npz';key=str(npz.relative_to(folder))
        if key not in recorded or engine.sha(npz)!=recorded[key]:
            raise ValueError('Input compatto modificato: '+str(npz))
        with np.load(npz,allow_pickle=False) as saved:
            x=saved['eeg']
            if x.shape!=(2*len(rows),105,250) or not np.isfinite(x).all():
                raise ValueError('Forma/valori delle due finestre non validi.')
            short[subject,'eeg']=x.astype('float32',copy=False)
        done=cache/f'{subject}_COMPLETE.json';digests=common.read_json(done)
        for src in [*sources,'groups']:
            if engine.sha(cache/f'{subject}_{src}.npy')!=digests[src]:
                raise ValueError('Cache intera lettura modificata: '+subject+'/'+src)
        expected=np.repeat(np.arange(len(rows)),[
            len(engine.starts_for(int(round(d*500))+1)) for d in rows.duration_s])
        g=np.load(cache/f'{subject}_groups.npy',allow_pickle=False)
        if not np.array_equal(g,expected):raise ValueError('Gruppi intera lettura non corrispondenti.')
        groups[subject]=g
        for src in sources:
            x=np.load(cache/f'{subject}_{src}.npy',mmap_mode='r',allow_pickle=False)
            if x.shape!=(len(g),105,250) or x.dtype!=np.dtype('float32'):
                raise ValueError('Formato finestre intera lettura non valido.')
            arrays[subject,src]=x
        identity['subjects'][subject]=dict(compact_sha256=recorded[key],whole_completion_sha256=engine.sha(done))
    return arrays,groups,short,profiles,cfg,identity


def inner_selection(short,profiles,split,model_name,graph,folder,max_epochs=100,patience=15,deadline=math.inf):
    """Three inner subject folds, entirely inside the eight outer train IDs."""
    import torch
    from torch.utils.data import DataLoader,TensorDataset
    from models.benchmark_registry import make_benchmark_model,DEFAULT_OPTIONS
    from run_waveform_readers import NonSingletonBatches
    train_ids=split['train_subjects'];test_ids=set(split['test_subjects'])
    assert set(train_ids).isdisjoint(test_ids)
    ref=profiles.set_index('Subject').reading_wpm
    allocation=(ref.loc[train_ids]>=ref.loc[train_ids].median()).astype(int)
    if allocation.value_counts().min()<3:raise ValueError('Impossibile stratificare tre fold interni.')
    folds=list(StratifiedKFold(3,shuffle=True,random_state=42).split(train_ids,allocation))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results=[];candidates=[]
    for lr in [.001,.0003]:
        for inner,(tr,va) in enumerate(folds):
            fitting=[train_ids[i] for i in tr];validation=[train_ids[i] for i in va]
            assert test_ids.isdisjoint(fitting+validation)
            done=folder/f'inner_lr{lr}_fold{inner+1}_COMPLETE.json'
            if done.exists():
                row=common.read_json(done)
                if row['training_subjects']!=fitting or row['validation_subjects']!=validation or row['lr']!=lr:
                    raise ValueError('Selezione interna incompatibile.')
                results.append(row);continue
            if time.monotonic()>=deadline:raise engine.BudgetExpired()
            seed=42+100*(split['split']-1)+inner
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
            short_groups={s:np.repeat(np.arange(len(short[s,'eeg'])//2),2) for s in fitting}
            mean,std=engine.scaler(short,short_groups,fitting,'eeg')
            cutoff=float(ref.loc[fitting].median())
            y_by={s:int(ref[s]>=cutoff) for s in fitting}
            x=np.concatenate([((short[s,'eeg']-mean)/std).astype('float32') for s in fitting])
            y=np.concatenate([np.full(len(short[s,'eeg']),y_by[s],dtype='int64') for s in fitting])
            counts=np.bincount(y,minlength=2)
            if counts.min()==0:raise ValueError('Training interno con una sola classe.')
            loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(y)),
                batch_sampler=NonSingletonBatches(len(y),16,torch.Generator().manual_seed(seed)))
            model=make_benchmark_model(model_name,105,250,DEFAULT_OPTIONS.get(model_name,{}),graph).to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=lr)
            criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor(len(y)/(2*counts),dtype=torch.float32,device=device))
            truth=(ref.loc[validation].to_numpy()>=cutoff).astype(int)
            best_loss=math.inf;best_epoch=0;wait=0;curves=[]
            print(f'INNER {model_name} split{split["split"]} lr={lr} fold{inner+1}',flush=True)
            for epoch in range(1,max_epochs+1):
                model.train();loss_sum=0;seen=0
                for bx,by in loader:
                    if time.monotonic()>=deadline:raise engine.BudgetExpired()
                    optimizer.zero_grad(set_to_none=True)
                    logits,_=model(bx.to(device));loss=criterion(logits,by.to(device))
                    if not torch.isfinite(loss):raise ValueError('Loss interna non finita.')
                    loss.backward();optimizer.step();loss_sum+=float(loss.detach())*len(by);seen+=len(by)
                model.eval();probabilities=[]
                with torch.no_grad():
                    for s in validation:
                        xx=((short[s,'eeg']-mean)/std).astype('float32');scores=[]
                        for j in range(0,len(xx),16):
                            logits,_=model(torch.from_numpy(xx[j:j+16]).to(device))
                            scores.extend(logits.softmax(dim=1)[:,1].cpu().tolist())
                        probabilities.append(np.mean(scores))
                prob=np.clip(probabilities,1e-7,1-1e-7)
                if not np.isfinite(prob).all():raise ValueError('Score interni non finiti.')
                val=float(-(truth*np.log(prob)+(1-truth)*np.log1p(-prob)).mean())
                curves.append(dict(epoch=epoch,training_loss=loss_sum/seen,validation_subject_loss=val))
                if val<best_loss-.0001:best_loss,best_epoch,wait=val,epoch,0
                else:wait+=1
                engine.csv_write(folder/f'inner_lr{lr}_fold{inner+1}_curves.csv',curves)
                if epoch%10==0:print(f'  epoca{epoch}: train={loss_sum/seen:.4f}, validation={val:.4f}',flush=True)
                if wait>=patience:break
            row=dict(lr=lr,inner_fold=inner+1,best_epoch=best_epoch,best_validation_loss=best_loss,
                training_subjects=fitting,validation_subjects=validation,n_validation=len(validation))
            engine.json_write(done,row);results.append(row)
            del model,optimizer,loader,x,y;gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
        subset=[r for r in results if r['lr']==lr]
        candidates.append(dict(lr=lr,validation_loss=float(np.average(
            [r['best_validation_loss'] for r in subset],weights=[r['n_validation'] for r in subset])),
            epochs=max(1,int(np.median([r['best_epoch'] for r in subset])))))
    # Tie-breaking is declared; no outer-test information is used.
    chosen=min(candidates,key=lambda r:(r['validation_loss'],r['lr']))
    engine.json_write(folder/'selection_COMPLETE.json',dict(selected=chosen,candidates=candidates,inner_results=results))
    return SimpleNamespace(learning_rate_selected=chosen['lr'],epochs_selected=chosen['epochs'])


def summarize(output,protocol):
    common.summarize(output,protocol)
    summary_path=output/'summary_PROGRESS.csv';old_path=Path(protocol['loso_summary'])
    if not summary_path.exists() or not old_path.exists():return
    old=pd.read_csv(old_path)
    if old.duplicated(['task','model','source']).any():raise ValueError('Tabella LOSO non univoca.')
    old=old[['task','model','source','balanced_accuracy','auc']].rename(columns={
        'balanced_accuracy':'LOSO_balanced_accuracy','auc':'LOSO_auc'})
    out=pd.read_csv(summary_path).merge(old,on=['task','model','source'],validate='one_to_one')
    out['complete']=out.complete_splits.eq(protocol['splits'])
    out['delta_BA_reference_descriptive']=np.where(out.complete,
        out.balanced_accuracy_reference_LOSO_mean-out.LOSO_balanced_accuracy,np.nan)
    engine.csv_write(output/'comparison_with_LOSO.csv',out)


def main():
    import torch
    from models.benchmark_registry import MODEL_NAMES,DEFAULT_OPTIONS,GRAPH_MODELS,make_benchmark_model
    from analysis.task_reader_network import model_source_hashes
    from download_zuco2 import download_lock
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compact-root',type=Path,default=ROOT/'runs')
    parser.add_argument('--whole-root',type=Path,default=ROOT/'runs/whole_sentence_pilot_v1')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/zuco1_random_subject_splits_v1')
    parser.add_argument('--loso-summary',type=Path,default=ROOT/'runs/whole_sentence_all_models_v1/comparison_COMPLETE_MODELS.csv')
    parser.add_argument('--tasks',nargs='+',choices=['SR','NR','TSR'],default=['SR','NR','TSR'])
    parser.add_argument('--models',nargs='+',choices=MODEL_NAMES,default=MODEL_NAMES)
    parser.add_argument('--sources',nargs='+',choices=['eeg','noise'],default=['eeg','noise'])
    parser.add_argument('--graph-csv',type=Path)
    parser.add_argument('--splits',type=int,default=10)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--max-epochs',type=int,default=100)
    parser.add_argument('--patience',type=int,default=15)
    parser.add_argument('--max-hours',type=float,default=0)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--report',action='store_true')
    args=parser.parse_args()
    if (args.splits<1 or args.max_epochs<1 or args.max_epochs>100 or args.patience<1
            or not np.isfinite(args.max_hours) or args.max_hours<0
            or any(len(v)!=len(set(v)) for v in [args.tasks,args.models,args.sources])):
        parser.error('Parametri numerici non validi o selezioni duplicate.')
    output=args.output.resolve();compact=args.compact_root.resolve();whole=args.whole_root.resolve()
    inputs=[whole,*[compact/f'three_tasks_{t}_v1' for t in args.tasks]]
    if any(output==p or output in p.parents or p in output.parents for p in inputs):
        parser.error('Output nuova e separata dalle cartelle di input.')
    if args.report:
        summarize(output,common.read_json(output/'protocol.json'));return
    output.mkdir(parents=True,exist_ok=True)
    with download_lock(output):
        protocol=dict(dataset='ZuCo1.0',script_sha256=engine.sha(Path(__file__)),
            engine_sha256=engine.sha(Path(engine.__file__)),common_sha256=engine.sha(Path(common.__file__)),
            model_sources=model_source_hashes(ROOT),metrics_sha256=engine.sha(ROOT/'run_waveform_readers.py'),
            # common.summarize checks this directory for an optional ZuCo2-style
            # metrics file; ZuCo1 comparison is added explicitly above instead.
            input_run=str(whole),loso_summary=str(args.loso_summary.resolve()),
            tasks=args.tasks,models=args.models,sources=args.sources,splits=args.splits,
            split_seed=args.seed,test_fraction=.3,inner_folds=3,learning_rates=[.001,.0003],
            max_epochs=args.max_epochs,patience=args.patience,seed=42,batch_size=16,
            inner_representation='original two-window EEG per common sentence; outer-training people only',
            refit_representation='whole-reading physical 0.5s windows, same engine as ZuCo2',
            hyperparameters='inner EEG selection reused for paired EEG/noise refits',
            target='fast >= median WPM of training people; cutoff may change between splits',
            aggregation='mean windows per sentence then sentences per subject',
            inference='descriptive repeated holdout, overlapping tests are not independent people')
        path=output/'protocol.json'
        if path.exists() and common.read_json(path)!=protocol:raise ValueError('Protocollo cambiato: nuova --output.')
        engine.json_write(path,protocol)
        remaining=math.inf if args.max_hours==0 else args.max_hours*3600
        try:
            for task in args.tasks:
                print('Verifica cache ZuCo1:',task,flush=True)
                arrays,groups,short,profiles,cfg,identity=load_inputs(compact,whole,task,args.sources)
                graph=None;graph_path=None
                if set(args.models)&GRAPH_MODELS:
                    graph_path,graph=engine.choose_graph(args.graph_csv,cfg['channel_labels'])
                plan=common.make_plan(profiles,args.splits,.3,args.seed)
                task_out=output/task;task_out.mkdir(exist_ok=True)
                binding=dict(inputs=identity,graph_sha256=engine.sha(graph_path) if graph_path else None,plan=plan)
                p=task_out/'input_binding.json'
                if p.exists() and common.read_json(p)!=binding:raise ValueError('Input/piano modificati.')
                engine.json_write(p,binding)
                engine.csv_write(task_out/'split_plan.csv',[dict(split=s['split'],threshold_wpm=s['threshold_wpm'],
                    train_subjects=';'.join(s['train_subjects']),test_subjects=';'.join(s['test_subjects'])) for s in plan])
                counts=pd.Series([s for split in plan for s in split['test_subjects']]).value_counts()
                engine.csv_write(task_out/'test_coverage.csv',[dict(Subject=s,times_test=int(counts.get(s,0))) for s in profiles.Subject])
                print(task,':12 persone,',len(cfg['common_keys']),'testi comuni;8 training/4 test;',len(counts),'persone coperte dal piano',flush=True)
                if args.check_only:
                    del arrays,groups,short;gc.collect();continue
                deadline=time.monotonic()+remaining
                for model in args.models:
                    probe=make_benchmark_model(model,105,250,DEFAULT_OPTIONS.get(model,{}),graph)
                    logits,_=probe(torch.randn(2,105,250));loss=torch.nn.functional.cross_entropy(logits,torch.tensor([0,1]));loss.backward()
                    if not torch.isfinite(loss):raise ValueError('Preflight non finito: '+model)
                    del probe
                    for split in plan:
                        selection_dir=task_out/'inner_selection'/model/f'split_{split["split"]:03d}'
                        selection_dir.mkdir(parents=True,exist_ok=True)
                        selected=selection_dir/'selection_COMPLETE.json'
                        if selected.exists():
                            row=common.read_json(selected)['selected']
                            prior=SimpleNamespace(learning_rate_selected=row['lr'],epochs_selected=row['epochs'])
                        else:
                            prior=inner_selection(short,profiles,split,model,graph,selection_dir,args.max_epochs,args.patience,deadline)
                        for source in args.sources:
                            run=task_out/f'{model}_{source}'/f'split_{split["split"]:03d}';run.mkdir(parents=True,exist_ok=True)
                            first=split['test_subjects'][0];checkpoint=run/f'{first}.pt'
                            trained=run/f'{first}_COMPLETE.json';complete=run/'COMPLETE.json'
                            if complete.exists():
                                saved=common.read_json(complete)
                                if (engine.sha(checkpoint)!=saved['checkpoint_sha256']
                                        or engine.sha(selected)!=saved['selection_sha256']):
                                    raise ValueError('Checkpoint/selezione modificati.')
                                print('GIA COMPLETO:',task,model,source,split['split'],flush=True);continue
                            if not trained.exists():
                                if time.monotonic()>=deadline:raise engine.BudgetExpired()
                                subset=profiles[profiles.Subject.isin([*split['train_subjects'],first])]
                                engine.run_fold(arrays,groups,subset,model,source,first,prior,graph,run,
                                    SimpleNamespace(epoch_cap=100,batch_size=16),deadline,split['split']-1)
                            if engine.sha(checkpoint)!=common.read_json(trained)['checkpoint_sha256']:
                                raise ValueError('Checkpoint training modificato.')
                            rows=common.evaluate_group(checkpoint,arrays,groups,profiles,split,model,source,graph)
                            engine.json_write(complete,dict(predictions=rows,checkpoint_sha256=engine.sha(checkpoint),selection_sha256=engine.sha(selected)))
                            summarize(output,protocol)
                remaining=max(0,deadline-time.monotonic())
                del arrays,groups,short;gc.collect()
            engine.json_write(output/'status.json',dict(state='checked' if args.check_only else 'complete'))
        except engine.BudgetExpired:
            engine.json_write(output/'status.json',dict(state='budget_reached'))
            print('Budget raggiunto. Riprendere con lo stesso comando.',flush=True)
        except BaseException as exc:
            engine.json_write(output/'status.json',dict(state='interrupted',reason=str(exc)));raise
        finally:summarize(output,protocol)


if __name__=='__main__':main()
