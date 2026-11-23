#!/usr/bin/env python3
"""Check, then explicitly run the fixed 9-model x 3-task x 2-source benchmark.

Default is technical checks only. Does not change frozen preparation/training
modules, model parameters, labels, thresholds or data manifests.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
TASKS=['SR','NR','TSR']
EXPECTED_MODELS=['EEGNet','EEGConformer','EEGGCN','EEG_GCN','EEG_GCN_v2','EEG_GCN_v3','EEG_GCN_v4','BrainFormer','TCFormer']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def known_hashes(project):
    graphs=set();tcformer=set()
    for path in (project/'runs').glob('*/method.json'):
        data=json.loads(path.read_text())
        if data.get('graph_sha256'):graphs.add(data['graph_sha256'])
        value=data.get('source_sha256',{}).get('tcformer/tcformer.py')
        if value:tcformer.add(value)
    return graphs,tcformer


def restore_tcformer(project):
    """Restore only if the existing file exactly matches a recorded old run."""
    target=project/'tcformer/tcformer.py'
    if target.is_file():return False
    _,expected=known_hashes(project)
    candidates=[project/'models/tcformer.py',project/'old/models/tcformer.py',project/'old/tcformer/tcformer.py']
    source=next((p for p in candidates if p.is_file() and sha(p) in expected),None)
    if source is None:
        raise ValueError('TCFormer: nessun file locale corrisponde agli hash delle run precedenti. Nessun modello modificato.')
    init=target.parent/'__init__.py'
    if init.exists() and init.read_bytes()!=b'':
        raise ValueError('Package tcformer esistente con __init__ non vuoto: controllare prima di intervenire.')
    target.parent.mkdir(exist_ok=True)
    shutil.copy2(source,target)
    if not init.exists():init.write_bytes(b'')
    audit=project/'runs/tcformer_layout_restoration.json'
    audit.write_text(json.dumps(dict(source=str(source.relative_to(project)),restored=str(target.relative_to(project)),sha256=sha(target),verification='exact hash recorded by an existing method.json'),indent=2))
    print('TCFormer ripristinato dalla copia originale verificata:',source,flush=True)
    return True


def find_graph(project,configs,explicit=None):
    from analysis.zuco_three_tasks import checked_graph
    if explicit:
        path=Path(explicit).resolve()
        for cfg in configs.values():checked_graph(path,cfg)
        return path
    expected,_=known_hashes(project)
    candidates=[]
    for path in project.rglob('*.csv'):
        if not any(word in path.name.lower() for word in ['channel','montage','graph','map','electrode']):continue
        if sha(path) not in expected:continue
        try:
            for cfg in configs.values():checked_graph(path,cfg)
        except (ValueError,KeyError):continue
        candidates.append(path)
    if not candidates:
        raise FileNotFoundError('Mappa verificata non trovata. Indicare --graph-csv con il CSV usato in precedenza; non verrà inventato un grafo.')
    return sorted(candidates,key=lambda p:(len(p.parts),str(p)))[0]


def completed(project,output,model,source,profiles,config,graph_context=None):
    """Validate existing complete predictions; never relabel or rewrite them."""
    import numpy as np
    import pandas as pd
    from analysis.task_reader_network import model_source_hashes,graph_digest
    from models.benchmark_registry import GRAPH_MODELS,DEFAULT_OPTIONS
    folder=output/f'{model}_{source}'
    if not (folder/'status.json').is_file() or json.loads((folder/'status.json').read_text()).get('state')!='complete':return False
    required=['predictions_COMPLETE.csv','metrics_COMPLETE.csv','config.json']
    if not all((folder/f).is_file() for f in required):return False
    cfg=json.loads((folder/'config.json').read_text())
    checks={'data_sha256':sha(output/'data_config.json'),
            'runner_sha256':sha(project/'analysis/task_reader_network.py'),
            'registry_sha256':sha(project/'models/benchmark_registry.py'),
            'model_sha256':sha(project/'models/model_single_fixation.py')}
    for key,value in checks.items():
        if cfg.get(key)!=value:raise ValueError(f'Run completa con codice/dati diversi: {folder} ({key}). Non viene sovrascritta.')
    for relative,value in cfg.get('helper_sha256',{}).items():
        if sha(project/relative)!=value:raise ValueError(f'Helper cambiato: {relative}')
    current=model_source_hashes(project);previous=cfg.get('model_sources',{})
    if not previous:raise ValueError('Run completa senza provenienza dei modelli: '+str(folder))
    if any(current.get(k)!=v for k,v in previous.items()):raise ValueError('Sorgenti dei modelli modificati: '+str(folder))
    additions=set(current)-set(previous)
    _,expected_tc=known_hashes(project)
    for name in additions:
        allowed=(name in {'tcformer/tcformer.py','models/tcformer.py'} and current[name] in expected_tc) or (
            name=='tcformer/__init__.py' and current[name]==hashlib.sha256(b'').hexdigest())
        if not allowed:raise ValueError('Nuove sorgenti non riconosciute: '+name)
    if cfg.get('source')!=source or cfg.get('model')!=model:raise ValueError('Run modello/sorgente diversa.')
    expected_protocol=dict(seed=42,max_epochs=100,patience=15,inner_folds=3,batch=16,learning_rates=[.001,.0003],model_options=DEFAULT_OPTIONS.get(model,{}))
    if any(cfg.get(k)!=v for k,v in expected_protocol.items()):
        raise ValueError('Protocollo della run completa diverso.')
    if model in GRAPH_MODELS and cfg.get('graph_sha256')!=graph_digest(graph_context):
        raise ValueError('Grafo diverso nella run completa: '+str(folder))
    pred=pd.read_csv(folder/'predictions_COMPLETE.csv')
    reference=profiles.set_index('Subject').reading_wpm;names=set(reference.index)
    if len(pred)!=len(names) or pred.Subject.duplicated().any() or set(pred.Subject)!=names:
        raise ValueError('Predizioni complete non coerenti con la coorte.')
    for row in pred.itertuples():
        threshold=float(reference.drop(row.Subject).median())
        if (row.model!=model or set(row.train_subjects.split(';'))!=names-{row.Subject}
            or not np.isclose(row.reading_wpm,reference[row.Subject])
            or not np.isclose(row.threshold_wpm,threshold)
            or row.y_true!=int(reference[row.Subject]>=threshold)
            or not np.isfinite(row.pred_prob) or not 0<=row.pred_prob<=1
            or row.pred_label!=int(row.pred_prob>=.5)
            or not (folder/f'{model}_heldout_{row.Subject}.pt').is_file()):
            raise ValueError('Predizione/checkpoint incompatibili nella run completa: '+str(folder))
    return True


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,default=ROOT)
    p.add_argument('--graph-csv',type=Path)
    p.add_argument('--restore-tcformer',action='store_true',help='Restore layout only from a byte-identical recorded original')
    p.add_argument('--run',action='store_true',help='Start/resume all 54 jobs only after every model passes preflight')
    args=p.parse_args(argv);project=args.project.resolve();sys.path.insert(0,str(project))
    import pandas as pd
    from analysis.zuco_three_tasks import prepare_task,checked_graph,run_one
    from analysis.benchmark_reporting import report
    from models.benchmark_registry import MODEL_NAMES,DEFAULT_OPTIONS,preflight_models
    if MODEL_NAMES!=EXPECTED_MODELS:raise ValueError('Registro diverso dalle nove architetture concordate.')
    configs={}
    for task in TASKS:
        path=project/'runs'/f'three_tasks_{task}_v1/data_config.json'
        if not path.is_file():raise FileNotFoundError('Preparare prima la task: '+str(path))
        cfg=json.loads(path.read_text())
        if cfg['task']!=task or cfg['fs']!=500 or cfg['length']!=250 or cfg['count']!=2:
            raise ValueError('Protocollo input diverso per '+task)
        if cfg['preparer_sha256']!=sha(project/'analysis/zuco_three_tasks.py'):
            raise ValueError('Preparatore diverso dagli input '+task+'; non modificare i manifest.')
        configs[task]=cfg
        print(f'{task}: {len(cfg["common_keys"])} testi comuni',flush=True)
    graph_path=find_graph(project,configs,args.graph_csv)
    print('Mappa verificata:',graph_path,flush=True)
    if args.restore_tcformer:restore_tcformer(project)
    graph=checked_graph(graph_path,configs['SR'])
    readiness=preflight_models(channels=105,samples=250,graph_context=graph,options_by_model=DEFAULT_OPTIONS)
    folder=project/'reports/latest';folder.mkdir(parents=True,exist_ok=True)
    readiness.to_csv(folder/'all_tasks_preflight.csv',index=False)
    print(readiness.to_string(index=False),flush=True)
    if not readiness.status.eq('ready').all():
        print('Nessun nuovo training avviato: risolvere i modelli not_ready.',flush=True)
        return 2
    if not args.run:
        print('Controlli completati. Piano: 9 modelli x 3 task x EEG/rumore = 54 run. Per iniziare: aggiungere --run.',flush=True)
        return 0
    plan=dict(tasks=TASKS,models=MODEL_NAMES,sources=['eeg','noise'],seed=42,max_epochs=100,patience=15,
              graph_sha256=sha(graph_path),data_sha256={t:sha(project/'runs'/f'three_tasks_{t}_v1/data_config.json') for t in TASKS},
              model_sources=__import__('analysis.task_reader_network',fromlist=['model_source_hashes']).model_source_hashes(project),
              runner_sha256=sha(project/'analysis/task_reader_network.py'))
    plan_path=project/'runs/all_tasks_benchmark_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:raise ValueError('Piano già avviato con configurazione diversa: non modificato.')
    plan_path.write_text(json.dumps(plan,indent=2))
    for task in TASKS:
        output=project/'runs'/f'three_tasks_{task}_v1'
        signals,profiles,cfg=prepare_task(project,task,output)
        for model in MODEL_NAMES:
            for source in ['eeg','noise']:
                if completed(project,output,model,source,profiles,cfg,graph):
                    print(f'GIA COMPLETO: {task}/{model}/{source}',flush=True);continue
                print(f'AVVIO/RIPRESA: {task}/{model}/{source}',flush=True)
                try:run_one(signals,profiles,cfg,output,model,source,graph_path)
                finally:report(project)
        del signals,profiles
        gc.collect()
    report(project)
    print('Benchmark completato: controllare metrics.csv e all_tasks_preflight.csv.',flush=True)
    return 0

if __name__=='__main__':raise SystemExit(main())
