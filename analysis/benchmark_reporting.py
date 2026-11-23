"""Read-only aggregation of complete reader predictions; no fitting or pooling of runs."""
from pathlib import Path
import hashlib
import html
import json
import re

import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.metrics import accuracy_score,balanced_accuracy_score,roc_auc_score,f1_score,cohen_kappa_score,confusion_matrix

PREFIXES=('three_tasks_','physical_windows_','nested_training_','nested_trainig_','all_models_','transfer_')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def metadata(project,path):
    relative=path.relative_to(project/'runs');top=relative.parts[0]
    task_match=re.search(r'(?:^|_)(SR|NR|TSR)(?:_|$)',top)
    task=task_match.group(1) if task_match else 'unknown'
    configs={}
    for parent in [path.parent,path.parent.parent,project/'runs'/top]:
        for filename in ['data_config.json','config.json','method.json']:
            p=parent/filename
            if p.is_file():configs[str(p.relative_to(project))]=json.loads(p.read_text())
    representation=('whole_reading_1s_features' if path.parent.name=='whole_reading' else
                    'physical_2x0.5s' if top.startswith(('three_tasks_','physical_windows_')) else
                    'transfer_fixed_windows' if top.startswith('transfer_') else
                    'legacy_fixed_epochs' if top.startswith('all_models_') else 'legacy_nested')
    source=None
    for cfg in configs.values():
        if cfg.get('source') in ('eeg','noise'):source=cfg['source'];break
    if source is None:source='noise' if path.parent.name.endswith('_noise') else 'eeg'
    if top.startswith('transfer_'):
        task=next((v['target_task'] for v in configs.values() if 'target_task' in v),task)
    cohort_config=next((v for k,v in configs.items() if k.endswith('/data_config.json')),None)
    text_hash=None
    if cohort_config and 'common_keys' in cohort_config:
        text_hash=hashlib.sha256(json.dumps(sorted(cohort_config['common_keys'])).encode()).hexdigest()
    protocol_hash=hashlib.sha256(json.dumps(configs,sort_keys=True).encode()).hexdigest() if configs else None
    return dict(task=task,representation=representation,source=source,
                run_path=str(path.parent.relative_to(project)),
                protocol_hash=protocol_hash,text_set_hash=text_hash)


def report(project,output=None,include_legacy=True):
    project=Path(project).resolve();output=Path(output or project/'reports/latest').resolve()
    output.mkdir(parents=True,exist_ok=True)
    files=[]
    for run in sorted((project/'runs').iterdir()):
        if not run.is_dir() or not run.name.startswith(PREFIXES):continue
        if not include_legacy and not run.name.startswith(('three_tasks_','transfer_')):continue
        for name in ['predictions_COMPLETE.csv','classical_predictions.csv']:
            files.extend(run.rglob(name))
    subjects=[];metrics=[];issues=[];inventory=[]
    for path in sorted(set(files)):
        if any(p.startswith(('perm_','cache_')) for p in path.relative_to(project/'runs').parts):continue
        try:
            status_path=path.parent/'status.json'
            if status_path.is_file() and json.loads(status_path.read_text()).get('state')!='complete':
                raise ValueError('Run non completa secondo status.json')
            frame=pd.read_csv(path);info=metadata(project,path)
            file_metrics=[];file_subjects=[]
            needed={'Subject','y_true','pred_prob','pred_label'}
            if not needed.issubset(frame):raise ValueError(f'Colonne mancanti: {needed-set(frame)}')
            frame=frame.rename(columns={'wpm':'reading_wpm','threshold':'threshold_wpm'})
            if 'model' not in frame:frame['model']='LogReg_global_fixed_legacy'
            if 'source' not in frame:frame['source']=info['source']
            for (model,source),g in frame.groupby(['model','source'],sort=False):
                g=g.copy().sort_values('Subject')
                if g.Subject.isna().any() or g.Subject.duplicated().any():
                    raise ValueError(f'{model}/{source}: attesa una previsione per persona; duplicati o ID mancanti')
                numeric=g[['y_true','pred_prob','pred_label']].to_numpy(float)
                if not np.isfinite(numeric).all():raise ValueError('Predizioni non finite')
                if not set(g.y_true).issubset({0,1}) or not set(g.pred_label).issubset({0,1}):raise ValueError('Classi non binarie')
                if not g.pred_prob.between(0,1).all():raise ValueError('Probabilità fuori [0,1]')
                if 'train_subjects' in g:
                    for row in g.itertuples():
                        if not isinstance(row.train_subjects,str) or row.Subject in row.train_subjects.split(';'):
                            raise ValueError('Soggetto test presente nel training o lista training assente')
                p=g.pred_prob.to_numpy(float);both=g.y_true.nunique()==2
                entropy=-(xlogy(p,p)+xlogy(1-p,1-p))
                experiment=f'{info["run_path"]}::{model}::{source}'
                cohort=hashlib.sha256(json.dumps(g.Subject.tolist()).encode()).hexdigest()
                base={**info,'model':model,'source':source,'experiment':experiment,'cohort_hash':cohort}
                row={**base,'n_subjects':len(g),'correct_subjects':int((g.y_true==g.pred_label).sum()),
                     'accuracy':accuracy_score(g.y_true,g.pred_label),
                     'balanced_accuracy':balanced_accuracy_score(g.y_true,g.pred_label) if both else np.nan,
                     'auc':roc_auc_score(g.y_true,p) if both else np.nan,
                     'f1_fast':f1_score(g.y_true,g.pred_label,zero_division=0),
                     'f1_weighted':f1_score(g.y_true,g.pred_label,average='weighted',zero_division=0),
                     'cohen_kappa':cohen_kappa_score(g.y_true,g.pred_label) if both else np.nan,
                     'entropy_mean_nats':float(entropy.mean()),
                     'entropy_std_subjects_nats':float(entropy.std(ddof=1)) if len(g)>1 else np.nan,
                     'confusion_matrix':json.dumps(confusion_matrix(g.y_true,g.pred_label,labels=[0,1]).tolist())}
                if 'baseline_label' in g:
                    row['baseline_accuracy']=accuracy_score(g.y_true,g.baseline_label)
                    row['baseline_balanced_accuracy']=balanced_accuracy_score(g.y_true,g.baseline_label) if both else np.nan
                file_metrics.append(row)
                for subject in g.to_dict('records'):
                    file_subjects.append({**subject,**base,
                        'true_reader':'veloce' if subject['y_true'] else 'lento',
                        'predicted_reader':'veloce' if subject['pred_label'] else 'lento',
                        'correct':int(subject['y_true']==subject['pred_label'])})
            metrics.extend(file_metrics);subjects.extend(file_subjects)
            inventory.append(dict(file=str(path.relative_to(project)),sha256=digest(path),rows=len(frame)))
        except (ValueError,KeyError,TypeError,json.JSONDecodeError,pd.errors.EmptyDataError) as exc:
            issues.append(dict(file=str(path.relative_to(project)),reason=str(exc)))
    metric_table=pd.DataFrame(metrics);subject_table=pd.DataFrame(subjects)
    metric_columns=['task','representation','model','source','n_subjects','correct_subjects','accuracy','balanced_accuracy','auc','f1_fast','f1_weighted','cohen_kappa','run_path','experiment','protocol_hash','text_set_hash','cohort_hash']
    if metric_table.empty:metric_table=pd.DataFrame(columns=metric_columns)
    if subject_table.empty:subject_table=pd.DataFrame(columns=['Subject','task','model','source','experiment','correct'])
    metric_table.to_csv(output/'metrics.csv',index=False)
    subject_table.to_csv(output/'subjects.csv',index=False)
    wide=(subject_table.pivot(index='Subject',columns='experiment',values='correct')
          if not subject_table.empty else pd.DataFrame())
    wide.to_csv(output/'subjects_correct_matrix.csv')
    pd.DataFrame(issues,columns=['file','reason']).to_csv(output/'report_issues.csv',index=False)
    (output/'inputs_manifest.json').write_text(json.dumps(inventory,indent=2))
    (output/'README.txt').write_text(
        'Ogni riga metrics.csv è una run/modello/sorgente distinta. Non sono pooled risultati di protocolli diversi.\n'
        'subjects.csv: una previsione per persona e per esperimento; correct è 0/1, non una accuracy su più prove indipendenti.\n'
        'subjects_correct_matrix.csv: confronto degli esiti individuali. Nessuna media tra task/modelli come nuova stima indipendente.\n'
        'I report leggono solo file completi riconosciuti, non le permutazioni o i checkpoint progressivi.\n'
        'Controllare report_issues.csv: gli esperimenti non validi sono esclusi e segnalati. Nessun p-value calcolato.\n')
    show=[c for c in metric_columns[:12]+['run_path'] if c in metric_table]
    individual=[c for c in ['task','representation','model','source','Subject','reading_wpm','threshold_wpm','true_reader','predicted_reader','pred_prob','correct','run_path'] if c in subject_table]
    page='''<!doctype html><meta charset="utf-8"><title>Benchmark EEG e velocità</title>
<style>body{font:15px system-ui;margin:28px;color:#17212b}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:right}th{background:#edf2f5;position:sticky;top:0}.scroll{overflow:auto;max-height:65vh}input{padding:10px;width:360px}h1{font-size:25px}p{max-width:1000px}</style>
<h1>EEG → lettore lento/veloce</h1><p>Una riga per esperimento. I protocolli restano separati.
Per persona, corretto = 1 ed errato = 0; l'accuracy riguarda il gruppo. Nessun p-value neurale.</p>
<input id="search" placeholder="Filtra task, modello, soggetto o run" oninput="document.querySelectorAll('tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(this.value.toLowerCase()))">
<h2>Metriche per esperimento</h2><div class="scroll">'''
    page+=metric_table[show].to_html(index=False,float_format=lambda x:f'{x:.4f}')+'</div><h2>Predizioni individuali</h2><div class="scroll">'
    page+=subject_table[individual].to_html(index=False,float_format=lambda x:f'{x:.4f}')+'</div>'
    if issues:page+='<p>File esclusi dal report: '+html.escape(str(len(issues)))+'. Controllare report_issues.csv.</p>'
    (output/'report.html').write_text(page)
    print(f'Report: {output}\nEsperimenti: {len(metric_table)}; predizioni individuali: {len(subject_table)}; file esclusi: {len(issues)}')
    if not metric_table.empty:
        print(metric_table[['task','representation','model','source','correct_subjects','n_subjects','accuracy','balanced_accuracy','auc']].to_string(index=False))
    return metric_table,subject_table
