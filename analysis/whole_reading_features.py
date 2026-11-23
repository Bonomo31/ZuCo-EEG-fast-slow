"""Exploratory full-reading EEG summaries, on the SAME task texts/profiles.

Complete non-overlapping one-second windows; discard the final <1 s remainder.
Equal weight per window within sentence and per sentence within reader. No
number of windows, duration or WPM is a predictor. Variable window counts can
still affect estimator precision: a matched noise control remains essential.
"""
from pathlib import Path
import hashlib
import json
import gc
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter,sosfiltfilt,welch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from run_waveform_readers import classification_metrics
from analysis.task_reader_network import sha256

BANDS=[('theta',4,8),('alpha',8,13),('beta',13,30)]
COLUMNS=[f'{name}_ch{c:03}' for name,_,_ in BANDS for c in range(105)]


def sentence_features(raw):
    count=raw.shape[1]//500
    if count<1:raise ValueError('Manca una finestra completa da 1 secondo.')
    x=raw[:,:count*500].reshape(105,count,500).transpose(1,0,2)
    x=sosfiltfilt(butter(4,[1,45],btype='bandpass',fs=500,output='sos'),x,axis=-1)
    f,p=welch(x,fs=500,nperseg=500,axis=-1,detrend='constant')
    total=p[...,(f>=1)&(f<=45)].sum(axis=-1)
    valid=total>np.finfo(float).tiny
    features=[]
    for _,low,high in BANDS:
        numerator=p[...,(f>=low)&(f<high)].sum(axis=-1)
        ratio=np.divide(numerator,total,out=np.full_like(total,np.nan),where=valid)
        n=np.isfinite(ratio).sum(axis=0)
        features.extend(np.divide(np.nansum(ratio,axis=0),n,out=np.full(105,np.nan),where=n>0))
    return np.asarray(features),count


def extract_whole_features(project,task_output):
    project,task_output=Path(project),Path(task_output)
    cfg=json.loads((task_output/'data_config.json').read_text())
    destination=task_output/'whole_reading';destination.mkdir(exist_ok=True)
    identity=dict(parent_data_sha256=sha256(task_output/'data_config.json'),
                  feature_code_sha256=sha256(Path(__file__)),fs=500,length=500,
                  aggregation='mean windows per sentence, then mean common sentences per reader',
                  remainder='discard incomplete final window',bands=BANDS)
    identity=json.loads(json.dumps(identity))
    config_path=destination/'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text())!=identity:raise ValueError('Configurazione feature cambiata.')
        if (destination/'reader_features.csv').exists():
            expected=(destination/'reader_features.sha256').read_text().strip()
            if sha256(destination/'reader_features.csv')!=expected:
                raise ValueError('Feature salvate modificate/corrotte.')
            return pd.read_csv(destination/'reader_features.csv')
    manifest=pd.read_csv(task_output/'manifest.csv')
    profiles=pd.read_csv(task_output/'reader_profiles.csv')
    rows=[];diagnostics=[]
    paths={Path(v['file']).name:v for v in cfg['identities']}
    for subject in profiles.Subject:
        record=paths[f'results{subject}_{cfg["task"]}.mat'];path=project/record['file']
        if path.stat().st_size!=record['size'] or path.stat().st_mtime_ns!=record['mtime_ns']:
            raise ValueError(f'MAT diverso rispetto alla preparazione: {path}')
        print('Feature intera lettura:',cfg['task'],subject,flush=True)
        mat=loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=['sentenceData'])
        items=np.atleast_1d(mat['sentenceData']).ravel()
        for row in manifest.loc[manifest.Subject.eq(subject)].itertuples():
            item=items[int(row.sentence_idx)]
            key=hashlib.sha256(' '.join(item.content.split()).encode()).hexdigest()
            if key!=row.sentence_key:raise ValueError('Testo/indice cambiato.')
            raw=np.asarray(item.rawData)
            if not np.isclose((raw.shape[1]-1)/500,row.duration_s):raise ValueError('Durata diversa.')
            seed=int(hashlib.sha256(f'{subject}|{key}|42'.encode()).hexdigest()[:16],16)
            noise=np.random.default_rng(seed).standard_normal(raw.shape).astype('float32')
            noise[raw.std(axis=1)==0]=0
            for source,signal in [('eeg',raw),('noise',noise)]:
                values,count=sentence_features(signal)
                rows.append(dict(source=source,Subject=subject,sentence_key=key,**dict(zip(COLUMNS,values))))
            diagnostics.append(dict(Subject=subject,sentence_key=key,n_windows=count,
                                    discarded_samples=raw.shape[1]%500))
        del mat,items
        gc.collect()
    sentences=pd.DataFrame(rows)
    features=sentences.groupby(['source','Subject'],sort=False)[COLUMNS].mean().reset_index()
    for name,_,_ in BANDS:
        cols=[c for c in COLUMNS if c.startswith(name+'_')]
        features[name]=features[cols].mean(axis=1)
    features=features.merge(profiles,on='Subject',validate='many_to_one')
    features.to_csv(destination/'reader_features.csv',index=False)
    (destination/'reader_features.sha256').write_text(sha256(destination/'reader_features.csv')+'\n')
    pd.DataFrame(diagnostics).to_csv(destination/'window_count_diagnostics_NOT_PREDICTORS.csv',index=False)
    config_path.write_text(json.dumps(identity,indent=2))
    return features


def evaluate_features(features,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    predictions=[];metrics=[]
    for source,people in features.groupby('source',sort=False):
        people=people.sort_values('Subject').reset_index(drop=True)
        for model,columns in [('LogReg_global_fixed',['theta','alpha','beta']),
                              ('LogReg_channels_PCA3_fixed',COLUMNS)]:
            rows=[]
            for i,test in people.iterrows():
                training=people.drop(index=i)
                threshold=float(training.reading_wpm.median())
                y=(training.reading_wpm>=threshold).astype(int)
                steps=[SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler()]
                if 'PCA3' in model:steps.append(PCA(n_components=3,svd_solver='full'))
                steps.append(LogisticRegression(C=1,class_weight='balanced',max_iter=2000,random_state=42))
                pipeline=make_pipeline(*steps)
                pipeline.fit(training[columns],y)
                score=float(pipeline.predict_proba(people.iloc[[i]][columns])[0,1])
                rows.append(dict(model=model,source=source,Subject=test.Subject,
                                 reading_wpm=test.reading_wpm,threshold_wpm=threshold,
                                 y_true=int(test.reading_wpm>=threshold),pred_prob=score,
                                 pred_label=int(score>=.5),baseline_label=int(y.mean()>=.5),
                                 train_subjects=';'.join(training.Subject)))
            pred=pd.DataFrame(rows)
            result=classification_metrics(pred)
            result['confusion_matrix']=json.dumps(result['confusion_matrix'])
            metrics.append(dict(source=source,model=model,**result));predictions.extend(rows)
    pd.DataFrame(predictions).to_csv(output/'predictions_COMPLETE.csv',index=False)
    result=pd.DataFrame(metrics);result.to_csv(output/'metrics_COMPLETE.csv',index=False)
    return result
