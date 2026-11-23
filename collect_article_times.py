#!/usr/bin/env python3
"""Read-only collection of recorded outer-training and retained-reading durations."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import numpy as np
import pandas as pd


def collect(root, out):
    training, reading, issues = [], [], []
    seen = set()
    sources = [
        ('zuco1','loso','whole_sentence_all_models_v1',False),
        ('zuco1','loso','whole_sentence_pilot_v1',True),
        ('zuco1','random','zuco1_random_subject_splits_v1',False),
        ('zuco2','loso','zuco2_whole_reading_v2',False),
        ('zuco2','random','zuco2_random_subject_splits_v1',False),
    ]
    sources += [(d,v,f'ratiowavenet_rdwt_zuco_v1/{d}_{v}',False)
                for d in ['zuco1','zuco2'] for v in ['loso','random']]
    for dataset, validation, folder, pilot in sources:
        base = root/'runs'/folder
        if not base.is_dir():
            issues.append(dict(file=str(base),reason='directory absent'));continue
        for path in sorted(base.rglob('curves_*.csv')):
            subject = path.stem.removeprefix('curves_')
            done = path.with_name(f'{subject}_COMPLETE.json')
            if not done.is_file(): continue
            try:
                row = json.loads(done.read_text())['prediction']
                model, source = row['model'], row['source']
                if pilot and model not in ['EEG_GCN_v4','BrainFormer','EEGGCN']: continue
                task = path.relative_to(base).parts[0]
                fit = path.parent.name if validation=='random' else subject
                key = (dataset,validation,task,model,source,fit)
                if key in seen: continue
                curve = pd.read_csv(path).sort_values('epoch')
                last = curve.iloc[-1]
                if int(last.epoch) != int(row['epochs_selected']):
                    raise ValueError('curve epoch count does not match completed training')
                seconds = float(last.elapsed_s)
                if not np.isfinite(seconds) or seconds<0: raise ValueError('invalid elapsed time')
                seen.add(key)
                training.append(dict(dataset=dataset,validation=validation,task=task,model=model,
                    source=source,fit=fit,epochs=int(last.epoch),training_minutes=seconds/60,
                    file=str(path.relative_to(root))))
            except (ValueError,KeyError,IndexError,OSError) as exc:
                issues.append(dict(file=str(path),reason=str(exc)))
    for dataset,tasks in [('zuco1',['SR','NR','TSR']),('zuco2',['NR','TSR'])]:
        for task in tasks:
            folder=(root/'runs'/f'three_tasks_{task}_v1' if dataset=='zuco1'
                    else root/'runs/zuco2_whole_reading_v2'/task)
            path=folder/'manifest.csv'
            try:
                manifest=pd.read_csv(path)
                for subject,g in manifest.groupby('Subject'):
                    durations=g.duration_s.to_numpy(float)
                    words=g.word_count.to_numpy(float)
                    if not np.isfinite(durations).all() or (durations<=0).any():
                        raise ValueError('invalid retained reading durations')
                    if not np.isfinite(words).all() or (words<=0).any():
                        raise ValueError('invalid word counts')
                    reading.append(dict(dataset=dataset,task=task,Subject=subject,
                        n_sentences=len(g),total_words=float(words.sum()),
                        total_reading_seconds=float(durations.sum()),
                        median_sentence_seconds=float(np.median(durations)),
                        min_sentence_seconds=float(durations.min()),max_sentence_seconds=float(durations.max()),
                        reading_wpm=float(60*words.sum()/durations.sum()),
                        manifest=str(path.relative_to(root))))
            except (ValueError,KeyError,OSError) as exc:
                issues.append(dict(file=str(path),reason=str(exc)))
    out.mkdir(parents=True,exist_ok=False)
    if training:
        t=pd.DataFrame(training);t.to_csv(out/'training_times_details.csv',index=False)
        summary=t.groupby(['dataset','validation','task','model','source'],as_index=False).agg(
            completed_fits=('training_minutes','size'),median_epochs=('epochs','median'),
            median_training_min=('training_minutes','median'),mean_training_min=('training_minutes','mean'),
            sum_completed_training_min=('training_minutes','sum'))
        summary['expected_fits']=[10 if v=='random' else (12 if d=='zuco1' else 18)
                                  for d,v in zip(summary.dataset,summary.validation)]
        summary['complete']=summary.completed_fits.eq(summary.expected_fits)
        summary.to_csv(out/'training_times_summary.csv',index=False)
        print(summary.round(3).to_string(index=False))
    if reading:
        r=pd.DataFrame(reading);r.to_csv(out/'reading_durations_by_subject.csv',index=False)
        summary=r.groupby(['dataset','task'],as_index=False).agg(
            n_subjects=('Subject','nunique'),min_retained_sentences=('n_sentences','min'),
            max_retained_sentences=('n_sentences','max'),median_wpm=('reading_wpm','median'),
            min_wpm=('reading_wpm','min'),max_wpm=('reading_wpm','max'))
        summary.to_csv(out/'reading_summary.csv',index=False)
        print('\nRETAINED READING SUBSETS\n'+summary.round(3).to_string(index=False))
    pd.DataFrame(issues,columns=['file','reason']).to_csv(out/'collection_issues.csv',index=False)
    (out/'README.txt').write_text(
        'Training durations: last cumulative elapsed_s of completed outer fits only.\n'
        'Excluded: inner selection, preparation, test evaluation, interrupted attempts.\n'
        'Pilot contributes only EEGGCN, EEG_GCN_v4 and BrainFormer missing from main ZuCo1 LOSO.\n'
        'Reading durations and WPM describe retained common-text manifests, not entire original corpora.\n'
        'No separately measured inference latency is available from these files.\n'
        'Check complete flags and collection_issues.csv before manuscript use.\n')
    print('\nOUTPUT:',out,'\nCollection issues:',len(issues))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path.cwd())
    args=parser.parse_args();root=args.project.resolve()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    collect(root,root/'reports'/f'article_times_{stamp}')


if __name__=='__main__':main()
