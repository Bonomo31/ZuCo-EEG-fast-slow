#!/usr/bin/env python3
"""Apply the literature-informed real-data association checks to ZuCo1 tasks.

Uses existing prepared inputs and whole_reading feature tables. No downloads
or neural training. Designed for the current twelve-reader ZuCo1 cohort;
do not apply unchanged to a different number of readers or to ZuCo2.
"""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from analysis import test_real_eeg_speed_association as study
from analysis.task_reader_network import sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tasks',nargs='+',choices=['NR','SR','TSR'],default=['NR','SR','TSR'])
    p.add_argument('--output',type=Path,default=ROOT/'reports/association_three_tasks_v1')
    args=p.parse_args()
    if len(set(args.tasks))!=len(args.tasks):
        p.error('Task ripetute.')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    identity=dict(driver_sha256=sha256(Path(__file__)),analysis_sha256=sha256(Path(study.__file__)),
        tasks=args.tasks,cohort='12 ZuCo1 readers',
        question_A='between-reader band-WPM correlations',
        question_B='within-reader beta/theta/alpha relation with logWPM, reader and text fixed effects',
        question_C='fixed cohort-relative labels, ridge alpha1, all36 balanced pairs and924 label assignments',
        family='Holm separately over all requested tasks for between, within and classification families',
        limitations='Exploratory, same people across tasks, not external replication; relative power not activation')
    plan=output/'plan.json'
    if plan.exists() and json.loads(plan.read_text())!=identity:
        raise ValueError('Protocollo o task cambiati: usare una nuova --output.')
    plan.write_text(json.dumps(identity,indent=2))
    families={'between':[],'within':[],'classification':[]}
    for task in args.tasks:
        folder=ROOT/'runs'/f'three_tasks_{task}_v1'
        profiles=pd.read_csv(folder/'reader_profiles.csv')
        if len(profiles)!=12 or not profiles.Subject.is_unique:
            raise ValueError('Questo protocollo richiede esattamente12 lettori univoci.')
        required=[folder/'data_config.json',folder/'manifest.csv',folder/'reader_profiles.csv',
                  folder/'whole_reading/reader_features.csv',folder/'whole_reading/reader_features.sha256']
        required+=sorted((folder/'inputs').glob('*.npz'))
        if len(required)!=17 or not all(path.is_file() for path in required):
            raise FileNotFoundError('Servono preparazione e caratteristiche whole_reading complete: '+str(folder))
        destination=output/task;destination.mkdir(exist_ok=True)
        inputs=dict(files={str(path.relative_to(ROOT)):sha256(path) for path in required})
        bound=destination/'inputs.json'
        if bound.exists() and json.loads(bound.read_text())!=inputs:
            raise ValueError('Input modificati per '+task)
        bound.write_text(json.dumps(inputs,indent=2))
        done=destination/'COMPLETE.json'
        if not done.exists():
            print('ANALISI REALE:',task,flush=True)
            profiles,manifest,cfg,trials,sets,sensors=study.extract(folder,destination)
            study.associations(profiles,sets,sensors,destination)
            study.within_readers(profiles,cfg,trials,destination)
            study.balanced_pair_classification(profiles,sets,destination)
            done.write_text(json.dumps(dict(state='complete',n_subjects=12,n_texts=len(cfg['common_keys']))))
        for family,name in [('between','between_reader_correlations.csv'),
                            ('within','within_reader_fixed_effects.csv'),
                            ('classification','classification_balanced_pairs.csv')]:
            table=pd.read_csv(destination/name);table.insert(0,'task',task)
            families[family].append(table)
    for family,tables in families.items():
        result=pd.concat(tables,ignore_index=True)
        column={'between':'p_subject_permutation','within':'p_wild_cluster_4096',
                'classification':'p_exact_924_labels'}[family]
        result['p_Holm_all_requested_tasks']=study.holm(result[column])
        result.to_csv(output/f'{family}_ALL_TASKS.csv',index=False)
        print('\n'+family.upper(),flush=True)
        print(result.to_string(index=False),flush=True)
    print('Risultati:',output)


if __name__=='__main__':
    main()
