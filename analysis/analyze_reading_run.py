#!/usr/bin/env python3
"""Read-only audit of a saved real-data run; writes diagnostics to a sibling folder.

The block exclusion below is a documented post-hoc sensitivity check, never a
replacement for the original run or confirmatory evidence of association.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_reading_speed as baseline

FEATURES = baseline.MODEL_FEATURES


def rho(x, y):
    return baseline.safe_rho(np.asarray(x), np.asarray(y))


def hashes(folder):
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob('*')) if path.is_file()}


def evaluate(subjects, args, out, name, report):
    predictions = baseline.cross_validate(subjects[FEATURES].to_numpy(), subjects.reading_wpm.to_numpy(), subjects.Subject.to_numpy(), report['fixed_threshold_wpm'])
    metrics = baseline.score_predictions(predictions)
    correlations, inference = baseline.uncertainty(subjects, predictions, metrics, args.permutations, 0, report['seed'], report['fixed_threshold_wpm'])
    predictions.to_csv(out / f'{name}_predictions.csv', index=False)
    correlations.to_csv(out / f'{name}_correlations.csv', index=False)
    return {**metrics, **inference}


def within_subject(matched, out, name):
    y = matched.assign(log_wpm=np.log(60000 * matched.word_count / matched.elapsed_time_ms)).pivot(index='Subject', columns='sentence_key', values='log_wpm').sort_index()
    assert not y.isna().any().any(), 'Within-subject residualization needs a balanced common-sentence table'
    residual = lambda values: values - values.mean(axis=1, keepdims=True) - values.mean(axis=0, keepdims=True) + values.mean()
    yr = residual(y.to_numpy())
    rows = []
    for feature in FEATURES:
        x = matched.pivot(index='Subject', columns='sentence_key', values=feature).loc[y.index, y.columns].to_numpy()
        xr = residual(x)
        for index, subject in enumerate(y.index):
            rows.append({'Subject': subject, 'feature': feature,
                         'rho_raw_within_subject': rho(x[index], y.to_numpy()[index]),
                         'rho_after_subject_and_sentence_centering': rho(xr[index], yr[index])})
    frame = pd.DataFrame(rows)
    frame.to_csv(out / f'{name}_within_subject_DESCRIPTIVE.csv', index=False)
    return {feature: {'median_raw_rho': float(group.rho_raw_within_subject.median()),
                      'median_two_way_centered_rho': float(group.rho_after_subject_and_sentence_centering.median()),
                      'subjects_negative_two_way': int((group.rho_after_subject_and_sentence_centering < 0).sum()),
                      'n_subjects': len(group)} for feature, group in frame.groupby('feature')}


def plots(out, subjects, predictions, sentences, reliability, within):
    os.environ.setdefault('MPLCONFIGDIR', str(out / '.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    colors = {'base': '#177f78', 'alert': '#bd5535', 'dark': '#1e3447'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    for _, row in predictions.iterrows():
        alert = row.Subject in ['ZDN', 'ZKB']
        axes[0].scatter(row.reading_wpm, row.predicted_reading_wpm, color=colors['alert' if alert else 'base'])
        axes[0].annotate(row.Subject, (row.reading_wpm, row.predicted_reading_wpm), xytext=(4, 4), textcoords='offset points', fontsize=9)
    axes[0].plot([90, 350], [90, 350], '--', color='#777777', linewidth=1)
    axes[0].set(xlabel='WPM osservati', ylabel='WPM predetti fuori campione', title='Predizioni: identità tratteggiata')
    ordered = predictions.assign(abs_error=abs(predictions.predicted_reading_wpm-predictions.reading_wpm)).sort_values('abs_error')
    axes[1].barh(ordered.Subject, ordered.abs_error, color=[colors['alert'] if subject in ['ZDN', 'ZKB'] else colors['dark'] for subject in ordered.Subject])
    axes[1].set(xlabel='Errore assoluto WPM', title='Contributo dei singoli soggetti')
    fig.savefig(out / 'prediction_diagnostics.png', dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    zjs = sentences[sentences.Subject == 'ZJS']
    for block6, group in zjs.groupby(zjs.source_block == 6):
        axes[0].scatter(group.elapsed_time_ms/1000, group.fixation_time_ms/1000, s=25, alpha=.8,
                        color=colors['alert' if block6 else 'base'], label='Blocco 6' if block6 else 'Altri blocchi')
    limit = float(max(zjs.elapsed_time_ms.max(), zjs.fixation_time_ms.max())/1000)
    axes[0].plot([0, limit], [0, limit], '--', color='#777777', linewidth=1)
    axes[0].set(xlabel='Intervallo frase (s)', ylabel='Somma fissazioni (s)', title='ZJS: coerenza dei tempi da verificare')
    axes[0].legend(frameon=False)
    counts = sentences.assign(flag=sentences.fix_to_elapsed > 1.1).groupby(['Subject','source_block']).flag.sum().unstack(fill_value=0)
    image = axes[1].imshow(counts.to_numpy(), aspect='auto', cmap='Oranges')
    axes[1].set(xticks=np.arange(len(counts.columns)), xticklabels=counts.columns, yticks=np.arange(len(counts)), yticklabels=counts.index,
                xlabel='Blocco stimato: indice frase // 50 + 1', title='Fissazioni >110% intervallo: solo flag QC')
    for i in range(len(counts)):
        for j in range(len(counts.columns)):
            if counts.iloc[i,j]: axes[1].text(j,i,str(counts.iloc[i,j]),ha='center',va='center',color='black')
    fig.colorbar(image, ax=axes[1], label='Numero di frasi')
    fig.savefig(out / 'timing_diagnostics.png', dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout='constrained')
    axes[0].boxplot([reliability[col] for col in reliability.columns], tick_labels=['WPM','Theta','Alfa','Beta'], showfliers=False)
    axes[0].set(ylim=(0, 1.05), ylabel='Spearman tra due metà di frasi', title='Stabilità del rango tra i 12 soggetti')
    axes[0].text(.02,.02,'Suddivisioni del testo; non intervalli sulla popolazione',transform=axes[0].transAxes,fontsize=8)
    for _, row in subjects.iterrows():
        axes[1].scatter(row.EEG_alpha_rel,row.reading_wpm,color=colors['base'])
        axes[1].annotate(row.Subject,(row.EEG_alpha_rel,row.reading_wpm),xytext=(3,3),textcoords='offset points',fontsize=8)
    axes[1].set(xlabel='Alfa relativa media', ylabel='WPM osservati', title='Alfa tra soggetti: rho = 0,48; q = 0,33')
    fig.savefig(out / 'stability_and_alpha.png', dpi=160); plt.close(fig)

    data = pd.read_csv(out / 'original_within_subject_DESCRIPTIVE.csv').query('feature == "EEG_alpha_rel"').sort_values('Subject')
    fig, axis = plt.subplots(figsize=(8,5), layout='constrained')
    position = np.arange(len(data))
    axis.barh(position-.18,data.rho_raw_within_subject,height=.36,label='Entro soggetto',color=colors['dark'])
    axis.barh(position+.18,data.rho_after_subject_and_sentence_centering,height=.36,label='Centratura soggetto + frase',color=colors['base'])
    axis.axvline(0,color='#777777',linewidth=1)
    axis.set(yticks=position,yticklabels=data.Subject,xlabel='Correlazione Spearman alfa–velocità per frase',title='Domanda complementare: descrizione esplorativa')
    axis.legend(frameon=False)
    fig.savefig(out / 'within_subject_alpha_DESCRIPTIVE.png',dpi=160);plt.close(fig)


def run(args):
    folder = args.run_dir.resolve()
    out = args.output_dir.resolve()
    if out == folder or out.is_relative_to(folder): raise ValueError('Output must be outside the original run directory')
    before = hashes(folder)
    out.mkdir(parents=True, exist_ok=True)
    report = json.loads((folder/'report.json').read_text())
    subjects = pd.read_csv(folder/'subjects.csv').sort_values('Subject').reset_index(drop=True)
    predictions = pd.read_csv(folder/'predictions.csv').sort_values('Subject').reset_index(drop=True)
    matched = pd.read_csv(folder/'matched_sentences.csv')
    sentences = pd.read_csv(folder/'sentences.csv')
    quality = json.loads((folder/'data_quality.json').read_text())
    assert report['completed'] and json.loads((folder/'run_status.json').read_text())['state'] == 'complete'
    assert subjects.Subject.is_unique and predictions.Subject.is_unique
    assert subjects.Subject.tolist() == predictions.Subject.tolist()
    n = len(subjects)
    assert not matched.duplicated(['Subject','sentence_key']).any()
    assert matched.groupby('sentence_key').Subject.nunique().eq(n).all()
    assert matched.groupby('Subject').sentence_key.nunique().eq(report['matching']['common_sentence_count']).all()
    assert matched.groupby('sentence_key').word_count.nunique().eq(1).all()
    for _, row in predictions.iterrows():
        assert set(row.train_subjects.split(';')) == set(subjects.Subject)-{row.Subject}
        cutoff = subjects.loc[subjects.Subject != row.Subject,'reading_wpm'].median() if report['fixed_threshold_wpm'] is None else report['fixed_threshold_wpm']
        assert np.isclose(row.threshold_wpm, cutoff)
        assert row.y_true == int(row.reading_wpm > cutoff)
    np.testing.assert_allclose(subjects.reading_wpm, 60*subjects.total_words/subjects.elapsed_time_s, rtol=1e-12)
    np.testing.assert_allclose(sentences.elapsed_time_ms, (sentences.eeg_seconds-1/report['extraction']['sampling_rate'])*1000,atol=1e-8)
    powers = sentences[baseline.EEG_FEATURES].to_numpy()
    assert np.isfinite(powers).all() and (powers >= 0).all() and (powers <= 1).all()
    np.testing.assert_allclose(powers.sum(axis=1),1,atol=1e-12)
    assert len(sentences) == sum(row['total_sentences']-sum(row['rejected'].values()) for row in quality['files'])
    rebuilt, _, _ = baseline.prepare_subjects(sentences.to_dict('records'),20,'common',report['speed_source'])
    np.testing.assert_allclose(rebuilt[FEATURES+['reading_wpm']],subjects[FEATURES+['reading_wpm']],atol=1e-10)
    replay = evaluate(subjects,args,out,'reproduced_original',report)
    replay_rows = pd.read_csv(out/'reproduced_original_predictions.csv').sort_values('Subject')
    for column in ['reading_wpm','threshold_wpm','pred_prob','predicted_reading_wpm']:
        np.testing.assert_allclose(replay_rows[column],predictions[column],rtol=1e-11,atol=1e-11)
    for key in ['balanced_accuracy','roc_auc','wpm_mae','baseline_wpm_mae']:
        assert np.isclose(replay[key],report['metrics'][key],atol=1e-9)
    if args.permutations == report['permutation_test']['n_permutations']:
        for key in ['balanced_accuracy_p','roc_auc_p','wpm_mae_p']:
            assert replay['permutation_test'][key] == report['permutation_test'][key]

    sentences['source_block'] = sentences.sentence_idx//50+1
    sentences['fix_to_elapsed'] = sentences.fixation_time_ms/sentences.elapsed_time_ms
    sentences['fixation_overrun_ms'] = sentences.fixation_time_ms-sentences.elapsed_time_ms
    anomalies = sentences[sentences.fix_to_elapsed > 1].sort_values('fixation_overrun_ms',ascending=False)
    anomalies.to_csv(out/'fixation_overruns.csv',index=False)
    block_qc = sentences.groupby(['Subject','source_block']).agg(n_sentences=('sentence_key','size'),median_fix_to_elapsed=('fix_to_elapsed','median'),max_fix_to_elapsed=('fix_to_elapsed','max'),overruns=('fix_to_elapsed',lambda x:int((x>1).sum())),overruns_110pct=('fix_to_elapsed',lambda x:int((x>1.1).sum())))
    block_qc.to_csv(out/'block_timing_qc.csv')
    available = sentences.groupby('Subject').agg(words=('word_count','sum'),elapsed=('elapsed_time_ms','sum'),n_sentences=('sentence_key','nunique'))
    available['available_wpm'] = 60000*available.words/available.elapsed
    diagnostic = subjects.merge(available[['available_wpm','n_sentences']].rename(columns={'n_sentences':'available_sentences'}),on='Subject').merge(predictions[['Subject','predicted_reading_wpm','pred_prob','y_true','pred_label']],on='Subject')
    diagnostic['absolute_error_wpm'] = abs(diagnostic.predicted_reading_wpm-diagnostic.reading_wpm)
    diagnostic['out_of_training_feature_range'] = [';'.join(f for f in FEATURES if row[f]<subjects.loc[subjects.Subject!=row.Subject,f].min() or row[f]>subjects.loc[subjects.Subject!=row.Subject,f].max()) for _,row in subjects.iterrows()]
    diagnostic.to_csv(out/'subject_diagnostics.csv',index=False)

    pivot = {name:matched.pivot(index='Subject',columns='sentence_key',values=name).loc[subjects.Subject].sort_index(axis=1).to_numpy() for name in FEATURES+['word_count','elapsed_time_ms']}
    rng=np.random.default_rng(42);splits=[];wpm_boot=[];classes_boot=[]
    width=pivot['word_count'].shape[1]
    for _ in range(args.text_resamples):
        keys=rng.permutation(width);half=[keys[:width//2],keys[width//2:]]
        values=[]
        for key in half:
            values.append([60000*pivot['word_count'][:,key].sum(axis=1)/pivot['elapsed_time_ms'][:,key].sum(axis=1)]+[pivot[f][:,key].mean(axis=1) for f in FEATURES])
        splits.append([rho(a,b) for a,b in zip(*values)])
        key=rng.integers(0,width,width)
        speed=60000*pivot['word_count'][:,key].sum(axis=1)/pivot['elapsed_time_ms'][:,key].sum(axis=1)
        wpm_boot.append(speed)
        classes_boot.append([speed[i]>(np.median(np.delete(speed,i)) if report['fixed_threshold_wpm'] is None else report['fixed_threshold_wpm']) for i in range(n)])
    reliability=pd.DataFrame(splits,columns=['WPM']+FEATURES)
    reliability.to_csv(out/'text_split_half_reliability.csv',index=False)
    pd.DataFrame({'Subject':subjects.Subject,'wpm_text_resample_low':np.quantile(wpm_boot,.025,axis=0),'wpm_text_resample_high':np.quantile(wpm_boot,.975,axis=0),'fraction_fast_text_resamples':np.mean(classes_boot,axis=0)}).to_csv(out/'text_sampling_stability.csv',index=False)
    influence=[]
    for feature in FEATURES:
        values=[rho(subjects.drop(i)[feature],subjects.drop(i).reading_wpm) for i in subjects.index]
        influence.append({'feature':feature,'rho_all':rho(subjects[feature],subjects.reading_wpm),'rho_min_omit_one_subject':min(values),'rho_max_omit_one_subject':max(values)})
    pd.DataFrame(influence).to_csv(out/'correlation_influence_DESCRIPTIVE.csv',index=False)
    within=within_subject(matched,out,'original')
    # Dataset-specific timing QC: inspect exclusion of the same complete source
    # block for ALL participants, never just the poorly predicted participants.
    stable_block=sentences.groupby('sentence_key').source_block.nunique().eq(1).all()
    assert stable_block, 'Text keys do not correspond to a unique 50-sentence source block'
    filtered=sentences[sentences.source_block!=args.sensitivity_block]
    sensitivity_subjects,sensitivity_matched,sensitivity_quality=baseline.prepare_subjects(filtered.to_dict('records'),20,'common',report['speed_source'])
    assert set(sensitivity_subjects.Subject)==set(subjects.Subject)
    sensitivity_subjects.to_csv(out/'sensitivity_subjects.csv',index=False)
    sensitivity=evaluate(sensitivity_subjects,args,out,'sensitivity_exclude_block',report)
    sensitivity['matching']=sensitivity_quality
    sensitivity_within=within_subject(sensitivity_matched,out,'sensitivity_exclude_block')
    summary={
        'input_run':str(folder),'script_sha256_matches':hashlib.sha256(Path(baseline.__file__).read_bytes()).hexdigest()==report['script_sha256'],
        'completed_run_and_consistency_checks_passed':True,
        'metrics_reproduced':True,'permutation_pvalues_reproduced':args.permutations==report['permutation_test']['n_permutations'],
        'input_sentences':sum(row['total_sentences'] for row in quality['files']),'usable_sentences':len(sentences),'matched_rows':len(matched),'matched_unique_sentences':width,
        'subjects':n,'words_per_subject':subjects.total_words.tolist(),'reading_wpm_min':subjects.reading_wpm.min(),'reading_wpm_max':subjects.reading_wpm.max(),
        'original_metrics':report['metrics'],'original_inference':report['permutation_test'],
        'original_bootstrap_conditional_ci':report['bootstrap_95_ci'],
        'top_two_error_share':diagnostic.absolute_error_wpm.nlargest(2).sum()/diagnostic.absolute_error_wpm.sum(),
        'timing_overruns_total':len(anomalies),'timing_overruns_by_subject':anomalies.groupby('Subject').size().to_dict(),
        'timing_overruns_110pct_by_subject':sentences[sentences.fix_to_elapsed>1.1].groupby('Subject').size().to_dict(),
        'ZJS_block6':block_qc.loc[('ZJS',6)].to_dict(),
        'available_vs_common_speed_rho':rho(diagnostic.reading_wpm,diagnostic.available_wpm),
        'elapsed_vs_fixation_speed_rho':rho(subjects.reading_wpm,subjects.fixation_wpm),
        'text_split_half_rank_reliability_quantiles':{col:reliability[col].quantile([.025,.5,.975]).tolist() for col in reliability},
        'within_subject_descriptive':within,
        'sensitivity_exclusion':{'block':args.sensitivity_block,'applied_to':'all subjects equally','post_hoc_QC_sensitivity_only':True,'results':sensitivity,'within_subject_descriptive':sensitivity_within},
        'limits':['No raw EEG/ET or channel metadata in runs; cannot diagnose synchronization or ocular artifacts from these tables.',
                  'Text-resampling stability is conditional on these 12 people, not population uncertainty.',
                  'Within-subject correlations describe a different question and have no inferential p-values here.',
                  'Sensitivity analysis does not establish that a block is wrong or authorize discarding subjects.',
                  'Permutation p for MAE tests association under subject-WPM shuffling, not directly the 18% improvement against the median baseline.']
    }
    plots(out,subjects,predictions,sentences,reliability,within)
    assert hashes(folder)==before,'Original run files changed during analysis'
    summary['original_run_files_unchanged']=True
    baseline.save_json(out/'analysis.json',summary)
    baseline.save_json(out/'input_sha256.json',before)
    print(json.dumps(baseline.json_safe(summary),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parents[1]
    parser.add_argument('--run-dir',type=Path,default=root/'runs/reading_speed_NR')
    parser.add_argument('--output-dir',type=Path,default=root/'runs/reading_speed_NR_analysis')
    parser.add_argument('--permutations',type=int,default=199)
    parser.add_argument('--text-resamples',type=int,default=500)
    parser.add_argument('--sensitivity-block',type=int,default=6)
    run(parser.parse_args())
