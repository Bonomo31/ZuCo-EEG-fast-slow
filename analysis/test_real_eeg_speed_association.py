#!/usr/bin/env python3
"""Exploratory real NR association study using all twelve locally cached readers.

No downloads, no modification of old runs, no channel selection by WPM.
Primary: participant-level continuous association, fixed physical windows and
cached whole-reading summaries. Secondary: reader/text fixed-effects model of
trial fluctuations; approximate restricted wild cluster bootstrap by reader.
Secondary classification: deterministic ridge, all balanced held-out pairs,
exact enumeration of 924 balanced reader-label assignments, no neural tuning.
"""
from pathlib import Path
import sys
import json
import itertools
import hashlib
import io
import struct
import zlib

import numpy as np
import pandas as pd
from scipy.signal import welch, butter, sosfiltfilt
from scipy.stats import rankdata, t as student_t

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from analysis.task_reader_network import sha256

BANDS=[('theta',4,8),('alpha',8,13),('beta',13,30)]


def holm(p):
    p=np.asarray(p);order=np.argsort(p)
    result=np.empty(len(p))
    result[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return result


def standardized_ranks(x, axis=0):
    a=rankdata(x,axis=axis)
    a-=a.mean(axis=axis,keepdims=True)
    return a/np.sqrt(np.sum(a*a,axis=axis,keepdims=True))


def extract(folder,output):
    cfg=json.loads((folder/'data_config.json').read_text())
    profiles=pd.read_csv(folder/'reader_profiles.csv').sort_values('Subject').reset_index(drop=True)
    manifest=pd.read_csv(folder/'manifest.csv')
    ntexts=len(cfg['common_keys'])
    rows=[];channels={};trials={};global_features={};integrity=[]
    for subject in profiles.Subject:
        path=folder/'inputs'/f'{subject}.npz'
        selected=manifest[manifest.Subject==subject].set_index('sentence_key').loc[cfg['common_keys']]
        matches=sha256(path)==cfg['input_sha256'][f'inputs/{subject}.npz']
        # The downloaded local containers are truncated, but the first EEG
        # member is complete. Recover ONLY that member if size, deflate EOF,
        # and its stored CRC32 all verify. Never repair/overwrite old files.
        with path.open('rb') as stream:
            header=struct.unpack('<4s5H3I2H',stream.read(30))
            name=stream.read(header[-2]);extra=stream.read(header[-1])
            if header[0]!=b'PK\x03\x04' or name!=b'eeg.npy' or header[3]!=8:
                raise ValueError('Layout ZIP non supportato.')
            if header[7]==0xffffffff:
                expected_size,compressed_size=struct.unpack('<QQ',extra[4:20])
            else:
                compressed_size,expected_size=header[7],header[8]
            decoder=zlib.decompressobj(-15)
            raw=decoder.decompress(stream.read(compressed_size))+decoder.flush()
            if not decoder.eof or len(raw)!=expected_size or zlib.crc32(raw)&0xffffffff!=header[6]:
                raise ValueError('Membro EEG incompleto o CRC non corrispondente.')
            eeg=np.load(io.BytesIO(raw),allow_pickle=False)
        seed=int(hashlib.sha256(f'{subject}|NR|new_matched_noise|20261116'.encode()).hexdigest()[:16],16)
        noise=np.random.default_rng(seed).standard_normal(eeg.shape).astype('float32')
        noise[eeg.std(axis=-1)<=1e-12]=0
        noise=sosfiltfilt(butter(4,[1,45],fs=500,btype='bandpass',output='sos'),noise,axis=-1).astype('float32')
        integrity.append(dict(Subject=subject,original_archive_sha_matches=matches,
            archive_sha256=sha256(path),EEG_member_CRC32_verified=True,
            EEG_member_sha256=hashlib.sha256(raw).hexdigest(),
            EEG_member_bytes=len(raw),noise_source='NEW fixed-size filtered white noise, not recovered original noise'))
        z={'eeg':eeg,'noise':noise}
        if True:
            for source in ['eeg','noise']:
                x=z[source]
                if x.shape!=(ntexts*2,105,250) or not np.isfinite(x).all():
                    raise ValueError('Input non corrispondente al protocollo.')
                f,p=welch(x,fs=500,nperseg=250,axis=-1,detrend='constant')
                total=p[...,(f>=1)&(f<=45)].sum(-1)
                ratio=[]
                for _,lo,hi in BANDS:
                    numerator=p[...,(f>=lo)&(f<hi)].sum(-1)
                    ratio.append(np.divide(numerator,total,out=np.full_like(total,np.nan),where=total>1e-30))
                values=np.stack(ratio,axis=-1).reshape(ntexts,2,105,3)
                sentence=np.nanmean(values,axis=1)
                per_trial=np.nanmean(sentence,axis=1)
                channels[(subject,source)]=np.nanmean(sentence,axis=0).T.reshape(-1)
                trials[(subject,source)]=per_trial
                global_features[(subject,source)]=per_trial.mean(0)
                for j,key in enumerate(cfg['common_keys']):
                    r=selected.loc[key]
                    rows.append(dict(Subject=subject,source=source,sentence_key=key,
                        sentence_idx=int(r.sentence_idx),word_count=int(r.word_count),
                        duration_s=float(r.duration_s),log_wpm=float(np.log(60*r.word_count/r.duration_s)),
                        **{band:float(per_trial[j,k]) for k,(band,_,_) in enumerate(BANDS)}))
        print('Estratti EEG reali e controllo:',subject,flush=True)
    pd.DataFrame(rows).to_csv(output/'real_NR_trial_features.csv',index=False)
    pd.DataFrame(integrity).to_csv(output/'input_integrity_and_recovery.csv',index=False)
    whole=pd.read_csv(folder/'whole_reading/reader_features.csv')
    if sha256(folder/'whole_reading/reader_features.csv')!=(folder/'whole_reading/reader_features.sha256').read_text().strip():
        raise ValueError('Hash caratteristiche intera lettura diverso.')
    feature_columns=[f'{band}_ch{c:03}' for band,_,_ in BANDS for c in range(105)]
    sets={};sensor_sets={}
    for source in ['eeg','noise']:
        sets[('fixed_two_windows',source)]=np.stack([global_features[(s,source)] for s in profiles.Subject])
        sensor_sets[('fixed_two_windows',source)]=np.stack([channels[(s,source)] for s in profiles.Subject])
        table=whole[whole.source==source].set_index('Subject').loc[profiles.Subject]
        if not np.allclose(table.reading_wpm,profiles.reading_wpm):
            raise ValueError('WPM discordanti con le caratteristiche intera lettura.')
        sets[('whole_reading_features',source)]=table[[b for b,_,_ in BANDS]].to_numpy()
        sensor_sets[('whole_reading_features',source)]=table[feature_columns].to_numpy()
    return profiles,manifest,cfg,pd.DataFrame(rows),sets,sensor_sets


def associations(profiles,sets,sensor_sets,output,permutations=19999,boots=9999):
    y=profiles.reading_wpm.to_numpy()
    rng=np.random.default_rng(20261116)
    y_rank=standardized_ranks(y)
    perm=np.stack([rng.permutation(y_rank) for _ in range(permutations)])
    bootstrap=rng.integers(0,len(y),size=(boots,len(y)))
    yr=standardized_ranks(y[bootstrap],axis=1)
    rows=[]
    for (representation,source),x in sets.items():
        rank=standardized_ranks(x)
        observed=y_rank@rank
        null=perm@rank
        xr=standardized_ranks(x[bootstrap],axis=1)
        boot=np.einsum('bi,bij->bj',yr,xr)
        for k,(band,_,_) in enumerate(BANDS):
            lo,hi=np.nanquantile(boot[:,k],[.025,.975])
            rows.append(dict(representation=representation,source=source,band=band,n_subjects=12,
                rho=float(observed[k]),CI95_low_marginal=float(lo),CI95_high_marginal=float(hi),
                p_subject_permutation=float((1+(np.abs(null[:,k])>=abs(observed[k])-1e-12).sum())/(permutations+1))))
    table=pd.DataFrame(rows)
    table['p_Holm_12']=holm(table.p_subject_permutation)
    table.to_csv(output/'between_reader_correlations.csv',index=False)
    # All valid sensor-band combinations form one exploratory max-stat family.
    matrices=[];meta=[]
    for (representation,source),x in sensor_sets.items():
        valid=np.isfinite(x).all(0)&(np.nanstd(x,axis=0)>0)
        matrices.append(standardized_ranks(x[:,valid]))
        for col in np.flatnonzero(valid):
            meta.append(dict(representation=representation,source=source,
                band=BANDS[col//105][0],channel_index=int(col%105)))
    xrank=np.concatenate(matrices,axis=1)
    observed=y_rank@xrank
    null=perm@xrank
    maxima=np.abs(null).max(1)
    for j,row in enumerate(meta):
        row.update(rho=float(observed[j]),
            p_raw=float((1+(np.abs(null[:,j])>=abs(observed[j])-1e-12).sum())/(permutations+1)),
            p_max_all_sensors=float((1+(maxima>=abs(observed[j])-1e-12).sum())/(permutations+1)))
    pd.DataFrame(meta).to_csv(output/'sensor_correlations_exploratory.csv',index=False)
    return table


def demean(a):
    return a-a.mean(axis=0,keepdims=True)-a.mean(axis=1,keepdims=True)+a.mean(axis=(0,1),keepdims=True)


def within_readers(profiles,cfg,features,output):
    rows=[]
    signs=np.array(list(itertools.product([-1.,1.],repeat=12)))
    nsubjects,ntexts=len(profiles),len(cfg['common_keys'])
    n=nsubjects*ntexts;k=3
    correction=nsubjects/(nsubjects-1)*(n-1)/(n-(nsubjects+ntexts-1)-k)
    for source in ['eeg','noise']:
        table=features[features.source==source].set_index(['Subject','sentence_key'])
        index=pd.MultiIndex.from_product([profiles.Subject,cfg['common_keys']])
        table=table.loc[index]
        y=demean(table.log_wpm.to_numpy().reshape(nsubjects,ntexts))
        y/=y.std()
        x=demean(table[[b for b,_,_ in BANDS]].to_numpy().reshape(nsubjects,ntexts,3))
        x/=x.std(axis=(0,1),keepdims=True)
        xf=x.reshape(-1,3);yf=y.ravel();inv=np.linalg.inv(xf.T@xf)
        beta=inv@xf.T@yf
        resid=(yf-xf@beta).reshape(nsubjects,ntexts)
        scores=np.einsum('gnk,gn->gk',x,resid)
        influence=scores@inv
        se=np.sqrt(correction*np.sum(influence**2,axis=0))
        observed=beta/se
        for j,(band,_,_) in enumerate(BANDS):
            other=[c for c in range(3) if c!=j]
            restricted=np.zeros(3)
            restricted[other]=np.linalg.lstsq(xf[:,other],yf,rcond=None)[0]
            e=(yf-xf@restricted).reshape(nsubjects,ntexts)
            wild=signs[:,:,None]*e[None,:,:]
            # Project each artificial response on reader/text fixed effects.
            wild-=wild.mean(2,keepdims=True)
            wild-=wild.mean(1,keepdims=True)
            delta=np.einsum('gnk,bgn->bk',x,wild)@inv
            residual=wild-np.einsum('gnk,bk->bgn',x,delta)
            score=np.einsum('gnk,bgn->bgk',x,residual)
            influence=score@inv
            se_wild=np.sqrt(correction*np.sum(influence**2,axis=1))
            t_wild=delta[:,j]/se_wild[:,j]
            p=float(np.mean(np.abs(t_wild)>=abs(observed[j])-1e-10))
            critical=student_t.ppf(.975,nsubjects-1)
            rows.append(dict(source=source,band=band,n_subjects=nsubjects,n_sentences=ntexts,
                standardized_beta=float(beta[j]),cluster_SE=float(se[j]),t=float(observed[j]),
                CI95_low_CR1_t=float(beta[j]-critical*se[j]),
                CI95_high_CR1_t=float(beta[j]+critical*se[j]),
                p_wild_cluster_4096=p,
                condition_number=float(np.linalg.cond(xf.T@xf))))
    result=pd.DataFrame(rows)
    result['p_Holm_6']=holm(result.p_wild_cluster_4096)
    result.to_csv(output/'within_reader_fixed_effects.csv',index=False)
    return result


def balanced_pair_classification(profiles,sets,output):
    # All 924 balanced assignments. Cohort-relative labels are frozen before EEG.
    labels=np.zeros((924,12),dtype=int)
    for i,positive in enumerate(itertools.combinations(range(12),6)):
        labels[i,list(positive)]=1
    observed=(profiles.reading_wpm.to_numpy()>=profiles.reading_wpm.median()).astype(int)
    observed_index=np.flatnonzero((labels==observed).all(1))[0]
    pairs=np.array(list(itertools.combinations(range(12),2)))
    opposed=labels[:,pairs[:,0]]!=labels[:,pairs[:,1]]
    direction=labels[:,pairs[:,0]]-labels[:,pairs[:,1]]
    results=[];predictions=[]
    for (representation,source),x in sets.items():
        maps=[]
        for a,b in pairs:
            train=np.setdiff1d(np.arange(12),[a,b])
            mean=x[train].mean(0);std=x[train].std(0);std[std<1e-12]=1
            xt=(x[train]-mean)/std
            linear=((x[[a,b]]-mean)/std)@np.linalg.solve(xt.T@xt+np.eye(3),xt.T)
            full=np.zeros((2,12));full[:,train]=linear
            maps.append(full)
        score=np.einsum('pn,abn->pab',2*labels-1,np.asarray(maps))
        difference=(score[:,:,0]-score[:,:,1])*direction
        auc=((difference>1e-12)+.5*(np.abs(difference)<=1e-12))*opposed
        auc=auc.sum(1)/36
        correct=(score>=0)==labels[:,pairs]
        accuracy=(correct*opposed[:,:,None]).sum(axis=(1,2))/72
        obs_pairs=opposed[observed_index]
        s=score[observed_index]
        for person in range(12):
            selected=np.where((pairs==person)&obs_pairs[:,None])
            mean_score=float(s[selected].mean())
            predictions.append(dict(representation=representation,source=source,Subject=profiles.Subject.iloc[person],
                y_true=int(observed[person]),mean_heldout_score=mean_score,
                pred_label=int(mean_score>=0),heldout_pair_predictions=6))
        results.append(dict(representation=representation,source=source,n_subjects=12,
            n_balanced_pairs=36,pairwise_AUC=float(auc[observed_index]),
            mean_pair_accuracy=float(accuracy[observed_index]),
            p_exact_924_labels=float(np.mean(auc>=auc[observed_index]-1e-12))))
    result=pd.DataFrame(results)
    result['p_Holm_4']=holm(result.p_exact_924_labels)
    result.to_csv(output/'classification_balanced_pairs.csv',index=False)
    pd.DataFrame(predictions).to_csv(output/'classification_reader_predictions.csv',index=False)
    return result


def main():
    output=ROOT/'reports/real_association_NR_recovered_20261116'
    output.mkdir(parents=True,exist_ok=True)
    folder=ROOT/'runs/three_tasks_NR_v1'
    input_paths=[folder/'manifest.csv',folder/'reader_profiles.csv',folder/'data_config.json',
                 folder/'whole_reading/reader_features.csv']+sorted((folder/'inputs').glob('*.npz'))
    plan=dict(code_sha256=sha256(Path(__file__)),seed=20261116,task='NR',subjects=12,
        primary='participant Spearman associations: 3 bands x2 representations x2 sources, Holm12',
        permutations=19999,bootstrap_pairs=9999,
        secondary_within='3-band logWPM model, person+text FEs; reader-cluster restricted wild bootstrap4096 signs, Holm6',
        secondary_classification='ridge alpha1, train-only scaler, all36 balanced heldout pairs;924 balanced label permutations, Holm4',
        classification_target='relative to this cohort behavioral WPM median, frozen across folds; not a clinical threshold',
        input_recovery='Complete EEG first ZIP member: verify deflate EOF, uncompressed size, CRC32. Original truncated files unchanged.',
        fixed_noise='New white noise seed20261116 filtered1-45Hz, same window/channel-flat structure; cached original fixed-noise unavailable.',
        sensors='exploratory max-stat family over all valid source/representation/channel/band tests',
        inputs={str(p.relative_to(ROOT)):sha256(p) for p in input_paths},
        limitations=['Exploratory after prior results, not preregistered confirmation.',
                     'Fixed 0.5s PSD resolution2Hz vs cached whole-reading1s resolution1Hz.',
                     'Provided sentence intervals: no new global ET/EEG trigger audit.',
                     'Sensor relative power is not absolute activation or source localization.',
                     'Within-person effects do not establish between-reader classification.'])
    path=output/'plan.json'
    if path.exists() and json.loads(path.read_text())!=plan:
        raise ValueError('Piano o input modificati: non mescolare run diverse.')
    path.write_text(json.dumps(plan,indent=2)+'\n')
    profiles,manifest,cfg,features,sets,sensor_sets=extract(folder,output)
    print(associations(profiles,sets,sensor_sets,output).to_string(index=False),flush=True)
    print(within_readers(profiles,cfg,features,output).to_string(index=False),flush=True)
    print(balanced_pair_classification(profiles,sets,output).to_string(index=False),flush=True)
    (output/'COMPLETE.json').write_text(json.dumps(dict(state='complete',n_subjects=12,n_texts=131)))
    print('Risultati reali:',output)


if __name__=='__main__':
    main()
