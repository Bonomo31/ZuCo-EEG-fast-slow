#!/usr/bin/env python3
"""Ocular sensitivity control using externally aligned ocular regressors.
Requires one .npy per subject, shape (windows, regressors, samples), aligned to EEG cache.
Regresses ocular traces from each EEG window independently; no labels used.
Not ICA; residual neural specificity is not established by this control.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import pandas as pd
import paper_common as pc
from exp2_channel_ablation import channel_table, frontal_mask

class Residual:
    def __init__(self,base,ref):
        self.base,self.ref=base,ref; self.shape=base.shape; self.dtype=np.dtype('float32')
    def __len__(self): return self.shape[0]
    def __getitem__(self,key):
        x=np.asarray(self.base[key],dtype=np.float64); r=np.asarray(self.ref[key],dtype=np.float64)
        single=x.ndim==2
        if single: x,r=x[None],r[None]
        result=[]
        for y,z in zip(x,r):
            z=z-z.mean(axis=-1,keepdims=True)
            # Least squares, with a conservative singular-value cutoff.
            result.append(y-(y@np.linalg.pinv(z,rcond=1e-6))@z)
        result=np.asarray(result,dtype=np.float32)
        return result[0] if single else result
    def __array__(self,dtype=None,copy=None): return np.asarray(self[:],dtype=dtype)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--models',nargs='+',default=['TCFormer',pc.RATIO]); p.add_argument('--splits',type=int,default=5)
    p.add_argument('--task',choices=['NR','TSR'],default='TSR'); p.add_argument('--ocular-dir',type=Path); p.add_argument('--graph-csv',type=Path)
    p.add_argument('--output',type=Path,default=pc.ROOT/'runs/paper_ocular_control_v1'); p.add_argument('--check-only',action='store_true'); p.add_argument('--report',action='store_true'); a=p.parse_args(); out=a.output
    if a.report:
        records=[pc.read_json(f) for f in sorted((out/'results').glob('*.json'))]; print(pd.DataFrame([{k:v for k,v in r.items() if k not in ('splits','predictions')} for r in records]).to_string(index=False)); return
    pc.check_models(a.models); arrays,groups,profiles,cfg,_=pc.load_zuco2(a.task,['eeg']); table=channel_table(a.task,cfg,a.graph_csv); front=frontal_mask(table,'anterior',None)
    print('Anterior channels:',table.label[front].tolist(),flush=True)
    if a.ocular_dir is None:
        print('Required aligned ocular files:'); print('\n'.join(f'{s}.npy: ({len(arrays[s,"eeg"])}, regressors, {arrays[s,"eeg"].shape[-1]})' for s in profiles.Subject));
        if a.check_only: return
        p.error('--ocular-dir required; do not substitute frontal EEG for independent ocular references')
    clean={}; refs={}
    for s in profiles.Subject:
        x=arrays[s,'eeg']; path=a.ocular_dir/f'{s}.npy'; r=np.load(path,mmap_mode='r',allow_pickle=False)
        if r.ndim!=3 or r.shape[0]!=len(x) or r.shape[-1]!=x.shape[-1] or not 0<r.shape[1]<r.shape[-1] or not np.isfinite(r).all(): raise ValueError(f'Invalid ocular reference: {path}, {r.shape}')
        clean[s,'eeg']=Residual(x,r); refs[s]=str(path.resolve())
        print(s,r.shape,flush=True)
    print('Shape checks passed; temporal alignment must be independently verified.',flush=True)
    if a.check_only:return
    plan=pc.common.make_plan(profiles,a.splits,.3,42); protocol=dict(task=a.task,splits=a.splits,refs=refs,anterior=table.label[front].tolist(),plan=plan)
    path=out/'protocol.json'
    if path.exists() and pc.read_json(path)!=protocol: raise ValueError('Protocol changed; use new output directory')
    pc.write_json(path,protocol)
    conditions={'original_full':arrays,'original_anterior':pc.mask_arrays(arrays,front),'ocular_regressed_full':clean,'ocular_regressed_anterior':pc.mask_arrays(clean,front)}
    with ExitStack() as stack:
        stack.enter_context(pc.model_context(a.models))
        for m in a.models:
            for name,aa in conditions.items():
                dest=out/'results'/f'{m}_{name}.json'
                if dest.exists():continue
                stats,rows=pc.evaluate_plan(aa,groups,profiles,plan,m,'eeg',pc.frozen_params(a.task,m),pc.graph_for(a.task,cfg,m),out/'_tmp'/dest.stem,seed_base=0)
                rec=dict(model=m,condition=name,ba=float(np.mean([s['balanced_accuracy'] for s in stats])),auc=float(np.mean([s['auc'] for s in stats])),splits=stats,predictions=rows)
                pc.write_json(dest,rec); print(m,name,rec['ba'],rec['auc'],flush=True)
if __name__=='__main__':main()
