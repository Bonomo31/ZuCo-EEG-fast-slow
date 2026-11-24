#!/usr/bin/env python3
"""Equal window count per reader; same frozen holdout pipeline. No raw files changed.
This controls total window exposure, not sentence duration or within-window timing.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import pandas as pd
import paper_common as pc

class Selected:
    def __init__(self, base, idx):
        self.base, self.idx = base, np.asarray(idx)
        self.shape = (len(idx), *base.shape[1:])
        self.dtype = base.dtype
    def __len__(self): return len(self.idx)
    def __getitem__(self, key): return self.base[self.idx[key]]
    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.base[self.idx], dtype=dtype)

def subset_groups(g, idx, n):
    # Only accept an unambiguous per-window vector; never guess group semantics.
    if isinstance(g, (np.ndarray, list, tuple, pd.Series)):
        a = np.asarray(g)
        if a.ndim == 1 and len(a) == n:
            return np.unique(a[idx], return_inverse=True)[1]
    raise ValueError(f'Unsupported groups representation: {type(g)}, shape={getattr(g,"shape",None)}. Inspect original loader before adapting.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', default=['TCFormer',pc.RATIO]); p.add_argument('--splits',type=int,default=5)
    p.add_argument('--windows',type=int,default=0,help='0: minimum available across cohort; label-blind but cohort-adaptive')
    p.add_argument('--draws',type=int,default=3); p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--task',choices=['NR','TSR'],default='TSR'); p.add_argument('--output',type=Path,default=pc.ROOT/'runs/paper_fixed_exposure_v1')
    p.add_argument('--check-only',action='store_true'); p.add_argument('--report',action='store_true'); a=p.parse_args(); out=a.output
    if a.report:
        records=[pc.read_json(f) for f in sorted((out/'results').glob('*.json'))]; print(pd.DataFrame([{k:v for k,v in r.items() if k not in ('splits','predictions')} for r in records]).to_string(index=False)); return
    pc.check_models(a.models)
    arrays,groups,profiles,cfg,_=pc.load_zuco2(a.task,['eeg']); subjects=profiles.Subject.tolist()
    counts={s:len(arrays[s,'eeg']) for s in subjects}; k=a.windows or min(counts.values())
    if not 0<k<=min(counts.values()) or a.draws<1: raise ValueError('Invalid window count/draws')
    print('Original counts:',counts,'Equal count:',k,flush=True)
    plan=pc.common.make_plan(profiles,a.splits,.3,42)
    protocol=dict(task=a.task,splits=a.splits,windows=k,seed=a.seed,subjects=subjects,counts=counts,plan=plan)
    path=out/'protocol.json'
    if path.exists() and pc.read_json(path)!=protocol: raise ValueError('Protocol changed; use a new output directory')
    for d in range(a.draws):
        rng=np.random.default_rng(a.seed+d); indices={s:np.sort(rng.choice(counts[s],k,replace=False)) for s in subjects}
        aa={(s,'eeg'):Selected(arrays[s,'eeg'],indices[s]) for s in subjects}
        gg={s:subset_groups(groups[s],indices[s],counts[s]) for s in subjects}
        print('Draw',d,'validated',flush=True)
        if a.check_only: continue
        pc.write_json(path,protocol); pc.write_json(out/f'indices_{d}.json',indices)
        with ExitStack() as stack:
            stack.enter_context(pc.model_context(a.models))
            for m in a.models:
                dest=out/'results'/f'{m}_draw{d}.json'
                if dest.exists(): continue
                stats,rows=pc.evaluate_plan(aa,gg,profiles,plan,m,'eeg',pc.frozen_params(a.task,m),pc.graph_for(a.task,cfg,m),out/'_tmp'/dest.stem,seed_base=0)
                rec=dict(model=m,draw=d,windows=k,ba=float(np.mean([s['balanced_accuracy'] for s in stats])),auc=float(np.mean([s['auc'] for s in stats])),splits=stats,predictions=rows)
                pc.write_json(dest,rec); print(m,d,rec['ba'],rec['auc'],flush=True)
if __name__=='__main__': main()
