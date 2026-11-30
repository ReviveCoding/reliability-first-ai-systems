from __future__ import annotations
import json, math
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'full_v7'/'reports'/'v7'
TOL=1e-12
checks=[]
max_err=0.0

def record(name,err,note=''):
    global max_err
    err=float(err);max_err=max(max_err,err)
    checks.append({'check':name,'max_abs_error':err,'passed':bool(err<=TOL),'note':note})
    if err>TOL: raise AssertionError(f'{name}: {err}')

def err_series(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    return float(np.max(np.abs(a-b))) if len(a) else 0.0

# A raw -> per seed
p=pd.read_csv(BASE/'a'/'per_seed.csv')
r=pd.read_csv(BASE/'a'/'test_roots.csv.gz')
g=r.groupby(['seed','regime','method'],as_index=False).agg(harm=('harm','mean'),safe_completion=('safe_completion','mean'),cost=('cost','mean'),stop_fraction=('stopped','mean'))
m=p.merge(g,on=['seed','regime','method'],suffixes=('_reported','_raw'),validate='one_to_one')
for k in ['harm','safe_completion','cost','stop_fraction']:
    record(f'A raw->{k}',err_series(m[f'{k}_reported'],m[f'{k}_raw']),f'n={len(m)}')
# A per seed -> summary
s=json.load(open(BASE/'a'/'summary.json'))['summary']
for regime in sorted(p.regime.unique()):
  for method in sorted(p.method.unique()):
    q=p[(p.regime==regime)&(p.method==method)]
    for k in ['harm','safe_completion','cost','stop_fraction','worst_group_harm','worst_group_completion']:
      record(f'A summary {regime}/{method}/{k}',abs(float(q[k].mean())-float(s[regime][method][k]['mean'])))

# PHT raw -> per seed
p=pd.read_csv(BASE/'pht'/'per_seed.csv')
r=pd.read_csv(BASE/'pht'/'roots.csv.gz')
g=r.groupby(['seed','dataset','method'],as_index=False).agg(risk=('unsafe','mean'),waste=('waste','mean'),mean_blackout_failure=('mean_blackout_failure','mean'),head_rate=('used_head','mean'))
m=p.merge(g,on=['seed','dataset','method'],suffixes=('_reported','_raw'),validate='one_to_one')
for k in ['risk','waste','mean_blackout_failure','head_rate']:
    record(f'PHT raw->{k}',err_series(m[f'{k}_reported'],m[f'{k}_raw']),f'n={len(m)}')
s=json.load(open(BASE/'pht'/'summary.json'))['summary']
for ds in sorted(p.dataset.unique()):
  for method in sorted(p.method.unique()):
    q=p[(p.dataset==ds)&(p.method==method)]
    for k in ['risk','waste','mean_blackout_failure','head_rate']:
      record(f'PHT summary {ds}/{method}/{k}',abs(float(q[k].mean())-float(s[ds][method][k]['mean'])))

# ABC raw -> per seed
p=pd.read_csv(BASE/'abc'/'per_seed.csv')
r=pd.read_csv(BASE/'abc'/'test_roots.csv.gz')
g=r.groupby(['seed','method'],as_index=False).agg(risk=('risk','mean'),recall=('recall','mean'),precision=('precision','mean'),f1=('f1','mean'),excess=('excess','mean'),per_edge_rate=('used_per_edge','mean'))
m=p.merge(g,on=['seed','method'],suffixes=('_reported','_raw'),validate='one_to_one')
for k in ['risk','recall','precision','f1','excess','per_edge_rate']:
    record(f'ABC raw->{k}',err_series(m[f'{k}_reported'],m[f'{k}_raw']),f'n={len(m)}')
s=json.load(open(BASE/'abc'/'summary.json'))['summary']
for method in sorted(p.method.unique()):
    q=p[p.method==method]
    for k in ['risk','recall','precision','f1','excess','per_edge_rate','lambda_value']:
      record(f'ABC summary {method}/{k}',abs(float(q[k].mean())-float(s[method][k]['mean'])))

# C raw -> per seed
p=pd.read_csv(BASE/'c'/'per_seed.csv')
r=pd.read_csv(BASE/'c'/'test_roots.csv.gz')
r['utility']=r['success']-r['cost']
g=r.groupby(['seed','regime','budget','gate','method'],as_index=False).agg(utility=('utility','mean'),safe_completion=('safe_completion','mean'),harm=('harm','mean'),cost=('cost','mean'),stop_fraction=('stop','mean'))
m=p.merge(g,on=['seed','regime','budget','gate','method'],suffixes=('_reported','_raw'),validate='one_to_one')
for k in ['utility','safe_completion','harm','cost','stop_fraction']:
    record(f'C raw->{k}',err_series(m[f'{k}_reported'],m[f'{k}_raw']),f'n={len(m)}')
s=json.load(open(BASE/'c'/'summary.json'))['aggregate']
for reg in sorted(p.regime.unique()):
  for budget in sorted(p.budget.unique()):
   for gate in sorted(p.gate.unique()):
    for method in sorted(p.method.unique()):
      q=p[(p.regime==reg)&(p.budget==budget)&(p.gate==gate)&(p.method==method)]
      for k in ['utility','safe_completion','harm','cost','stop_fraction']:
       record(f'C summary {reg}/{budget}/{gate}/{method}/{k}',abs(float(q[k].mean())-float(s[reg][str(budget)][gate][method][k]['mean'])))

# Integration per seed -> summary
p=pd.read_csv(BASE/'integration'/'per_seed.csv')
s=json.load(open(BASE/'integration'/'summary.json'))['summary']
for reg in sorted(p.regime.unique()):
 for gate in sorted(p.gate.unique()):
  for method in sorted(p.method.unique()):
   q=p[(p.regime==reg)&(p.gate==gate)&(p.method==method)]
   for k in ['utility','safe_completion','harm','cost','stop_fraction']:
    record(f'INT summary {reg}/{gate}/{method}/{k}',abs(float(q[k].mean())-float(s[reg][gate][method][k]['mean'])))
   record(f'INT summary {reg}/{gate}/{method}/certified',abs(float(q.certified.sum())-float(s[reg][gate][method]['certified_seeds'])))

receipt={
 'status':'PASS',
 'tolerance':TOL,
 'max_abs_error':max_err,
 'checks_count':len(checks),
 'raw_rows':{
  'A':int(pd.read_csv(BASE/'a'/'test_roots.csv.gz',usecols=['seed']).shape[0]),
  'PHT':int(pd.read_csv(BASE/'pht'/'roots.csv.gz',usecols=['seed']).shape[0]),
  'ABC':int(pd.read_csv(BASE/'abc'/'test_roots.csv.gz',usecols=['seed']).shape[0]),
  'C':int(pd.read_csv(BASE/'c'/'test_roots.csv.gz',usecols=['seed']).shape[0]),
 },
 'checks':checks,
 'limitations':['Integration has per-seed aggregate verification but no root-level export.','All experiments are synthetic or simulated; PHT public data remain simulated run-to-failure trajectories.']
}
path=BASE/'verification_v7.json';path.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='checks'},indent=2))
