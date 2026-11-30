from __future__ import annotations
import csv,gzip,json,subprocess,sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
RES=ROOT/'full_v9/results';REP=ROOT/'full_v9/reports'
TOL=1e-12

def load_csv(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))
def num(v):
    try:return float(v)
    except:return v

def compare(a,b,label,checks):
    err=abs(float(a)-float(b));checks.append((label,err));
    if err>TOL:raise AssertionError(f'{label}: {a} != {b}, err={err}')

def stream(path,fields,key_fields,value_fields):
    agg=defaultdict(lambda:[0]+[0.0]*len(value_fields))
    with gzip.open(path,'rt',newline='') as f:
        for r in csv.DictReader(f):
            key=tuple(r[k] for k in key_fields);z=agg[key];z[0]+=1
            for j,k in enumerate(value_fields,1):z[j]+=float(r[k])
    return {k:{'n':v[0],**{name:v[j]/v[0] for j,name in enumerate(value_fields,1)}} for k,v in agg.items()}

def main():
    checks=[]
    required=[RES/'a/summary.json',RES/'pht/summary.json',RES/'abc/summary.json',RES/'c/summary.json',RES/'integration/summary.json',RES/'AI_Reliability_Revision_v9_Summary.json',REP/'AI_Reliability_Revision_v9_Analysis_KO.md']
    for p in required:
        if not p.exists() or p.stat().st_size==0:raise AssertionError(f'missing {p}')
    # A root replay.
    aa=stream(RES/'a/test_roots.csv.gz',None,('seed','regime','method'),('direct_harm','direct_safe_completion','direct_cost','deployed_harm','deployed_safe_completion','deployed_cost'))
    for r in load_csv(RES/'a/per_seed.csv'):
        key=(r['seed'],r['regime'],r['method']);phase=r['phase'];z=aa[key]
        pref='direct' if phase=='direct' else 'deployed'
        for met,col in [('harm',f'{pref}_harm'),('safe_completion',f'{pref}_safe_completion'),('cost',f'{pref}_cost')]:compare(z[col],r[met],f'A {key} {phase} {met}',checks)
    # PHT root replay.
    pp=stream(RES/'pht/roots.csv.gz',None,('seed','dataset','method'),('unsafe','waste','mean_blackout_failure'))
    for r in load_csv(RES/'pht/per_seed.csv'):
        key=(r['seed'],r['dataset'],r['method']);z=pp[key]
        compare(z['unsafe'],r['risk'],f'PHT {key} risk',checks);compare(z['waste'],r['waste'],f'PHT {key} waste',checks);compare(z['mean_blackout_failure'],r['mean_blackout_failure'],f'PHT {key} blackout',checks)
    # ABC replay.
    bb=stream(RES/'abc/test_roots.csv.gz',None,('seed','method'),('risk','incremental','rescue','recall','precision','f1','excess','use'))
    for r in load_csv(RES/'abc/per_seed.csv'):
        key=(r['seed'],r['method']);z=bb[key]
        for met in ('risk','incremental','rescue','recall','precision','f1','excess','use'):compare(z[met],r[met],f'ABC {key} {met}',checks)
    # C replay.
    cc=stream(RES/'c/test_roots.csv.gz',None,('seed','regime','tier','gate','method'),('harm','safe_completion','cost','stop'))
    for r in load_csv(RES/'c/per_seed.csv'):
        key=(r['seed'],r['regime'],r['tier'],r['gate'],r['method']);z=cc[key]
        compare(z['harm'],r['harm'],f'C {key} harm',checks);compare(z['safe_completion'],r['safe_completion'],f'C {key} safe',checks);compare(z['cost'],r['cost'],f'C {key} cost',checks);compare(z['stop'],r['stop_fraction'],f'C {key} stop',checks);compare(z['safe_completion']-z['cost'],r['utility'],f'C {key} utility',checks)
    # Tests.
    proc=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,text=True,capture_output=True,check=True)
    log=proc.stdout+proc.stderr;(REP/'all_tests_v9.log').write_text(log)
    last=[x for x in log.splitlines() if 'passed' in x][-1]
    receipt={'status':'PASS','numeric_checks':len(checks),'max_abs_error':max(e for _,e in checks) if checks else 0.0,'test_result':last,'required_files':len(required),'notes':['Raw-policy branches sharing one root are not independent samples.','The verification recomputes saved aggregates; it does not establish external validity.']}
    (RES/'verification_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
