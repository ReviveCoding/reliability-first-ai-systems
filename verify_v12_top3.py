from __future__ import annotations
import csv,gzip,json,math,subprocess,sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT/'full_v12'/'results'
REPORTS=ROOT/'full_v12'/'reports'
TOL=1e-10

def close(a,b,tol=TOL): return math.isclose(float(a),float(b),rel_tol=0.0,abs_tol=tol)
def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8') as f: yield from csv.DictReader(f)
def read_gz(path):
    with gzip.open(path,'rt',newline='',encoding='utf-8') as f: yield from csv.DictReader(f)
def add(checks,errors,track,key,metric,actual,expected):
    ok=close(actual,expected);err=abs(float(actual)-float(expected))
    checks.append({'track':track,'key':repr(key),'metric':metric,'actual':float(actual),'expected':float(expected),'abs_error':err,'ok':ok})
    if not ok: errors.append(f'{track} mismatch {key} {metric}: {actual} vs {expected}')
def avg(x,n): return x/n if n else float('nan')

def aggregate(path,keyfn,fields,extra=None):
    sums=defaultdict(lambda:defaultdict(float));counts=defaultdict(int);total=0
    for r in read_gz(path):
        k=keyfn(r);counts[k]+=1;total+=1
        for out,col in fields.items(): sums[k][out]+=float(r[col])
        if extra: extra(sums[k],r)
    return {k:{m:avg(v,counts[k]) for m,v in d.items()} for k,d in sums.items()},total

def verify_a(checks,errors):
    base=RESULTS/'a'
    agg,total=aggregate(base/'test_roots.csv.gz',lambda r:(int(r['seed']),r['method']),{'harm':'harm','safe_completion':'safe_completion','cost':'cost','fallback_fraction':'fallback'})
    for p in read_csv(base/'per_seed.csv'):
        k=(int(p['seed']),p['method'])
        for m,v in agg[k].items(): add(checks,errors,'A',k,m,v,float(p[m]))
    return total

def verify_abc(checks,errors):
    base=RESULTS/'abc'
    mapping={'risk':'risk','incremental':'incremental_failure','rescue':'rescue','recall':'recall','precision':'precision','f1':'f1','excess':'excess','use':'selected','mean_alpha':'mean_alpha'}
    agg,total=aggregate(base/'test_roots.csv.gz',lambda r:(int(r['seed']),r['method']),mapping)
    for p in read_csv(base/'per_seed.csv'):
        k=(int(p['seed']),p['method'])
        for m,v in agg[k].items(): add(checks,errors,'ABC',k,m,v,float(p[m]))
    return total

def verify_c(checks,errors):
    base=RESULTS/'c_mix'
    agg,total=aggregate(base/'test_roots.csv.gz',lambda r:(int(r['seed']),r['regime'],r['gate'],r['method']),{'safe_completion':'safe_completion','harm':'harm','cost':'cost','stop_fraction':'stop'})
    for p in read_csv(base/'per_seed.csv'):
        k=(int(p['seed']),p['regime'],p['gate'],p['method']);vals=agg[k];vals['utility']=vals['safe_completion']-vals['cost']
        for m,v in vals.items(): add(checks,errors,'C_Mix',k,m,v,float(p[m]))
    return total

def main():
    REPORTS.mkdir(parents=True,exist_ok=True);errors=[];checks=[]
    required=[RESULTS/t/'summary.json' for t in ('a','abc','c_mix')]
    for p in required:
        if not p.exists(): errors.append(f'Missing required file: {p}')
    counts={}
    if not errors:
        counts={'A_raw_rows':verify_a(checks,errors),'ABC_raw_rows':verify_abc(checks,errors),'C_Mix_raw_rows':verify_c(checks,errors)}
    pr=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=ROOT,text=True,capture_output=True)
    if pr.returncode!=0: errors.append('pytest failed:\n'+pr.stdout+'\n'+pr.stderr)
    receipt={'experiment':'AI_Reliability_v12_Top3_verification','status':'PASS' if not errors else 'FAIL','numeric_checks':len(checks),'numeric_checks_passed':sum(c['ok'] for c in checks),'numeric_checks_failed':sum(not c['ok'] for c in checks),'max_absolute_error':max((c['abs_error'] for c in checks),default=0.0),'row_counts':counts,'total_raw_rows':sum(counts.values()),'pytest_returncode':pr.returncode,'pytest_output':pr.stdout.strip(),'errors':errors}
    (REPORTS/'AI_Reliability_Revision_v12_Top3_Verification_Receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt,indent=2));raise SystemExit(0 if not errors else 1)
if __name__=='__main__': main()
