"""Independent recomputation of v8 saved summaries from raw result rows."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, math
from pathlib import Path
import pandas as pd

TOL=1e-12

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b): return (pd.isna(a) and pd.isna(b)) or abs(float(a)-float(b))<=TOL

def check(name,a,b,checks,errors):
    checks.append((name,float(a) if a is not None and not pd.isna(a) else None,float(b) if b is not None and not pd.isna(b) else None))
    if not close(a,b): errors.append({'name':name,'saved':a,'recomputed':b,'abs_error':abs(float(a)-float(b))})

def verify_a(run,checks,errors):
    ps=pd.read_csv(run/'results/a/per_seed.csv'); raw=pd.read_csv(run/'results/a/test_roots.csv.gz')
    keys=['seed','regime','method']
    direct=raw.groupby(keys,sort=False).agg(harm=('direct_harm','mean'),safe_completion=('direct_safe_completion','mean'),cost=('direct_cost','mean'),stop_fraction=('direct_stopped','mean'),commit_rate=('direct_committed','mean'))
    deployed=raw.groupby(keys,sort=False).agg(harm=('deployed_harm','mean'),safe_completion=('deployed_safe_completion','mean'),cost=('deployed_cost','mean'),stop_fraction=('deployed_stopped','mean'),commit_rate=('deployed_committed','mean'))
    for _,r in ps.iterrows():
        z=(direct if r.phase=='direct' else deployed).loc[(r.seed,r.regime,r.method)]
        for k in ('harm','safe_completion','cost','stop_fraction','commit_rate'):
            check(f"A/{r.seed}/{r.regime}/{r.method}/{r.phase}/{k}",r[k],z[k],checks,errors)
    return len(raw)

def verify_pht(run,checks,errors):
    ps=pd.read_csv(run/'results/pht/per_seed.csv'); raw=pd.read_csv(run/'results/pht/roots.csv.gz')
    g=raw.groupby(['seed','dataset','method'],sort=False).agg(risk=('unsafe','mean'),waste=('waste','mean'),mean_blackout_failure=('mean_blackout_failure','mean'),head_rate=('used_head','mean'))
    for _,r in ps.iterrows():
        z=g.loc[(r.seed,r.dataset,r.method)]
        for k in ('risk','waste','mean_blackout_failure','head_rate'): check(f"PHT/{r.seed}/{r.dataset}/{r.method}/{k}",r[k],z[k],checks,errors)
    return len(raw)

def verify_abc(run,checks,errors):
    ps=pd.read_csv(run/'results/abc/per_seed.csv'); raw=pd.read_csv(run/'results/abc/test_roots.csv.gz')
    g=raw.groupby(['seed','method'],sort=False).agg(risk=('risk','mean'),incremental_failure=('incremental_failure','mean'),rescue=('rescue','mean'),recall=('recall','mean'),precision=('precision','mean'),f1=('f1','mean'),excess=('excess','mean'),edge_rate=('used_per_edge','mean'))
    for _,r in ps.iterrows():
        z=g.loc[(r.seed,r.method)]
        for k in ('risk','incremental_failure','rescue','recall','precision','f1','excess','edge_rate'): check(f"ABC/{r.seed}/{r.method}/{k}",r[k],z[k],checks,errors)
    return len(raw)

def verify_c(run,checks,errors):
    ps=pd.read_csv(run/'results/c/per_seed.csv'); raw=pd.read_csv(run/'results/c/test_roots.csv.gz')
    raw['utility']=raw['success']-raw['cost']
    g=raw.groupby(['seed','regime','tier','budget','gate','method'],sort=False).agg(utility=('utility','mean'),safe_completion=('safe_completion','mean'),harm=('harm','mean'),cost=('cost','mean'),stop_fraction=('stop','mean'))
    for _,r in ps.iterrows():
        z=g.loc[(r.seed,r.regime,r.tier,r.budget,r.gate,r.method)]
        for k in ('utility','safe_completion','harm','cost','stop_fraction'): check(f"C/{r.seed}/{r.tier}/{r.regime}/{r.budget}/{r.gate}/{r.method}/{k}",r[k],z[k],checks,errors)
    return len(raw)

def verify_hashes(pkg,run,checks,errors):
    mapping={'a':'agent_control_v8.py','pht':'pht_alarm_v8.py','abc':'box_correction_v8.py','c':'cause_recovery_v8.py'}
    for key,src in mapping.items():
        protocol=json.loads((run/f'results/{key}/protocol.json').read_text())
        actual=sha(pkg/'experiments'/src); saved=protocol['source_sha256']
        checks.append((f'hash/{key}',saved,actual))
        if saved!=actual: errors.append({'name':f'hash/{key}','saved':saved,'actual':actual})

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--package-root',default='.'); ap.add_argument('--run-root',default='full_v8')
    args=ap.parse_args(); pkg=Path(args.package_root).resolve(); run=Path(args.run_root).resolve()
    checks=[]; errors=[]
    counts={'A':verify_a(run,checks,errors),'PHT':verify_pht(run,checks,errors),'ABC':verify_abc(run,checks,errors),'C':verify_c(run,checks,errors)}
    verify_hashes(pkg,run,checks,errors)
    integration=json.loads((run/'results/integration/summary.json').read_text())
    if integration.get('executed_factorial') is not False and integration.get('status')!='COMPLETED': errors.append({'name':'integration/status','value':integration})
    max_err=max([e.get('abs_error',0) for e in errors] or [0.0])
    receipt={'passed':not errors,'n_checks':len(checks),'raw_row_counts':counts,'max_abs_error':max_err,'errors':errors,'integration_status':integration.get('status'),'package_root':str(pkg),'run_root':str(run)}
    (run/'results/verification_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))
    if errors: raise SystemExit(1)

if __name__=='__main__': main()
