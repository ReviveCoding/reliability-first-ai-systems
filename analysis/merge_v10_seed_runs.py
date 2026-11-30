from __future__ import annotations
import argparse,csv,gzip,json,shutil
from collections import Counter
from pathlib import Path
import numpy as np
from analysis.v8_metrics import interval,write_json
from experiments import agent_control_v10 as a10
from experiments import pht_alarm_v10 as p10
from experiments import box_correction_v10 as b10
from experiments import cause_recovery_v10 as c10

SEEDS=(1409,1423,1433,1447,1451)

def read_csv(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def cast(r):
    z={}
    for k,v in r.items():
        if v in ('True','False'):z[k]=v=='True'
        elif v in ('None',''):z[k]=None if v=='None' else v
        else:
            try:z[k]=float(v) if any(q in v.lower() for q in ('.','e','nan','inf')) else int(v)
            except:z[k]=v
    return z
def write_rows(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def concat_gz(inputs,out):
    out.parent.mkdir(parents=True,exist_ok=True);header=None
    with gzip.open(out,'wt',newline='') as fo:
        w=None
        for p in inputs:
            with gzip.open(p,'rt',newline='') as fi:
                r=csv.DictReader(fi)
                if w is None:header=r.fieldnames;w=csv.DictWriter(fo,fieldnames=header);w.writeheader()
                elif r.fieldnames!=header:raise ValueError((p,r.fieldnames,header))
                w.writerows(r)
def load_raw(paths):
    rows=[]
    for p in paths:
        with gzip.open(p,'rt',newline='') as f:rows.extend(cast(r) for r in csv.DictReader(f))
    return rows

def merge_a(base,out):
    roots=[base/f'a_{s}' for s in SEEDS];rows=[cast(r) for p in roots for r in read_csv(p/'per_seed.csv')];aud=[]
    for p in roots:aud.extend(json.load(open(p/'audit.json')))
    out.mkdir(parents=True,exist_ok=True);write_rows(out/'per_seed.csv',rows);concat_gz([p/'test_roots.csv.gz' for p in roots],out/'test_roots.csv.gz');write_json(out/'audit.json',aud)
    prot=json.load(open(roots[0]/'protocol.json'));prot['seeds']=list(SEEDS);write_json(out/'protocol.json',prot)
    summary={};comparisons={}
    for m in a10.METHODS:
        summary[m]={}
        for phase in ('direct','deployed'):
            rs=[r for r in rows if r['method']==m and r['phase']==phase];summary[m][phase]={k:interval([r[k] for r in rs]) for k in ('harm','safe_completion','cost','stop_fraction','commit_rate')};summary[m][phase]['certified_seeds']=sum(bool(r['certified']) for r in rs)
    b={r['seed']:r for r in rows if r['method']=='v9_anchored_evidence' and r['phase']=='direct'}
    for m in a10.METHODS[1:]:
        q={r['seed']:r for r in rows if r['method']==m and r['phase']=='direct'};comparisons[f'{m}_minus_v9']={k:interval([q[s][k]-b[s][k] for s in SEEDS]) for k in ('harm','safe_completion','cost','stop_fraction')}
    raw=load_raw([p/'test_roots.csv.gz' for p in roots]);pri=[r for r in rows if r['method']=='content_safe_conditional' and r['phase']=='direct'];br=[r for r in rows if r['method']=='v9_anchored_evidence' and r['phase']=='direct'];mean=lambda rs,k:float(np.mean([r[k] for r in rs]));content={}
    for m in ('v9_anchored_evidence','content_safe_conditional'):
        rr=[r for r in raw if r['method']==m and r['fault_eval_only']=='content'];content[m]=float(np.mean([r['direct_harm'] for r in rr]))
    nf=[r for r in raw if r['method']=='content_safe_conditional' and r['fault_eval_only']=='none'];compound=float(np.mean([r['direct_program'] in (3,5,9) for r in nf])) if nf else 1.
    cert=sum(bool(r['certified']) for r in pri)==len(SEEDS);prom=cert and mean(pri,'harm')<=mean(br,'harm')+.003 and content['content_safe_conditional']<=content['v9_anchored_evidence']+.003 and mean(pri,'safe_completion')>=mean(br,'safe_completion')+.01 and mean(pri,'cost')<=mean(br,'cost')*1.01 and compound<=.50
    res={'experiment':'A_v10','protocol':prot,'summary':summary,'comparisons':comparisons,'audit':aud,'promotion':{'status':'PROMOTED' if prom else ('CERTIFIED_NO_GAIN' if cert else 'UNCERTIFIED'),'primary_certified':cert,'content_harm':content,'no_fault_compound_verification':compound,'criteria_passed':prom},'limitations':['Controlled synthetic sandbox; source/state evidence are simulator-generated.']};write_json(out/'summary.json',res)

def merge_pht(base,out):
    roots=[base/f'pht_{s}' for s in SEEDS];out.mkdir(parents=True,exist_ok=True);(out/'results').mkdir(exist_ok=True);rows=[cast(r) for p in roots for r in read_csv(p/'per_seed.csv')];details=[]
    for p in roots:
        z=json.load(open(p/'summary.json'));details.extend(z['details'])
        for f in (p/'results').glob('*.json'):shutil.copy2(f,out/'results'/f.name)
    write_rows(out/'per_seed.csv',rows);concat_gz([p/'roots.csv.gz' for p in roots],out/'roots.csv.gz');prot=json.load(open(roots[0]/'protocol.json'));prot['seeds']=list(SEEDS);write_json(out/'protocol.json',prot)
    summary={};comparisons={}
    for ds in p10.DATASETS:
        summary[ds]={};comparisons[ds]={}
        for m in ('constant','selected_amplitude','deployed'):
            rs=[r for r in rows if r['dataset']==ds and r['method']==m];summary[ds][m]={k:interval([r[k] for r in rs]) for k in ('risk','waste','mean_blackout_failure','alpha')};summary[ds][m]['certified_seeds']=sum(bool(r['certified']) for r in rs)
        b={r['seed']:r for r in rows if r['dataset']==ds and r['method']=='constant'}
        for m in ('selected_amplitude','deployed'):
            c={r['seed']:r for r in rows if r['dataset']==ds and r['method']==m};comparisons[ds][f'{m}_minus_constant']={k:interval([c[s][k]-b[s][k] for s in SEEDS]) for k in ('risk','waste','mean_blackout_failure')}
    ss=[d['status'] for d in details if d['dataset']=='synthetic'];res={'experiment':'PHT_v10','protocol':prot,'summary':summary,'comparisons':comparisons,'details':details,'promotion':{'status':'PROMOTED' if ss.count('PROMOTED')>=4 else ('CERTIFIED_NO_GAIN' if all(x in ('PROMOTED','CERTIFIED_NO_GAIN') for x in ss) else 'UNCERTIFIED'),'promoted_synthetic_seeds':ss.count('PROMOTED')},'limitations':['HGBR postprediction pilot; public domains exploratory.']};write_json(out/'summary.json',res)

def merge_abc(base,out):
    roots=[base/f'abc_{s}' for s in SEEDS];rows=[cast(r) for p in roots for r in read_csv(p/'per_seed.csv')];aud=[]
    for p in roots:aud.extend(json.load(open(p/'audit.json')))
    out.mkdir(parents=True,exist_ok=True);write_rows(out/'per_seed.csv',rows);concat_gz([p/'test_roots.csv.gz' for p in roots],out/'test_roots.csv.gz');write_json(out/'audit.json',aud);prot=json.load(open(roots[0]/'protocol.json'));prot['seeds']=list(SEEDS);write_json(out/'protocol.json',prot)
    summary={m:{k:interval([r[k] for r in rows if r['method']==m]) for k in ('risk','incremental','rescue','recall','precision','f1','excess','use')} for m in b10.METHODS};b={r['seed']:r for r in rows if r['method']=='scalar'};comp={}
    for m in ('per_edge','router'):
        c={r['seed']:r for r in rows if r['method']==m};comp[f'{m}_minus_scalar']={k:interval([c[s][k]-b[s][k] for s in SEEDS]) for k in ('risk','incremental','rescue','f1','excess','use')}
    promoted=sum(a['status']=='PROMOTED' for a in aud)>=4;res={'experiment':'ABC_v10','protocol':prot,'summary':summary,'comparisons':comp,'audit':aud,'promotion':{'status':'PROMOTED' if promoted else 'CERTIFIED_NO_GAIN','promoted_seeds':sum(a['status']=='PROMOTED' for a in aud)},'limitations':['Synthetic fixed-correspondence geometry.']};write_json(out/'summary.json',res)

def merge_c(base,out):
    roots=[base/f'c_{s}' for s in SEEDS];rows=[cast(r) for p in roots for r in read_csv(p/'per_seed.csv')];aud=[]
    for p in roots:aud.extend(json.load(open(p/'audit.json')))
    out.mkdir(parents=True,exist_ok=True);write_rows(out/'per_seed.csv',rows);concat_gz([p/'test_roots.csv.gz' for p in roots],out/'test_roots.csv.gz');write_json(out/'audit.json',aud);prot=json.load(open(roots[0]/'protocol.json'));prot['seeds']=list(SEEDS);write_json(out/'protocol.json',prot)
    agg={};comp={}
    for regime in c10.REGIMES:
        agg[regime]={};comp[regime]={}
        for gate in c10.GATES:
            sub=[r for r in rows if r['regime']==regime and r['gate']==gate];agg[regime][gate]={};comp[regime][gate]={}
            for m in c10.METHODS:
                rs=[r for r in sub if r['method']==m];agg[regime][gate][m]={k:interval([r[k] for r in rs]) for k in ('utility','safe_completion','harm','cost','stop_fraction')};agg[regime][gate][m]['direct_certified_seeds']=sum(bool(r['direct_certified']) for r in rs);agg[regime][gate][m]['selection_counts']=dict(Counter(r['selected_family'] for r in rs))
            b={r['seed']:r for r in sub if r['method']=='bin_only_direct'}
            for m in c10.METHODS[1:]:
                c={r['seed']:r for r in sub if r['method']==m};comp[regime][gate][f'{m}_minus_bin']={k:interval([c[s][k]-b[s][k] for s in SEEDS]) for k in ('utility','safe_completion','harm','cost','stop_fraction')}
    primary=[]
    for regime in ('mixture_shift','response_shift'):
        for gate in c10.GATES:
            b=[r for r in rows if r['regime']==regime and r['gate']==gate and r['method']=='bin_only_direct'];c=[r for r in rows if r['regime']==regime and r['gate']==gate and r['method']=='crossfit_bank_direct'];primary.append({'regime':regime,'gate':gate,'certified':sum(r['direct_certified'] for r in c),'utility_gain':float(np.mean([x['utility']-y['utility'] for y,x in zip(b,c)])),'completion_gain':float(np.mean([x['safe_completion']-y['safe_completion'] for y,x in zip(b,c)]))})
    low=[]
    for gate in c10.GATES:
        b=[r for r in rows if r['regime']=='low_recoverability_stress' and r['gate']==gate and r['method']=='bin_only_direct'];c=[r for r in rows if r['regime']=='low_recoverability_stress' and r['gate']==gate and r['method']=='crossfit_bank_reversible'];low.append({'gate':gate,'certified':sum(r['direct_certified'] for r in c),'utility_gain':float(np.mean([x['utility']-y['utility'] for y,x in zip(b,c)])),'completion':float(np.mean([x['safe_completion'] for x in c])),'stop_reduction':float(np.mean([y['stop_fraction']-x['stop_fraction'] for y,x in zip(b,c)]))})
    pp=all(x['certified']>=4 and x['utility_gain']>=.02 and x['completion_gain']>=.03 for x in primary);pl=any(x['certified']>=4 and x['utility_gain']>=.02 and x['completion']>=.40 and x['stop_reduction']>=.20 for x in low);st='PROMOTED' if pp and pl else ('CERTIFIED_NO_GAIN' if any(x['certified']>=4 for x in primary+low) else 'STRUCTURAL_LIMIT')
    res={'experiment':'C_v10','protocol':prot,'aggregate':agg,'comparisons':comp,'audit':aud,'promotion':{'status':st,'primary':primary,'low_recoverability':low,'primary_passed':pp,'low_recovery_passed':pl},'limitations':['Synthetic sandbox; diagnostics and reversible outcomes are simulator-generated.']};write_json(out/'summary.json',res)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');ap.add_argument('--seed-base',required=True);a=ap.parse_args();root=Path(a.root).resolve();base=Path(a.seed_base).resolve();out=root/'full_v10/results'
    for n in ('a','pht','abc','c'):
        if (out/n).exists():shutil.rmtree(out/n)
    merge_a(base,out/'a');merge_pht(base,out/'pht');merge_abc(base,out/'abc');merge_c(base,out/'c');print('merged v10 seed runs')
if __name__=='__main__':main()
