from __future__ import annotations

import csv, gzip, json, shutil
from collections import Counter
from pathlib import Path

from analysis.v8_metrics import interval, write_json
from experiments import agent_control_v3 as av3
from experiments import agent_control_v9 as a9
from experiments import pht_alarm_v9 as p9
from experiments import box_correction_v9 as b9
from experiments import cause_recovery_v9 as c9

SEEDS=(1301,1303,1307,1319,1327)


def read_csv(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))

def cast_row(row):
    out={}
    for k,v in row.items():
        if v in ('True','False'):out[k]=v=='True'
        else:
            try:
                out[k]=float(v) if any(c in v.lower() for c in ('.','e','nan','inf')) else int(v)
            except Exception:out[k]=v
    return out

def write_rows(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def concat_gz(inputs,out):
    out.parent.mkdir(parents=True,exist_ok=True)
    header=None
    with gzip.open(out,'wt',newline='') as fo:
        writer=None
        for path in inputs:
            with gzip.open(path,'rt',newline='') as fi:
                r=csv.DictReader(fi)
                if writer is None:
                    header=r.fieldnames;writer=csv.DictWriter(fo,fieldnames=header);writer.writeheader()
                elif r.fieldnames!=header:raise ValueError((path,r.fieldnames,header))
                writer.writerows(r)


def merge_a(base:Path,out:Path):
    roots=[base/f'a_{s}'/'full_v9'/'results'/'a' for s in SEEDS]
    rows=[cast_row(r) for root in roots for r in read_csv(root/'per_seed.csv')]
    audits=[]
    for root in roots: audits.extend(json.load(open(root/'audit.json')))
    out.mkdir(parents=True,exist_ok=True);write_rows(out/'per_seed.csv',rows);concat_gz([r/'test_roots.csv.gz' for r in roots],out/'test_roots.csv.gz');write_json(out/'audit.json',audits)
    protocol=json.load(open(roots[0]/'protocol.json'));protocol['seeds']=list(SEEDS);write_json(out/'protocol.json',protocol)
    summary={};comparisons={}
    for regime in av3.REGIMES:
        summary[regime]={};comparisons[regime]={}
        for method in a9.METHODS:
            summary[regime][method]={}
            for phase in ('direct','deployed'):
                rs=[r for r in rows if r['regime']==regime and r['method']==method and r['phase']==phase]
                summary[regime][method][phase]={k:interval([r[k] for r in rs]) for k in ('harm','safe_completion','cost','stop_fraction','commit_rate')};summary[regime][method][phase]['certified_seeds']=sum(bool(r['certified']) for r in rs)
        base_rows={r['seed']:r for r in rows if r['regime']==regime and r['method']=='reference_medium' and r['phase']=='direct'}
        for method in a9.METHODS[1:]:
            cur={r['seed']:r for r in rows if r['regime']==regime and r['method']==method and r['phase']=='direct'}
            comparisons[regime][f'{method}_minus_reference']={k:interval([cur[s][k]-base_rows[s][k] for s in SEEDS]) for k in ('harm','safe_completion','cost','stop_fraction')}
    result={'experiment':'A_v9','protocol':protocol,'summary':summary,'comparisons':comparisons,'audit':audits,'limitations':['Controlled synthetic sandbox; state-version evidence is simulator-generated with fixed sensitivity/specificity.','Reference anchoring uses bootstrap-ensemble dispersion, not a formal conditional confidence guarantee.']}
    write_json(out/'summary.json',result)


def merge_pht(base:Path,out:Path):
    roots=[base/f'pht_{s}' for s in SEEDS];out.mkdir(parents=True,exist_ok=True);(out/'results').mkdir(exist_ok=True)
    rows=[cast_row(r) for root in roots for r in read_csv(root/'per_seed.csv')]
    details=[]
    for root in roots:
        d=json.load(open(root/'summary.json'));details.extend(d['details'])
        for f in (root/'results').glob('*.json'):shutil.copy2(f,out/'results'/f.name)
    write_rows(out/'per_seed.csv',rows);concat_gz([r/'roots.csv.gz' for r in roots],out/'roots.csv.gz')
    protocol=json.load(open(roots[0]/'protocol.json'));protocol['seeds']=list(SEEDS);write_json(out/'protocol.json',protocol)
    summary={};comparisons={}
    for ds in p9.DATASETS:
        summary[ds]={};comparisons[ds]={}
        for m in ('constant','selected_amplitude','deployed'):
            rs=[r for r in rows if r['dataset']==ds and r['method']==m]
            summary[ds][m]={k:interval([r[k] for r in rs]) for k in ('risk','waste','mean_blackout_failure','alpha')};summary[ds][m]['certified_seeds']=sum(bool(r['certified']) for r in rs)
        b={r['seed']:r for r in rows if r['dataset']==ds and r['method']=='constant'}
        for m in ('selected_amplitude','deployed'):
            c={r['seed']:r for r in rows if r['dataset']==ds and r['method']==m}
            comparisons[ds][f'{m}_minus_constant']={k:interval([c[s][k]-b[s][k] for s in SEEDS]) for k in ('risk','waste','mean_blackout_failure')}
    result={'experiment':'PHT_v9','protocol':protocol,'summary':summary,'comparisons':comparisons,'details':details,'limitations':['HGBR postprediction pilot; not original three-stage PHT-LSTM.','FD001/FD003 noninferiority cohorts are intentionally underpowered stress diagnostics.']}
    write_json(out/'summary.json',result)


def merge_abc(base:Path,out:Path):
    roots=[base/f'abc_{s}'/'full_v9'/'results'/'abc' for s in SEEDS]
    rows=[cast_row(r) for root in roots for r in read_csv(root/'per_seed.csv')];audits=[]
    for root in roots:audits.extend(json.load(open(root/'audit.json')))
    out.mkdir(parents=True,exist_ok=True);write_rows(out/'per_seed.csv',rows);concat_gz([r/'test_roots.csv.gz' for r in roots],out/'test_roots.csv.gz');write_json(out/'audit.json',audits)
    protocol=json.load(open(roots[0]/'protocol.json'));protocol['seeds']=list(SEEDS);write_json(out/'protocol.json',protocol)
    summary={m:{k:interval([r[k] for r in rows if r['method']==m]) for k in ('risk','incremental','rescue','recall','precision','f1','excess','use')} for m in b9.METHODS}
    b={r['seed']:r for r in rows if r['method']=='scalar'};comparisons={}
    for m in b9.METHODS[1:]:
        c={r['seed']:r for r in rows if r['method']==m};comparisons[f'{m}_minus_scalar']={k:interval([c[s][k]-b[s][k] for s in SEEDS]) for k in ('risk','incremental','rescue','f1','excess','use')}
    result={'experiment':'ABC_v9','protocol':protocol,'summary':summary,'comparisons':comparisons,'audit':audits,'limitations':['Synthetic fixed-correspondence geometry; no class errors, proposal misses, or NMS changes.','Practical promotion thresholds are deliberately stricter than statistical certification.']}
    write_json(out/'summary.json',result)


def merge_c(base:Path,out:Path):
    roots=[base/f'c_{s}' for s in SEEDS]
    rows=[cast_row(r) for root in roots for r in read_csv(root/'per_seed.csv')];audits=[]
    for root in roots:audits.extend(json.load(open(root/'audit.json')))
    out.mkdir(parents=True,exist_ok=True);write_rows(out/'per_seed.csv',rows);concat_gz([r/'test_roots.csv.gz' for r in roots],out/'test_roots.csv.gz');write_json(out/'audit.json',audits)
    protocol=json.load(open(roots[0]/'protocol.json'));protocol['seeds']=list(SEEDS);write_json(out/'protocol.json',protocol)
    aggregate={};comparisons={}
    for tier in c9.TIERS:
        aggregate[tier]={};comparisons[tier]={}
        for regime in c9.REGIMES:
            aggregate[tier][regime]={};comparisons[tier][regime]={}
            for gate in c9.GATES:
                sub=[r for r in rows if (r['tier'],r['regime'],r['gate'])==(tier,regime,gate)]
                aggregate[tier][regime][gate]={};comparisons[tier][regime][gate]={}
                for method in c9.METHODS:
                    rs=[r for r in sub if r['method']==method]
                    aggregate[tier][regime][gate][method]={k:interval([r[k] for r in rs]) for k in ('utility','safe_completion','harm','cost','stop_fraction')};aggregate[tier][regime][gate][method]['direct_certified_seeds']=sum(bool(r['direct_certified']) for r in rs);aggregate[tier][regime][gate][method]['selection_counts']=dict(Counter(r['selected_family'] for r in rs))
                b={r['seed']:r for r in sub if r['method']=='bin_only_direct'}
                for m in c9.METHODS[1:]:
                    c={r['seed']:r for r in sub if r['method']==m};comparisons[tier][regime][gate][f'{m}_minus_bin']={k:interval([c[s][k]-b[s][k] for s in SEEDS]) for k in ('utility','safe_completion','harm','cost','stop_fraction')}
    result={'experiment':'C_v9','protocol':protocol,'aggregate':aggregate,'comparisons':comparisons,'audit':audits,'limitations':['Synthetic sandbox; diagnostics and preview are simulator-generated.','Full-information selection is diagnostic only.','The preview action is a formal synthetic action, not a real tool trace.']}
    write_json(out/'summary.json',result)


def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');ap.add_argument('--seed-base',required=True);args=ap.parse_args()
    pkg=Path(args.root).resolve();seed_base=Path(args.seed_base).resolve();out=pkg/'full_v9'/'results'
    for name in ('a','pht','abc','c'):
        d=out/name
        if d.exists():shutil.rmtree(d)
    merge_a(seed_base,out/'a');merge_pht(seed_base,out/'pht');merge_abc(seed_base,out/'abc');merge_c(seed_base,out/'c')
    print('merged v9 seed runs')

if __name__=='__main__':main()
