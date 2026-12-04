from __future__ import annotations
import argparse,csv,gzip,json,hashlib
from pathlib import Path
import pandas as pd
from v13_runs import active_root

def sha256(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def compare(raw_path,per_path,keys,derived=None,aliases=None):
    raw=pd.read_csv(raw_path);per=pd.read_csv(per_path);derived=derived or {};aliases=aliases or {};per=per.rename(columns={v:k for k,v in aliases.items()})
    for name,fn in derived.items():raw[name]=fn(raw)
    grp=raw.groupby([c for c in ('seed','regime','gate','method') if c in raw.columns],dropna=False)
    calc=grp[list(keys)].mean().reset_index();join_cols=[c for c in ('seed','regime','gate','method') if c in raw.columns]
    m=per.merge(calc,on=join_cols,suffixes=('_saved','_calc'),how='inner');errs=[]
    for k in keys:errs.extend(abs(m[f'{k}_saved']-m[f'{k}_calc']).tolist())
    return {'raw_rows':int(len(raw)),'saved_rows':int(len(per)),'matched_rows':int(len(m)),'checks':int(len(errs)),'max_abs_error':float(max(errs) if errs else 0.)}

def run(root, *, output_root=None):
    requested=Path(root).resolve(); root=active_root(requested, output_root);res=root/'full_v13/results';out={}
    out['A']=compare(res/'a/test_roots.csv.gz',res/'a/per_seed.csv',('harm','safe_completion','cost','fallback'),aliases={'fallback':'fallback_fraction'})
    out['C_Mix']=compare(res/'c_mix/test_roots.csv.gz',res/'c_mix/per_seed.csv',('safe_completion','harm','cost','stop_fraction'),{'utility':lambda d:d.safe_completion-d.cost,'stop_fraction':lambda d:d.stop})
    out['ABC']=compare(res/'abc/test_roots.csv.gz',res/'abc/per_seed.csv',('risk','incremental_failure','rescue','f1','excess','mean_alpha'),aliases={'incremental_failure':'incremental'})
    files=[]
    for p in sorted(res.rglob('*')):
        if p.is_file() and p != res/'verification_receipt.json':files.append({'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':sha256(p)})
    receipt={'status':'PASS' if max(v['max_abs_error'] for v in out.values())<=1e-12 else 'FAIL','tracks':out,'total_raw_rows':sum(v['raw_rows'] for v in out.values()),'total_checks':sum(v['checks'] for v in out.values()),'max_abs_error':max(v['max_abs_error'] for v in out.values()),'files':files}
    if root == requested:
        (res/'verification_receipt.json').write_text(json.dumps(receipt,indent=2))
    return receipt
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');ap.add_argument('--output-root');x=ap.parse_args();print(json.dumps(run(x.root,output_root=x.output_root),indent=2))
