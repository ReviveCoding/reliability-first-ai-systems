from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
EXCLUDE_NAMES={'.git','.pytest_cache','__pycache__','.venv','venv'}
EXCLUDE_PARTS={'full_v8','full_v9','full_v10'}

def include(path:Path):
    rel=path.relative_to(ROOT)
    if any(p in EXCLUDE_NAMES for p in rel.parts): return False
    if any(p in EXCLUDE_PARTS for p in rel.parts): return False
    if path.suffix in {'.pyc','.pyo'}: return False
    return True

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='/mnt/data');a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for p in ROOT.rglob('*'):
        if p.is_file() and include(p):manifest.append({'path':p.relative_to(ROOT).as_posix(),'size':p.stat().st_size,'sha256':sha(p)})
    mpath=out/'AI_Reliability_Revision_v11_Manifest.json';mpath.write_text(json.dumps({'version':'v11','files':manifest},indent=2)+'\n')
    zpath=out/'AI_Reliability_Revision_v11.zip'
    with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as z:
        for rec in manifest:z.write(ROOT/rec['path'],arcname='AI_Reliability_Revision_v11/'+rec['path'])
    with zipfile.ZipFile(zpath) as z:bad=z.testzip()
    (out/'AI_Reliability_Revision_v11_ZIP_Test.txt').write_text('PASS\n' if bad is None else f'FAIL {bad}\n')
    targets=[zpath,mpath]
    r=ROOT/'full_v11'/'reports'
    for name in ['AI_Reliability_Revision_v11_Analysis_KO.md','AI_Reliability_Revision_v11_Analysis_KO.txt','AI_Reliability_Revision_v11_Summary.json','AI_Reliability_Revision_v11_Summary.csv','AI_Reliability_Revision_v11_Claim_Ledger.csv','AI_Reliability_Revision_v11_Compute_Audit.json','AI_Reliability_Revision_v11_Verification_Receipt.json','AI_Reliability_Revision_v11_External_Status.json','AI_Reliability_Revision_v11_Quick_Reproduction_Receipt.json']:
        p=r/name
        if p.exists():
            dst=out/name;shutil.copy2(p,dst);targets.append(dst)
    sums=out/'AI_Reliability_Revision_v11_SHA256.txt';sums.write_text(''.join(f'{sha(p)}  {p.name}\n' for p in targets))
    print(json.dumps({'zip':str(zpath),'files':len(manifest),'zip_size':zpath.stat().st_size,'zip_crc':'PASS' if bad is None else 'FAIL'},indent=2))
if __name__=='__main__':main()
