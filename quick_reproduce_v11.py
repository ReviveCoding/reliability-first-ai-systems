from __future__ import annotations
import json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    started=time.time()
    with tempfile.TemporaryDirectory(prefix='v11_quick_') as td:
        dst=Path(td)/'repo'
        shutil.copytree(ROOT,dst,ignore=shutil.ignore_patterns('full_v8','full_v9','full_v10','full_v11','.git','.pytest_cache','__pycache__','*.pyc'))
        test=subprocess.run([sys.executable,'-m','pytest','-q'],cwd=dst,text=True,capture_output=True)
        run=subprocess.run([sys.executable,'run_all_v11.py','--root','.','--quick','--force','--tracks','a','pht','abc','c_mix','c_recovery','integration'],cwd=dst,text=True,capture_output=True)
        required=[dst/'full_v11'/'results'/x/'summary.json' for x in ('a','pht','abc','c_mix','c_recovery','integration')]
        receipt={'status':'PASS' if test.returncode==0 and run.returncode==0 and all(p.exists() for p in required) else 'FAIL','pytest_returncode':test.returncode,'pytest_output':test.stdout.strip(),'run_returncode':run.returncode,'run_stdout_tail':run.stdout[-5000:],'run_stderr_tail':run.stderr[-5000:],'required_files':{p.as_posix():p.exists() for p in required},'elapsed_seconds':time.time()-started}
    out=ROOT/'full_v11'/'reports';out.mkdir(parents=True,exist_ok=True);(out/'AI_Reliability_Revision_v11_Quick_Reproduction_Receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2));raise SystemExit(0 if receipt['status']=='PASS' else 1)
if __name__=='__main__':main()
