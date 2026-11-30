from __future__ import annotations
import json,subprocess,sys,tempfile,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    start=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='v12_top3_quick_') as td:
        dst=Path(td)/'repo'
        ignore=shutil.ignore_patterns('full_v8','full_v9','full_v10','full_v11','full_v12','.git','.pytest_cache','__pycache__','*.pyc')
        shutil.copytree(ROOT,dst,ignore=ignore)
        p=subprocess.run([sys.executable,'run_all_v12_top3.py','--quick','--force'],cwd=dst,text=True,capture_output=True)
        tests=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_v12_top3.py'],cwd=dst,text=True,capture_output=True)
        needed=[dst/'full_v12'/'results'/x/'summary.json' for x in ('a','abc','c_mix')]
        ok=p.returncode==0 and tests.returncode==0 and all(x.exists() for x in needed)
        rec={'experiment':'AI_Reliability_v12_Top3_quick_reproduction','status':'PASS' if ok else 'FAIL','elapsed_seconds':time.perf_counter()-start,'run_returncode':p.returncode,'test_returncode':tests.returncode,'run_stdout_tail':p.stdout[-4000:],'run_stderr_tail':p.stderr[-4000:],'test_output':tests.stdout.strip(),'required_outputs':{str(x.relative_to(dst)):x.exists() for x in needed}}
    out=ROOT/'full_v12'/'reports';out.mkdir(parents=True,exist_ok=True);(out/'AI_Reliability_Revision_v12_Top3_Quick_Reproduction_Receipt.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(json.dumps(rec,indent=2));raise SystemExit(0 if ok else 1)
if __name__=='__main__':main()
