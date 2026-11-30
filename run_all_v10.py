from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SEEDS=(1409,1423,1433,1447,1451)
THREAD_VARS={"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","VECLIB_MAXIMUM_THREADS":"1"}


def run_logged(cmd,cwd,log,env):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w',encoding='utf-8') as f:
        f.write('COMMAND: '+' '.join(cmd)+'\n\n'); f.flush()
        p=subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,text=True)
    if p.returncode: raise RuntimeError(f'Command failed; see {log}')


def jobs(root,base,logs,seeds,quick):
    py=sys.executable; out=[]
    for s in seeds:
        a=[py,'-m','experiments.agent_control_v10','--root',str(base/f'a_{s}'),'--seeds',str(s)]
        p=[py,'-m','experiments.pht_alarm_v10','--project-root',str(root),'--output',str(base/f'pht_{s}'),'--seeds',str(s)]
        b=[py,'-m','experiments.box_correction_v10','--root',str(base/f'abc_{s}'),'--seeds',str(s)]
        c=[py,'-m','experiments.cause_recovery_v10','--output-dir',str(base/f'c_{s}'),'--seeds',str(s)]
        if quick:
            a.append('--quick'); p += ['--datasets','synthetic','--quick']; b.append('--quick'); c += ['--regimes','mixture_shift','low_recoverability_stress','--quick']
        out += [('a',s,a,logs/f'a_{s}.log'),('pht',s,p,logs/f'pht_{s}.log'),('abc',s,b,logs/f'abc_{s}.log'),('c',s,c,logs/f'c_{s}.log')]
    return out


def run_project(name,all_jobs,root,env):
    sel=[x for x in all_jobs if x[0]==name]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(5,len(sel))) as ex:
        fs={ex.submit(run_logged,cmd,root,log,env):(s,log) for _,s,cmd,log in sel}
        for f in concurrent.futures.as_completed(fs):
            s,log=fs[f]; f.result(); print(f'[{name}] seed {s} complete')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default='.'); ap.add_argument('--quick',action='store_true'); ap.add_argument('--force',action='store_true'); ap.add_argument('--skip-lstm',action='store_true'); ap.add_argument('--keep-seed-runs',action='store_true'); a=ap.parse_args()
    root=Path(a.root).resolve(); out=root/'full_v10'; base=root/'.v10_seed_runs'; logs=root/'.v10_seed_logs'
    if a.force:
        for p in (out,base,logs,root/'quick_v10'):
            if p.exists(): shutil.rmtree(p)
    base.mkdir(parents=True,exist_ok=True); logs.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy(); env.update(THREAD_VARS); env['PYTHONHASHSEED']='0'
    seeds=(SEEDS[0],) if a.quick else SEEDS
    js=jobs(root,base,logs,seeds,a.quick)
    for pr in ('a','pht','abc','c'): run_project(pr,js,root,env)
    if a.quick:
        run_logged([sys.executable,'-m','pytest','-q','tests/test_v10.py'],root,logs/'quick_tests.log',env)
        q=root/'quick_v10'; q.mkdir(exist_ok=True)
        (q/'quick_reproduction_receipt.json').write_text(json.dumps({'mode':'quick','seed':seeds[0],'status':'PASS','note':'Reduced-size smoke reproduction; not a reproduction of full v10 numerical claims.'},indent=2)+'\n')
        if not a.keep_seed_runs: shutil.rmtree(base,ignore_errors=True)
        print('v10 quick smoke reproduction complete'); return
    run_logged([sys.executable,'-m','analysis.merge_v10_seed_runs','--root',str(root),'--seed-base',str(base)],root,logs/'merge.log',env)
    lstm=out/'results'/'pht_lstm_transfer'
    if a.skip_lstm:
        lstm.mkdir(parents=True,exist_ok=True); (lstm/'summary.json').write_text(json.dumps({'experiment':'PHT_LSTM_v10','status':'SKIPPED_BY_FLAG','runs':[],'aggregate':{}},indent=2)+'\n')
    else:
        run_logged([sys.executable,'-m','experiments.pht_lstm_v10','--root',str(root),'--output',str(lstm),'--seeds',*map(str,SEEDS),'--alpha','0.25'],root,logs/'pht_lstm.log',env)
    run_logged([sys.executable,'-m','experiments.integration_v10','--root',str(root)],root,logs/'integration.log',env)
    run_logged([sys.executable,'-m','analysis.build_v10_report'],root,logs/'report.log',env)
    run_logged([sys.executable,'verify_v10.py'],root,logs/'verify.log',env)
    rep=out/'reports'/'seed_logs'; rep.mkdir(parents=True,exist_ok=True)
    for log in logs.glob('*.log'): shutil.copy2(log,rep/log.name)
    print('v10 full reproduction complete')
    if not a.keep_seed_runs: shutil.rmtree(base,ignore_errors=True)

if __name__=='__main__': main()
