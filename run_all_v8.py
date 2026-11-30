"""Reproduce the complete v8 confirmation run in a new empty directory."""
from __future__ import annotations
import argparse, os, subprocess, sys
from pathlib import Path

SEEDS = [1201, 1213, 1223, 1231, 1237]

def call(cmd, cwd, log):
    env=os.environ.copy(); env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with open(log,'w',encoding='utf-8') as f:
        subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output-root',required=True); ap.add_argument('--quick',action='store_true'); ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    args=ap.parse_args(); seeds=list(args.seeds); pkg=Path(__file__).resolve().parent; out=Path(args.output_root).resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output root must be empty: {out}')
    (out/'results').mkdir(parents=True,exist_ok=True); (out/'reports').mkdir(parents=True,exist_ok=True)
    q=['--quick'] if args.quick else []
    call([sys.executable,'-m','experiments.agent_control_v8','--root',str(out),'--seeds',*map(str,seeds),*q],pkg,out/'reports/a_v8.log')
    datasets=['synthetic','FD002'] if args.quick else ['synthetic','FD002','FD004','FD001','FD003']
    call([sys.executable,'-m','experiments.pht_alarm_v8','--project-root',str(pkg),'--output',str(out/'results/pht'),'--seeds',*map(str,seeds),'--datasets',*datasets,*q],pkg,out/'reports/pht_v8.log')
    call([sys.executable,'-m','experiments.box_correction_v8','--root',str(out),'--seeds',*map(str,seeds),*q],pkg,out/'reports/abc_v8.log')
    regimes=['mixture_shift','low_recoverability_stress'] if args.quick else ['mixture_shift','response_shift','low_recoverability_stress','action_context_stress']
    call([sys.executable,'-m','experiments.cause_recovery_v8','--output-dir',str(out/'results/c'),'--seeds',*map(str,seeds),'--regimes',*regimes,*q],pkg,out/'reports/c_v8.log')
    call([sys.executable,'-m','experiments.integration_v8','--results-root',str(out/'results'),'--output-dir',str(out/'results/integration')],pkg,out/'reports/integration_v8.log')
    call([sys.executable,'-m','unittest','discover','-s','tests','-v'],pkg,out/'reports/all_tests_v8.log')
    call([sys.executable,'verify_v8.py','--package-root',str(pkg),'--run-root',str(out)],pkg,out/'reports/verify_v8.log')

if __name__=='__main__': main()
