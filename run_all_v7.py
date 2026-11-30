from __future__ import annotations
import argparse,os,subprocess,sys
from pathlib import Path
SEEDS=[947,953,967,971,977]
def run(cmd,cwd,env):
 print('+',' '.join(map(str,cmd)),flush=True);subprocess.run(cmd,cwd=cwd,env=env,check=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output-root',default='full_v7');ap.add_argument('--quick',action='store_true');ap.add_argument('--seeds',nargs='+',type=int,default=SEEDS);a=ap.parse_args()
 project=Path(__file__).resolve().parent;out=Path(a.output_root).resolve()
 if out.exists() and any(out.iterdir()):raise FileExistsError(out)
 out.mkdir(parents=True,exist_ok=True);env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');seeds=list(map(str,a.seeds));q=['--quick'] if a.quick else []
 run([sys.executable,'-m','experiments.agent_control_v7','--root',str(out),'--seeds',*seeds,*q],project,env)
 run([sys.executable,'-m','experiments.pht_alarm_v7','--project-root',str(project),'--output',str(out/'reports'/'v7'/'pht'),'--seeds',*seeds,'--datasets','synthetic','FD002','FD004',*q],project,env)
 run([sys.executable,'-m','experiments.box_correction_v7','--root',str(out),'--seeds',*seeds,*q],project,env)
 run([sys.executable,'-m','experiments.cause_recovery_v7','--output-dir',str(out/'reports'/'v7'/'c'),'--seeds',*seeds,*q],project,env)
 run([sys.executable,'-m','experiments.integration_v7','--output',str(out/'reports'/'v7'/'integration'),'--seeds',*seeds,*q],project,env)
if __name__=='__main__':main()
