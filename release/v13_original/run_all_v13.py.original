from __future__ import annotations
import argparse,time
from pathlib import Path
from analysis.v8_metrics import write_json
from experiments import agent_control_v13,box_correction_v13,cause_mix_v13
TRACKS=("a","abc","c_mix")
def run(root=".",quick=False,force=False,tracks=TRACKS):
    root=Path(root);base=root/"full_v13"/"results"
    if force and (root/"full_v13").exists():
        import shutil;shutil.rmtree(root/"full_v13")
    base.mkdir(parents=True,exist_ok=True);start=time.perf_counter();s={}
    if "a" in tracks:s["A"]=agent_control_v13.run(root,(agent_control_v13.SEEDS[0],) if quick else agent_control_v13.SEEDS,quick,base/"a")
    if "abc" in tracks:s["ABC"]=box_correction_v13.run(root,(box_correction_v13.SEEDS[0],) if quick else box_correction_v13.SEEDS,quick,base/"abc")
    if "c_mix" in tracks:s["C_Mix"]=cause_mix_v13.run(base/"c_mix",(cause_mix_v13.SEEDS[0],) if quick else cause_mix_v13.SEEDS,quick)
    write_json(base/"run_all_summary.json",{"experiment":"AI_Reliability_v13_BottleneckFix","quick":quick,"tracks":list(tracks),"elapsed_seconds":time.perf_counter()-start,"statuses":{k:v.get("promotion",{}).get("status") for k,v in s.items()}});return s
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--quick",action="store_true");ap.add_argument("--force",action="store_true");ap.add_argument("--tracks",nargs="+",choices=TRACKS,default=list(TRACKS));x=ap.parse_args();run(x.root,x.quick,x.force,tuple(x.tracks))
