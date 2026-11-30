from __future__ import annotations
import argparse,json,subprocess,sys,time
from pathlib import Path
from analysis.v8_metrics import write_json
from experiments import agent_control_v11,pht_alarm_v11,box_correction_v11,cause_mix_v11,cause_recovery_v11,integration_v11

TRACKS=("a","pht","abc","c_mix","c_recovery","integration")

def run(root=".",quick=False,force=False,tracks=TRACKS):
    root=Path(root);base=root/"full_v11"/"results"
    if force and base.exists():
        import shutil;shutil.rmtree(root/"full_v11")
    base.mkdir(parents=True,exist_ok=True);started=time.perf_counter();summaries={}
    # A quick reproduction is a one-seed smoke run. Full runs always use all frozen confirmatory seeds.
    a_seeds=(agent_control_v11.SEEDS[0],) if quick else agent_control_v11.SEEDS
    p_seeds=(pht_alarm_v11.SEEDS[0],) if quick else pht_alarm_v11.SEEDS
    b_seeds=(box_correction_v11.SEEDS[0],) if quick else box_correction_v11.SEEDS
    cm_seeds=(cause_mix_v11.SEEDS[0],) if quick else cause_mix_v11.SEEDS
    cr_seeds=(cause_recovery_v11.SEEDS[0],) if quick else cause_recovery_v11.SEEDS
    p_datasets=("synthetic",) if quick else pht_alarm_v11.DATASETS
    if "a" in tracks:summaries["A"]=agent_control_v11.run(root,a_seeds,quick,base/"a")
    if "pht" in tracks:summaries["PHT"]=pht_alarm_v11.run(root,base/"pht",p_seeds,p_datasets,quick)
    if "abc" in tracks:summaries["ABC"]=box_correction_v11.run(root,b_seeds,quick,base/"abc")
    if "c_mix" in tracks:summaries["C_Mix"]=cause_mix_v11.run(base/"c_mix",cm_seeds,quick)
    if "c_recovery" in tracks:summaries["C_Recovery"]=cause_recovery_v11.run(base/"c_recovery",cr_seeds,quick)
    if "integration" in tracks:summaries["integration"]=integration_v11.run(root,base/"integration")
    write_json(base/"run_all_summary.json",{"experiment":"AI_Reliability_v11","quick":quick,"tracks":list(tracks),"elapsed_seconds":time.perf_counter()-started,"statuses":{k:v.get("promotion",{}).get("status",v.get("status")) for k,v in summaries.items()}})
    return summaries

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--quick",action="store_true");ap.add_argument("--force",action="store_true");ap.add_argument("--tracks",nargs="+",choices=TRACKS,default=list(TRACKS));a=ap.parse_args();run(a.root,a.quick,a.force,tuple(a.tracks))
