from __future__ import annotations
import argparse,time
from pathlib import Path
from analysis.v8_metrics import write_json
from experiments import agent_control_v12,box_correction_v12,cause_mix_v12

TRACKS=("a","abc","c_mix")

def run(root=".",quick=False,force=False,tracks=TRACKS):
    root=Path(root);base=root/"full_v12"/"results"
    if force and (root/"full_v12").exists():
        import shutil;shutil.rmtree(root/"full_v12")
    base.mkdir(parents=True,exist_ok=True);start=time.perf_counter();summaries={}
    aseeds=(agent_control_v12.SEEDS[0],) if quick else agent_control_v12.SEEDS
    bseeds=(box_correction_v12.SEEDS[0],) if quick else box_correction_v12.SEEDS
    cseeds=(cause_mix_v12.SEEDS[0],) if quick else cause_mix_v12.SEEDS
    if "a" in tracks:summaries["A"]=agent_control_v12.run(root,aseeds,quick,base/"a")
    if "abc" in tracks:summaries["ABC"]=box_correction_v12.run(root,bseeds,quick,base/"abc")
    if "c_mix" in tracks:summaries["C_Mix"]=cause_mix_v12.run(base/"c_mix",cseeds,quick)
    write_json(base/"run_all_summary.json",{"experiment":"AI_Reliability_v12_Top3","quick":quick,"tracks":list(tracks),"elapsed_seconds":time.perf_counter()-start,"statuses":{k:v.get("promotion",{}).get("status") for k,v in summaries.items()}})
    return summaries

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",default=".");ap.add_argument("--quick",action="store_true");ap.add_argument("--force",action="store_true");ap.add_argument("--tracks",nargs="+",choices=TRACKS,default=list(TRACKS));a=ap.parse_args();run(a.root,a.quick,a.force,tuple(a.tracks))
