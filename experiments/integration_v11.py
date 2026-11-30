"""v11 integration gate.

The A-C factorial is executed only when both standalone tracks are promoted.
This module records the prerequisite decision and deliberately refuses to
fabricate an integration result when either component is not ready.
"""
from __future__ import annotations
import json
from pathlib import Path
from analysis.v8_metrics import write_json


def run(root=".",output=None):
    root=Path(root);out=Path(output or root/"full_v11"/"results"/"integration");out.mkdir(parents=True,exist_ok=True)
    ap=root/"full_v11"/"results"/"a"/"summary.json";cp=root/"full_v11"/"results"/"c_recovery"/"summary.json"
    a=json.loads(ap.read_text()) if ap.exists() else {};c=json.loads(cp.read_text()) if cp.exists() else {}
    ast=a.get("promotion",{}).get("status","MISSING");cst=c.get("promotion",{}).get("status","MISSING")
    eligible=ast=="PROMOTED" and cst=="PROMOTED"
    result={"experiment":"A_C_Integration_v11","a_status":ast,"c_recovery_status":cst,"eligible":eligible,"status":"BLOCKED_EXTERNAL_ASSET" if eligible else "SKIPPED_PREREQUISITE","reason":"Standalone A and C-Recovery must both be PROMOTED before factorial integration." if not eligible else "Standalone promotion achieved, but a shared root-level semantics implementation is required before execution."}
    write_json(out/"summary.json",result);return result

if __name__=="__main__":run()
