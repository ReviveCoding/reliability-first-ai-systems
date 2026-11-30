"""A-C v10 integration gate.

The factorial is executed only when both standalone methods are PROMOTED.
Otherwise a machine-readable prerequisite receipt is produced.  The current
package intentionally does not fabricate an integration result.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from analysis.v8_metrics import write_json


def load_status(path:Path):
    if not path.exists():return "MISSING"
    z=json.loads(path.read_text());return z.get("promotion",{}).get("status",z.get("status","UNKNOWN"))

def run(root='.'):
    root=Path(root);out=root/'full_v10/results/integration';out.mkdir(parents=True,exist_ok=True)
    a=load_status(root/'full_v10/results/a/summary.json');c=load_status(root/'full_v10/results/c/summary.json')
    if a!='PROMOTED' or c!='PROMOTED':
        r={'experiment':'integration_v10','status':'SKIPPED_PREREQUISITE','A_status':a,'C_status':c,'reason':'A and C must both be PROMOTED before the shared-state 2x2 factorial is run.','executed':False}
        write_json(out/'summary.json',r);print(json.dumps(r));return r
    # A full shared-state implementation would be required here.  The gate is
    # deliberately strict so this branch cannot silently reuse incompatible
    # standalone semantics.
    r={'experiment':'integration_v10','status':'ENGINEERING_FAILURE','A_status':a,'C_status':c,'reason':'Both methods promoted, but shared-state semantic adapter is not implemented in this package.','executed':False}
    write_json(out/'summary.json',r);print(json.dumps(r));return r

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');a=ap.parse_args();run(a.root)
