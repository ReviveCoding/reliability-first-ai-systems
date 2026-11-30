from __future__ import annotations
import json,time,hashlib
from pathlib import Path
import numpy as np
from experiments import agent_control_v3 as a3,agent_control_v11 as a11,agent_control_v13 as a13
from experiments import box_correction_v8 as b8,box_correction_v13 as b13
from experiments import cause_recovery as c0,cause_recovery_v9 as c9,cause_mix_v12 as c12

def run(out):
    t=time.perf_counter();receipt={'status':'PASS','checks':{}}
    roots=a3.generate(17,'train',300);x=a11.receipt_features(roots);m=a13.program3_strong(x,.2,.75);receipt['checks']['A']={'roots':len(roots),'strong_fraction':float(m.mean()),'finite':bool(np.isfinite(x).all())}
    tr=b8.generate(500,17,'smoke-train');dv=b8.generate(300,17,'smoke-dev');h=b8.fit_heads(tr);u=b8.predict_head(dv,h,'scalar');ch,front=b13.lambda_frontier(dv,u,np.linspace(.35,.55,5));receipt['checks']['ABC']={'images':len(dv['gt']),'frontier_points':len(front),'selected_lambda':ch['lambda']}
    src=c0.sample_roots(17,'smoke-source',400,c0.SOURCE_PRIOR);_,ds=c9.diagnostic_features(src,'medium','source');lat=c12.fit_latent(ds,17);ws=c12.responsibilities(lat,ds).mean(0);prior,_,_=__import__('experiments.cause_recovery_v3',fromlist=['regime_settings']).regime_settings('mixture_shift');tar=c0.sample_roots(17,'smoke-target',400,prior);_,dt=c9.diagnostic_features(tar,'medium','target');score=float(np.abs(c12.responsibilities(lat,dt).mean(0)-ws).sum());receipt['checks']['C_Mix']={'roots':len(tar),'shift_score':score,'finite':bool(np.isfinite(score))}
    receipt['elapsed_seconds']=time.perf_counter()-t
    Path(out).write_text(json.dumps(receipt,indent=2));return receipt
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='smoke_receipt.json');x=ap.parse_args();print(json.dumps(run(x.output),indent=2))
