"""A-C v9 integration gate.

The factorial integration is executed only when both standalone methods meet
pre-registered promotion criteria.  Otherwise the script records an explicit
skip rather than generating an uninterpretable combined result.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from analysis.v8_metrics import write_json


def run(root='.'):
    root=Path(root); a=json.load(open(root/'full_v9/results/a/summary.json')); c=json.load(open(root/'full_v9/results/c/summary.json'))
    a_primary=a['summary']['iid']['anchored_conditional_medium']['direct']
    a_pass=bool(a_primary['certified_seeds']>=5 and a_primary['safe_completion']['mean']>=.94 and a_primary['harm']['mean']<=.03)
    c_primary=c['aggregate']['medium']['mixture_shift']['uniform_error']['stable_bank_preview']
    c_low=c['aggregate']['medium']['low_recoverability_stress']['uniform_error']['stable_bank_preview']
    c_pass=bool(c_primary['direct_certified_seeds']>=5 and c_primary['utility']['mean']-c['aggregate']['medium']['mixture_shift']['uniform_error']['bin_only_direct']['utility']['mean']>=.02 and c_low['direct_certified_seeds']>=4)
    if a_pass and c_pass:
        status='READY_BUT_NOT_IMPLEMENTED'
        reason='Standalone gates passed; a separate shared-state implementation is required.'
    else:
        status='SKIPPED_PREREQUISITES_NOT_MET'
        reason='At least one standalone promotion gate failed; factorial integration was intentionally not run.'
    result={'experiment':'integration_v9','status':status,'reason':reason,'a_gate':{'passed':a_pass,'direct_certified_seeds':a_primary['certified_seeds'],'harm':a_primary['harm']['mean'],'safe_completion':a_primary['safe_completion']['mean']},'c_gate':{'passed':c_pass,'mixture_certified_seeds':c_primary['direct_certified_seeds'],'mixture_utility':c_primary['utility']['mean'],'low_recovery_certified_seeds':c_low['direct_certified_seeds'],'low_recovery_utility':c_low['utility']['mean']}}
    out=root/'full_v9/results/integration';out.mkdir(parents=True,exist_ok=True);write_json(out/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');args=ap.parse_args();print(json.dumps(run(args.root),indent=2))
