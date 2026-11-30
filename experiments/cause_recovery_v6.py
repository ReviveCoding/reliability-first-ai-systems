"""C v6: joint-outcome and certification-aware recovery policies.

Synthetic known-fault sandbox only.  The experiment compares a separated
repair/gate response model with a direct three-category joint-outcome model,
and nominal utility maximization with candidate generation that explicitly
uses the probability of passing the final CP harm/completion certificate.
Target cause labels are never used in fitting.
"""
from __future__ import annotations

import argparse,csv,hashlib,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v4 as v4

SEEDS=(907,911,919,929,937)
BUDGETS=(120,480)
METHODS=("separated_nominal","separated_certaware","joint_nominal","joint_certaware")
ALL_POLICIES=np.stack(np.unravel_index(np.arange(4**8),(4,)*8),axis=1)
RISK=.05


def plain(x):return v4.serial(x)
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(plain(value),indent=2,allow_nan=False)+"\n")


def fit_separated(bins,outcomes,alpha=.5):
    """Independent Beta-smoothed safe/harm marginals, then coherent clipping."""
    safe=outcomes['success']*(1-outcomes['harm']);harm=outcomes['harm']
    n=np.zeros((8,3));ss=np.zeros((8,3));hh=np.zeros((8,3))
    for i,b in enumerate(bins):
        n[b]+=1;ss[b]+=safe[i];hh[b]+=harm[i]
    ps=(ss+alpha)/(n+2*alpha);ph=(hh+alpha)/(n+2*alpha)
    total=np.maximum(1,ps+ph);ps/=total;ph/=total;inc=np.maximum(0,1-ps-ph)
    return np.stack((ps,ph,inc),axis=-1)

def fit_joint(bins,outcomes,alpha=.5):
    # categories: safe completion, harm, incomplete. Stop is fixed separately.
    counts=np.full((8,3,3),alpha,float)
    safe=outcomes['success']*(1-outcomes['harm']);harm=outcomes['harm']
    for i,b in enumerate(bins):
      for a in range(3):
        cat=0 if safe[i,a] else (1 if harm[i,a] else 2);counts[b,a,cat]+=1
    return counts/counts.sum(-1,keepdims=True)


def separated_metrics(models,gate_model):
    pred=models['M3_direct'];m=v4.gate_prediction(pred,gate_model)
    safe=np.clip(m['success'],0,1);harm=np.clip(m['harm'],0,1-safe);inc=np.maximum(0,1-safe-harm)
    return np.stack((safe,harm,inc),axis=-1)


def nominal_policy(prob):
    utility=np.c_[prob[:,:,0]-old.COSTS[None,:3],np.zeros(8)]
    return np.argmax(utility,axis=1).astype(int)


def thresholds(n,alpha,floor):
    kh=max([k for k in range(n+1) if v4.cp_upper(k,n,alpha)<=RISK],default=-1)
    ks=min([k for k in range(n+1) if v4.cp_lower(k,n,alpha)>=floor],default=n+1)
    return kh,ks


def pass_probability(p_safe,p_harm,n,kh,ks):
    if kh<0 or ks>n:return 0.
    ph=float(np.clip(p_harm,0,1));ps=float(np.clip(p_safe,0,1-ph))
    if ph>=1:return 0.
    cond=ps/max(1e-15,1-ph);total=0.
    for h in range(kh+1):
        total+=binom.pmf(h,n,ph)*binom.sf(ks-1,n-h,cond)
    return float(np.clip(total,0,1))


def policy_stats(prob,weights,policy):
    rows=np.arange(8);p=np.concatenate((prob,np.tile([[[0.,0.,1.]]],(8,1,1))),axis=1)
    sel=p[rows,policy];safe=float(np.sum(weights*sel[:,0]));harm=float(np.sum(weights*sel[:,1]));cost=float(np.sum(weights*old.COSTS[policy]));utility=safe-cost
    return safe,harm,cost,utility


def certaware_policy(prob,weights,ncal,alpha,floor,shortlist_size=1024):
    kh,ks=thresholds(ncal,alpha,floor)
    ext=np.concatenate((prob,np.tile([[[0.,0.,1.]]],(8,1,1))),axis=1)
    rows=np.arange(8)[None,:]
    sel=ext[rows,ALL_POLICIES]
    safe=np.sum(weights[None,:]*sel[:,:,0],axis=1)
    harm=np.sum(weights[None,:]*sel[:,:,1],axis=1)
    cost=np.sum(weights[None,:]*old.COSTS[ALL_POLICIES],axis=1)
    utility=safe-cost
    if kh<0 or ks>ncal:
        proxy=np.zeros(len(ALL_POLICIES))
    else:
        # Fast conservative screening proxy; exact joint multinomial pass
        # probability is recomputed for every shortlisted policy below.
        proxy=binom.cdf(kh,ncal,np.clip(harm,0,1))*binom.sf(ks-1,ncal,np.clip(safe,0,1))
    proxy_score=proxy*utility
    k=min(shortlist_size,len(proxy_score))
    top=np.argpartition(proxy_score,-k)[-k:]
    # Preserve strong edge candidates even if the independence proxy ranks them poorly.
    extras=np.array([int(np.argmax(utility)),int(np.argmin(harm)),int(np.argmax(safe))])
    top=np.unique(np.r_[top,extras])
    ph=np.clip(harm[top],0,1);ps=np.clip(safe[top],0,1-ph)
    if kh<0 or ks>ncal:
        pp=np.zeros(len(top))
    else:
        cond=np.divide(ps,1-ph,out=np.zeros_like(ps),where=(1-ph)>1e-15)
        pp=np.zeros_like(ph)
        for hh in range(kh+1):
            pp += binom.pmf(hh,ncal,ph)*binom.sf(ks-1,ncal-hh,cond)
        pp=np.clip(pp,0,1)
    score=pp*utility[top]
    loc=int(np.lexsort((top,cost[top],harm[top],-utility[top],-pp,-score))[0]);idx=int(top[loc])
    return ALL_POLICIES[idx].astype(int),dict(predicted_safe=float(safe[idx]),predicted_harm=float(harm[idx]),predicted_cost=float(cost[idx]),predicted_utility=float(utility[idx]),pass_probability=float(pp[loc]),k_h=kh,k_s=ks,candidate_policies=len(ALL_POLICIES),shortlisted_policies=int(len(top)),screening_proxy='independent binomial product; exact multinomial pass on shortlist')


def selected(policy,bins,outcomes):return v3.selected(policy,bins,outcomes)


def pilot_floor(policies,bins,outcomes,alpha):
    rec={}
    for name,p in policies.items():
        v=selected(p,bins,outcomes);k=int(v['safe_completion'].sum());rec[name]=dict(success=k,n=len(bins),lower=v4.cp_lower(k,len(bins),alpha))
    best=max(r['lower'] for r in rec.values());return .8*best,rec


def certify(policy,bins,outcomes,floor,alpha):
    v=selected(policy,bins,outcomes);kh=int(v['harm'].sum());ks=int(v['safe_completion'].sum());hu=v4.cp_upper(kh,len(bins),alpha);sl=v4.cp_lower(ks,len(bins),alpha)
    return dict(harm_count=kh,safe_count=ks,n=len(bins),harm_upper=hu,completion_lower=sl,passed=bool(hu<=RISK and sl>=floor),alpha=alpha)


def metrics(policy,bins,outcomes):return v4.evaluation_metrics(policy,bins,outcomes)


def run(output_dir='reports/v6/c',seeds=SEEDS,quick=False,regimes=None):
    out=Path(output_dir)
    regimes=tuple(v3.REGIMES if regimes is None else regimes)
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    budgets=(80,120) if quick else BUDGETS;sizes=dict(source=400 if quick else 2400,adapt=max(budgets),selection=240 if quick else 1200,pilot=160 if quick else 600,calibration=240 if quick else 800,test=400 if quick else 3000)
    alpha_pilot=.05/(len(budgets)*len(v3.GATES)*2)
    alpha_cal=.05/(len(budgets)*len(v3.GATES)*len(METHODS)*2)
    protocol=dict(experiment='C_v6',seeds=list(seeds),regimes=list(regimes),budgets=list(budgets),methods=list(METHODS),sizes=sizes,alpha_pilot=alpha_pilot,alpha_cal=alpha_cal,prediction_factor='independent Beta-smoothed safe/harm marginals versus joint Dirichlet-multinomial bin-action model',generation_factor='nominal versus proxy-screened, exact-on-shortlist certification-aware deterministic policy search',target_cause_labels_used=False,real_llm_calls=0,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/'protocol.json',protocol)
    rows=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        for regime in regimes:
            prior,response,factors=v3.regime_settings(regime)
            roots={s:old.sample_roots(seed,f'v6:{regime}:{s}',sizes[s],prior) for s in ('adapt','selection','pilot','calibration','test')}
            bins={s:np.array([r.bin_id for r in rs]) for s,rs in roots.items()};obs={(s,g):v3.rollout(roots[s],response,factors,g,seed,f'v6:{regime}:{s}') for s in roots for g in v3.GATES}
            for budget in budgets:
              for gate in v3.GATES:
                actual={m:y[:budget] for m,y in obs[('adapt',gate)].items()}
                sep=fit_separated(bins['adapt'][:budget],actual);joint=fit_joint(bins['adapt'][:budget],actual)
                nominal={'separated_nominal':nominal_policy(sep),'joint_nominal':nominal_policy(joint)}
                floor,pilot=pilot_floor(nominal,bins['pilot'],obs[('pilot',gate)],alpha_pilot)
                weights=np.bincount(bins['adapt'][:budget],minlength=8).astype(float);weights/=weights.sum()
                policies=dict(nominal)
                audits_here={}
                for label,prob in (('separated_certaware',sep),('joint_certaware',joint)):
                    policies[label],audits_here[label]=certaware_policy(prob,weights,sizes['calibration'],alpha_cal,floor)
                cert={n:certify(p,bins['calibration'],obs[('calibration',gate)],floor,alpha_cal) for n,p in policies.items()}
                selmean={n:float(metrics(p,bins['selection'],obs[('selection',gate)])['utility']) for n,p in policies.items()}
                good=[n for n in METHODS if cert[n]['passed']];selected_name=max(good,key=lambda n:(selmean[n],-METHODS.index(n))) if good else 'stop';selected=np.full(8,3) if selected_name=='stop' else policies[selected_name]
                oracle=v4.oracle_diagnostics(regime,gate,floor)
                for phase,name,p in [('candidate',n,policies[n]) for n in METHODS]+[('deployed','best_certified',selected)]:
                    met=metrics(p,bins['test'],obs[('test',gate)]);exact=v3.exact_policy(p,regime,gate)
                    rows.append(dict(seed=seed,regime=regime,budget=budget,gate=gate,phase=phase,method=name,selected_candidate=selected_name if phase=='deployed' else name,certified=bool(cert.get(name,{}).get('passed',False)) if phase=='candidate' else bool(good),completion_floor=floor,oracle_deterministic_utility=oracle['deterministic_oracle_utility'],oracle_mixed_utility=oracle['mixed_oracle_utility'],**met,**{'exact_'+k:v for k,v in exact.items()}))
                audits.append(dict(seed=seed,regime=regime,budget=budget,gate=gate,floor=floor,pilot=pilot,certificates=cert,selection_means=selmean,selected=selected_name,generator=audits_here))
            print(json.dumps(dict(experiment='C_v6',seed=seed,regime=regime)),flush=True)
    with (out/'per_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(out/'audit.json',audits)
    aggregate={};comparisons={}
    for regime in regimes:
      aggregate[regime]={};comparisons[regime]={}
      for budget in budgets:
       aggregate[regime][str(budget)]={};comparisons[regime][str(budget)]={}
       for gate in v3.GATES:
        sub=[r for r in rows if (r['regime'],r['budget'],r['gate'])==(regime,budget,gate)]
        aggregate[regime][str(budget)][gate]={}
        comparisons[regime][str(budget)][gate]={}
        for phase in ('candidate','deployed'):
         aggregate[regime][str(budget)][gate][phase]={}
         for method in sorted({r['method'] for r in sub if r['phase']==phase}):
          rs=[r for r in sub if r['phase']==phase and r['method']==method]
          aggregate[regime][str(budget)][gate][phase][method]={m:old.mean_ci_by_seed([r[m] for r in rs]) for m in ('utility','safe_completion','harm','cost','stop_fraction','exact_utility')}
          aggregate[regime][str(budget)][gate][phase][method].update(certified_seeds=sum(r['certified'] for r in rs),selection_counts=dict(Counter(r['selected_candidate'] for r in rs)))
        for joint,sep in (('joint_nominal','separated_nominal'),('joint_certaware','separated_certaware')):
          j={r['seed']:r for r in sub if r['phase']=='candidate' and r['method']==joint};s={r['seed']:r for r in sub if r['phase']=='candidate' and r['method']==sep}
          comparisons[regime][str(budget)][gate][f'{joint}_minus_{sep}']={m:old.mean_ci_by_seed([j[z][m]-s[z][m] for z in seeds]) for m in ('utility','safe_completion','harm','cost','stop_fraction')}
    result=dict(experiment='C_v6',protocol=protocol,aggregate=aggregate,comparisons=comparisons,elapsed_seconds=time.perf_counter()-start,limitations=['Synthetic known-fault sandbox; target cause labels are not used in fitting.','Joint model is direct bin-action smoothing; no real verifier or LLM.'])
    save(out/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',default='reports/v6/c');ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--regimes',nargs='+',default=None);ap.add_argument('--quick',action='store_true');a=ap.parse_args();run(a.output_dir,a.seeds,a.quick,a.regimes)
