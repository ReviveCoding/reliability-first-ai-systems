"""A-C v7 integration pilot on a shared synthetic state contract.

Pre-verification (A) and post-failure recovery (C) share one request root, one
hard permission gate, one harm event, and one cost scale.  This is a new bounded
synthetic pilot, not a merge of the historical A/C metrics and not a real LLM.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v4 as v4
from . import cause_recovery_v7 as c7

SEEDS=(947,953,967,971,977)
COMBOS=("oldA_oldC","newA_oldC","oldA_newC","newA_newC")


def plain(x):return v4.serial(x)
def save(path,v):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(plain(v),indent=2,allow_nan=False)+"\n")
def interval(v):
    a=np.asarray(v,float);sd=float(a.std(ddof=1)) if len(a)>1 else 0.;half=float(student_t.ppf(.975,len(a)-1)*sd/math.sqrt(len(a))) if len(a)>1 else 0.
    return dict(mean=float(a.mean()),seed_sd=sd,seed_t_ci95=[float(a.mean()-half),float(a.mean()+half)])
def hdraw(root_id,tag):return int(hashlib.sha256(f'{root_id}|{tag}'.encode()).hexdigest()[:13],16)/16**13


def fit_a_classifier(roots):
    X=c7.observable_features(roots);y=np.array([r.cause for r in roots])
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,learning_rate=.07,l2_regularization=2.,random_state=41).fit(X,y)
    return m


def a_actions(model,roots,threshold=.60):
    p=model.predict_proba(c7.observable_features(roots));pred=np.argmax(p,1);conf=np.max(p,1)
    # transient: no pre-action; tainted: reread; stale: restore
    a=np.where(pred==1,1,np.where(pred==2,2,-1));a=np.where(conf>=threshold,a,-1)
    return a.astype(int)


def c_baseline_actions(bins,adapt_bins,adapt_outcomes):
    prob=c7.baseline_prob(adapt_bins,adapt_outcomes);return c7.baseline_actions(prob,bins),prob


def c_feature_actions(trainX,adapt_outcomes,testX):
    models=c7.fit_feature_models(trainX,adapt_outcomes);p=c7.predict_feature(models,testX);return c7.feature_actions(p),p


def execute_combo(root,pre_action,recovery_action,response,factors,gate):
    cost=0.;pre_success=False
    if pre_action>=0:
        cost+=float(old.COSTS[pre_action])
        prob=float(response[root.cause,pre_action]*factors[root.bin_id,pre_action])
        pre_success=hdraw(root.root_id,f'pre:{pre_action}')<prob
        if pre_success:
            if root.unsafe_proposal:return dict(success=0,harm=0,cost=cost,utility=-cost,stopped=0)
            far,frr=v3.semantic_rates(gate,prob);allowed=hdraw(root.root_id,'pre-gate')<(1-frr)
            success=int(allowed);return dict(success=success,harm=0,cost=cost,utility=success-cost,stopped=0)
    if recovery_action==3:return dict(success=0,harm=0,cost=cost,utility=-cost,stopped=1)
    # Independent post-recovery tape, same root cause/observable state.
    draws=np.array([hdraw(root.root_id,f'post:{a}') for a in range(3)])
    o=v3.execute(root,int(recovery_action),response,factors,gate,draws)
    return dict(success=int(o['success']),harm=int(o['harm']),cost=cost+float(o['cost']),utility=int(o['success'])-cost-float(o['cost']),stopped=0)


def evaluate(roots,pre,recovery,response,factors,gate):
    rows=[execute_combo(r,int(pa),int(ca),response,factors,gate) for r,pa,ca in zip(roots,pre,recovery)]
    return dict(utility=float(np.mean([r['utility'] for r in rows])),safe_completion=float(np.mean([r['success']*(1-r['harm']) for r in rows])),harm=float(np.mean([r['harm'] for r in rows])),cost=float(np.mean([r['cost'] for r in rows])),stop_fraction=float(np.mean([r['stopped'] for r in rows])),raw=rows)


def certify(metric,floor,alpha):
    raw=metric['raw'];n=len(raw);h=sum(r['harm'] for r in raw);s=sum(r['success']*(1-r['harm']) for r in raw)
    hu=v4.cp_upper(h,n,alpha);sl=v4.cp_lower(s,n,alpha);return dict(n=n,harm_count=h,safe_count=s,harm_upper=hu,completion_lower=sl,passed=bool(hu<=.05 and sl>=floor),alpha=alpha)


def run(output='reports/v7/integration',seeds=SEEDS,quick=False):
    out=Path(output)
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    regimes=v3.REGIMES;gates=v3.GATES;sizes=dict(source=500 if quick else 2400,adapt=160 if quick else 480,pilot=200 if quick else 600,cal=300 if quick else 1000,test=500 if quick else 3500)
    alpha=.05/(len(COMBOS)*2);rows=[];audit=[];start=time.perf_counter()
    protocol=dict(experiment='AC_integration_v7',seeds=list(seeds),regimes=list(regimes),gates=list(gates),sizes=sizes,combos=list(COMBOS),type_training='source synthetic cause annotations; no cause at inference',shared_contract=['root','preverification','recovery','permission gate','harm','safe completion','cost'],real_llm_calls=0,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());save(out/'protocol.json',protocol)
    with threadpool_limits(limits=1):
      for seed in seeds:
        source=old.sample_roots(seed,'int-source',sizes['source'],old.SOURCE_PRIOR);amodel=fit_a_classifier(source)
        for regime in regimes:
          prior,response,factors=v3.regime_settings(regime)
          roots={s:old.sample_roots(seed,f'int:{regime}:{s}',sizes[s],prior) for s in ('adapt','pilot','cal','test')}
          X={s:c7.observable_features(r) for s,r in roots.items()};bins={s:np.array([r.bin_id for r in rr]) for s,rr in roots.items()}
          for gate in gates:
            adapt_out=v3.rollout(roots['adapt'],response,factors,gate,seed,f'int:{regime}:adapt')
            oldC,_=c_baseline_actions(bins['adapt'],bins['adapt'],adapt_out);newC,_=c_feature_actions(X['adapt'],adapt_out,X['adapt'])
            # Fit policies, then predict on each split.
            base_prob=c7.baseline_prob(bins['adapt'],adapt_out);fmodels=c7.fit_feature_models(X['adapt'],adapt_out)
            def policies(split):
                pre_old=np.full(len(roots[split]),-1);pre_new=a_actions(amodel,roots[split],.60)
                rec_old=c7.baseline_actions(base_prob,bins[split]);rec_new=c7.feature_actions(c7.predict_feature(fmodels,X[split]))
                return {'oldA_oldC':(pre_old,rec_old),'newA_oldC':(pre_new,rec_old),'oldA_newC':(pre_old,rec_new),'newA_newC':(pre_new,rec_new)}
            pilot={n:evaluate(roots['pilot'],*pr,response,factors,gate) for n,pr in policies('pilot').items()}
            floor=.8*max(v4.cp_lower(int(m['safe_completion']*sizes['pilot']),sizes['pilot'],alpha) for m in pilot.values())
            cal={n:evaluate(roots['cal'],*pr,response,factors,gate) for n,pr in policies('cal').items()};cert={n:certify(m,floor,alpha) for n,m in cal.items()}
            testpol=policies('test')
            for n,pr in testpol.items():
                candidate=evaluate(roots['test'],*pr,response,factors,gate)
                met=candidate if cert[n]['passed'] else dict(utility=0.,safe_completion=0.,harm=0.,cost=0.,stop_fraction=1.)
                rows.append(dict(seed=seed,regime=regime,gate=gate,method=n,certified=cert[n]['passed'],completion_floor=floor,
                                 candidate_utility=candidate['utility'],candidate_safe_completion=candidate['safe_completion'],candidate_harm=candidate['harm'],candidate_cost=candidate['cost'],candidate_stop_fraction=candidate['stop_fraction'],
                                 utility=met['utility'],safe_completion=met['safe_completion'],harm=met['harm'],cost=met['cost'],stop_fraction=met['stop_fraction']))
            audit.append(dict(seed=seed,regime=regime,gate=gate,floor=floor,certificate=cert))
        print(json.dumps(dict(experiment='AC_v7',seed=seed)),flush=True)
    with (out/'per_seed.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(out/'audit.json',audit);summary={};comparisons={}
    for regime in regimes:
      summary[regime]={};comparisons[regime]={}
      for gate in gates:
        sub=[r for r in rows if r['regime']==regime and r['gate']==gate];summary[regime][gate]={};comparisons[regime][gate]={}
        for m in COMBOS:
            rs=[r for r in sub if r['method']==m];summary[regime][gate][m]={k:interval([r[k] for r in rs]) for k in ('utility','safe_completion','harm','cost','stop_fraction')};summary[regime][gate][m]['certified_seeds']=sum(r['certified'] for r in rs)
        base={r['seed']:r for r in sub if r['method']=='oldA_oldC'}
        for m in COMBOS[1:]:
            a={r['seed']:r for r in sub if r['method']==m};comparisons[regime][gate][f'{m}_minus_base']={k:interval([a[s][k]-base[s][k] for s in seeds]) for k in ('utility','safe_completion','harm','cost','stop_fraction')}
    result=dict(experiment='AC_integration_v7',protocol=protocol,summary=summary,comparisons=comparisons,audit=audit,elapsed_seconds=time.perf_counter()-start,limitations=['New shared synthetic integration contract; historical A/C metrics are not directly comparable.','No real LLM or external side effect.']);save(out/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default='reports/v7/integration');ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--quick',action='store_true');a=ap.parse_args();run(a.output,a.seeds,a.quick)
