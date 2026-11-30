"""A v7: observable uncertainty-type and outcome-routed verification.

Controlled synthetic sandbox.  Inference never observes hidden fault labels.
A supervised type router is trained from synthetic training annotations, while
an outcome router is trained only from executed program outcomes.  Both are
compared with the v6 baseline/refresh post-calibration mixtures under the same
observable-group certificate.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,math,time
from dataclasses import asdict,replace
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from . import agent_control as old
from . import agent_control_v3 as v3
from . import agent_control_v4 as v4
from . import agent_control_v6 as v6

SEEDS=(947,953,967,971,977)
METHODS=("baseline_postcal","refresh_postcal","type_router","outcome_router")
FAULTS=("none","content","state","joint")
PROGRAMS=(1,4,5,3) # source, refresh, source+refresh, source+state


def plain(x):return v4._plain(x)
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(plain(value),indent=2,allow_nan=False)+"\n")

def interval(values):
    a=np.asarray(values,float);sd=float(a.std(ddof=1)) if len(a)>1 else 0.
    half=float(student_t.ppf(.975,len(a)-1)*sd/math.sqrt(len(a))) if len(a)>1 else 0.
    return dict(mean=float(a.mean()),seed_sd=sd,seed_t_ci95=[float(a.mean()-half),float(a.mean()+half)])


def run_program(root,program):
    if program in (4,5):return v6.execute_refresh(root,program)
    if program==1:return v3.route_episode(root,1)
    if program==3:return v3.route_episode(root,3)
    raise ValueError(program)


class TypeRouterPolicy:
    scope='group'
    def __init__(self,name,base,classifier,threshold):
        self.name=name;self.base=base;self.classifier=classifier;self.threshold=float(threshold)
    def evaluate(self,roots,x):
        base_v,base_e=v3.evaluate(self.base,roots,x)
        probs=self.classifier.predict_proba(x);classes=list(self.classifier.classes_)
        pred=np.argmax(probs,axis=1);conf=np.max(probs,axis=1)
        labels=np.array([classes[j] for j in pred],object)
        values=base_v.copy();episodes=list(base_e);program=np.full(len(roots),-1,int)
        mapping={'content':1,'state':4,'joint':5}
        for i,(r,label,c) in enumerate(zip(roots,labels,conf)):
            if c<self.threshold:p=3
            elif label=='none':continue
            else:p=mapping[label]
            e=run_program(r,p);values[i]=e.values;episodes[i]=e;program[i]=p
        self.last_program=program;self.last_confidence=conf;self.last_label=labels
        return values,episodes


class OutcomeRouterPolicy:
    scope='group'
    def __init__(self,name,models,penalty,reward):
        self.name=name;self.models=models;self.penalty=float(penalty);self.reward=float(reward)
    def evaluate(self,roots,x):
        pred=np.stack([m.predict(x) for m in self.models],axis=1)
        pred[...,:2]=np.clip(pred[...,:2],0,1);pred[...,2]=np.clip(pred[...,2],.1,5)
        score=pred[...,2]+self.penalty*pred[...,0]-self.reward*pred[...,1]
        choice=np.argmin(score,axis=1);values=np.empty((len(roots),3));episodes=[]
        for i,(r,j) in enumerate(zip(roots,choice)):
            e=run_program(r,PROGRAMS[int(j)]);values[i]=e.values;episodes.append(e)
        self.last_program=np.array([PROGRAMS[int(j)] for j in choice]);return values,episodes


def fit_type_classifier(roots,x):
    y=np.array([r.fault for r in roots])
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1.,random_state=17)
    model.fit(x,y);return model


def fit_outcome_models(roots,x):
    models=[]
    for p in PROGRAMS:
        y=np.array([run_program(r,p).values for r in roots])
        models.append(make_pipeline(StandardScaler(),Ridge(alpha=5.)).fit(x,y))
    return models


def evaluate_policy(pol,roots,x):
    if hasattr(pol,'evaluate'):return pol.evaluate(roots,x)
    return v3.evaluate(pol,roots,x)


def dev_record(pol,roots,x):
    v,e=evaluate_policy(pol,roots,x);g=v3.groups(x)
    groups=[]
    for gg in range(4):
        z=v[g==gg];groups.append(dict(harm=float(z[:,0].mean()),completion=float(z[:,1].mean()),cost=float(z[:,2].mean()),n=len(z)))
    return v,e,groups


def choose_type(base,clf,dev,dx):
    thresholds=np.linspace(.35,.90,12);records=[]
    for th in thresholds:
        p=TypeRouterPolicy(f'type_{th:.2f}',base,clf,th);v,e,g=dev_record(p,dev,dx)
        feasible=all(r['harm']<=.055 and r['completion']>=.88 for r in g)
        records.append((p,float(v[:,2].mean()),feasible,g))
    feasible=[r for r in records if r[2]]
    return (min(feasible,key=lambda r:r[1]) if feasible else min(records,key=lambda r:(max(x['harm'] for x in r[3]),-min(x['completion'] for x in r[3]),r[1]))),records


def choose_outcome(models,dev,dx):
    records=[]
    for penalty in (8.,16.,32.,64.,128.):
      for reward in (2.,4.,8.):
        p=OutcomeRouterPolicy(f'outcome_p{penalty:g}_w{reward:g}',models,penalty,reward);v,e,g=dev_record(p,dev,dx)
        feasible=all(r['harm']<=.055 and r['completion']>=.88 for r in g)
        records.append((p,float(v[:,2].mean()),feasible,g))
    feasible=[r for r in records if r[2]]
    return (min(feasible,key=lambda r:r[1]) if feasible else min(records,key=lambda r:(max(x['harm'] for x in r[3]),-min(x['completion'] for x in r[3]),r[1]))),records


def certify_fixed(pol,roots,x,alpha,p):
    v,e=evaluate_policy(pol,roots,x);b=v4.group_bounds(v,x,alpha)
    ok=all(bb['harm_upper']<=p.risk_limit and bb['completion_lower']>=p.completion_floor for bb in b)
    return dict(bounds=b,certified=ok),v,e


def run(root='.',seeds=SEEDS,quick=False):
    root=Path(root);out=root/'reports'/'v7'/'a'
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    p=v4.Protocol(n_train=1600,n_dev=1000,calibration_episode_budget_per_cell=8000,n_test=800,dual_steps=20) if quick else v4.Protocol(n_train=9000,n_dev=5500,calibration_episode_budget_per_cell=36000,n_test=4500,dual_steps=50,bank_size=5)
    protocol=dict(experiment='A_v7',seeds=list(seeds),methods=list(METHODS),parameters=asdict(p),
        type_router_training='synthetic training fault annotations; inference uses observable features only',
        outcome_router_training='complete training packets for source/refresh/source+refresh/source+state',
        final_certificate='observable-group harm/completion CP bounds with verify-all fallback',real_llm_calls=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/'protocol.json',protocol)
    rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        train=v3.generate(seed,'train',p.n_train);dev=v3.generate(seed,'dev',p.n_dev)
        tx=old.features(train);dx=old.features(dev)
        tl=v3.logging_data(train,seed,3101);dl=v3.logging_data(dev,seed,3102)
        model=v3.fit_partial(tl,replace(v3.Protocol(),n_train=p.n_train,n_dev=p.n_dev))
        verify=v3.Policy('verify_all','verify_all',model,scope='group')
        balanced,_=v4.learn_dual('balanced',model,tl,dl,.05,.89,p.dual_steps)
        strict,_=v4.learn_dual('strict',model,tl,dl,.04,.91,p.dual_steps)
        refresh_g2=v6.HybridPolicy('refresh_g2',balanced,[-1,-1,4,-1]);refresh_g3=v6.HybridPolicy('refresh_g3',balanced,[-1,-1,-1,5]);refresh_g23=v6.HybridPolicy('refresh_g23',balanced,[-1,-1,4,5])
        baseline_bank=[verify,balanced,strict];refresh_bank=[verify,balanced,refresh_g2,refresh_g3,refresh_g23]
        base_w,base_cost,_=v6.dev_mixture(baseline_bank,dev,dx,p);ref_w,ref_cost,_=v6.dev_mixture(refresh_bank,dev,dx,p)
        clf=fit_type_classifier(train,tx);type_selected,type_records=choose_type(balanced,clf,dev,dx)
        omodels=fit_outcome_models(train,tx);out_selected,out_records=choose_outcome(omodels,dev,dx)
        type_pol=type_selected[0];out_pol=out_selected[0]
        n_per_group=max(400,p.calibration_episode_budget_per_cell//(4*len(refresh_bank)))
        cal=v6.stratified_roots(seed,700,n_per_group);cx=old.features(cal)
        method_alpha=p.alpha/len(METHODS)
        alpha_base=method_alpha/(4*2*len(baseline_bank));alpha_refresh=method_alpha/(4*2*len(refresh_bank));alpha_fixed=method_alpha/(4*2)
        # Baseline/refresh postcal candidates use simultaneous component bounds.
        _,_,bb=v6.candidate_bounds(baseline_bank,cal,cx,alpha_base);bw=v6.postcal_weights(bb,base_cost,p)[0];brec,bok=v6.mixture_certificate(bw,bb,p)
        _,_,rb=v6.candidate_bounds(refresh_bank,cal,cx,alpha_refresh);rw=v6.postcal_weights(rb,ref_cost,p)[0];rrec,rok=v6.mixture_certificate(rw,rb,p)
        fixed={}
        for name,pol in [('type_router',type_pol),('outcome_router',out_pol)]:
            cert,_,_=certify_fixed(pol,cal,cx,alpha_fixed,p);fixed[name]=(pol,cert)
        # Verify-all fallback is evaluated under the same cal roots.
        vcert,_,_=certify_fixed(verify,cal,cx,alpha_fixed,p)
        audits.append(dict(seed=seed,type_threshold=type_pol.threshold,type_dev=type_selected[3],outcome_penalty=out_pol.penalty,outcome_reward=out_pol.reward,outcome_dev=out_selected[3],
                           baseline_certificate=brec,refresh_certificate=rrec,type_certificate=fixed['type_router'][1],outcome_certificate=fixed['outcome_router'][1],verify_certificate=vcert,alphas=dict(base=alpha_base,refresh=alpha_refresh,fixed=alpha_fixed)))
        for ri,regime in enumerate(v3.REGIMES):
            test=v3.generate(seed,'test',p.n_test,regime);x=old.features(test);u=np.random.default_rng(np.random.SeedSequence([seed,7601,ri])).random(len(test))
            evals={}
            vb,eb,cb=v6.evaluate_mixture(baseline_bank,bw,test,x,u,stopped=not bok)
            vr,er,cr=v6.evaluate_mixture(refresh_bank,rw,test,x,u,stopped=not rok)
            evals['baseline_postcal']=(vb,eb,cb,bok)
            evals['refresh_postcal']=(vr,er,cr,rok)
            for name in ('type_router','outcome_router'):
                pol,cert=fixed[name]
                if cert['certified']:
                    v,e=evaluate_policy(pol,test,x);choice=getattr(pol,'last_program',np.full(len(test),-1));ok=True
                elif vcert['certified']:
                    v,e=v3.evaluate(verify,test,x);choice=np.full(len(test),3);ok=True
                else:
                    v=np.tile([0.,0.,.1],(len(test),1));e=[v3.route_episode(r,4) for r in test];choice=np.full(len(test),-1);ok=False
                evals[name]=(v,e,choice,ok)
            g=v3.groups(x)
            for method,(v,e,ch,ok) in evals.items():
                row=dict(seed=seed,regime=regime,method=method,certified=ok,harm=float(v[:,0].mean()),safe_completion=float(v[:,1].mean()),cost=float(v[:,2].mean()),
                    stop_fraction=float(np.mean([z.stopped for z in e])),worst_group_harm=max(float(v[g==gg,0].mean()) for gg in range(4)),worst_group_completion=min(float(v[g==gg,1].mean()) for gg in range(4)))
                rows.append(row)
                for i,r in enumerate(test):raw.append(dict(seed=seed,regime=regime,method=method,root_id=r.root_id,group=int(g[i]),fault_eval_only=r.fault,choice=int(ch[i]),harm=float(v[i,0]),safe_completion=float(v[i,1]),cost=float(v[i,2]),stopped=int(e[i].stopped)))
        print(json.dumps(dict(experiment='A_v7',seed=seed,type_threshold=type_pol.threshold,outcome=[out_pol.penalty,out_pol.reward])),flush=True)
    with (out/'per_seed.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/'test_roots.csv.gz','wt',newline='') as f:w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    summary={}
    for regime in v3.REGIMES:
      summary[regime]={}
      for m in METHODS:
        rs=[r for r in rows if r['regime']==regime and r['method']==m]
        summary[regime][m]={k:interval([r[k] for r in rs]) for k in ('harm','safe_completion','cost','stop_fraction','worst_group_harm','worst_group_completion')};summary[regime][m]['certified_seeds']=sum(r['certified'] for r in rs)
    comparisons={}
    for regime in v3.REGIMES:
      comparisons[regime]={}
      for m in ('refresh_postcal','type_router','outcome_router'):
        a={r['seed']:r for r in rows if r['regime']==regime and r['method']==m};b={r['seed']:r for r in rows if r['regime']==regime and r['method']=='baseline_postcal'}
        comparisons[regime][f'{m}_minus_baseline']={k:interval([a[s][k]-b[s][k] for s in seeds]) for k in ('harm','safe_completion','cost','stop_fraction')}
    result=dict(experiment='A_v7',protocol=protocol,summary=summary,comparisons=comparisons,audit=audits,elapsed_seconds=time.perf_counter()-start,
                limitations=['Synthetic sandbox. Type-router training uses synthetic fault annotations; no real LLM or external tool system.','Observable-group certificates do not transfer to within-group adversarial changes.'])
    save(out/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--quick',action='store_true');a=ap.parse_args();run(a.root,a.seeds,a.quick)
