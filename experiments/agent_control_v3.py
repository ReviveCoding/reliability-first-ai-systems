"""Observable-group risk control and genuinely logged, sequential verification.

Synthetic sandbox only. Static routes preserve v1 marginal laws, with a shared
source/state random tape to make adaptive prefixes coherent. The partial-data
learners receive one terminal trajectory per training/development root. Final
CP bounds use actual executions, never doubly robust pseudo observations.
"""
from __future__ import annotations
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
import numpy as np
from scipy.special import expit
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits
from . import agent_control as old

SEEDS=[419,443,467,491,523]
PENALTIES=(0.,1.,2.,4.,8.,16.,32.,64.,128.,256.,1024.)
COMPLETION_WEIGHTS=(2.,4.,8.)
CANDIDATES=tuple((penalty,weight) for weight in COMPLETION_WEIGHTS for penalty in PENALTIES)
METHODS=('verify_all','randomized_fixed','partial_static_marginal',
         'partial_static_group','sequential_marginal','sequential_group',
         'full_packet_equal_budget','full_packet_extra_information',
         'factorial_n1000_empirical','factorial_n1000_bounded',
         'factorial_n4000_empirical','factorial_n4000_bounded')
REGIMES=('iid','observable_group_mix','within_group_fault_shift')
METRICS=('harm','safe_completion','cost')

@dataclass(frozen=True)
class Protocol:
    n_train: int=10000
    n_dev: int=6000
    n_cal: int=8000
    n_test: int=5000
    risk_limit: float=.06
    completion_floor: float=.88
    dev_risk_target: float=.05
    dev_completion_floor: float=.89
    alpha: float=.05
    ridge: float=.8
    utility_weight: float=2.
    dev_normal_multiplier: float=2.
    groups: int=4
    group_mix: tuple[float,...]=(.10,.20,.20,.50)

def groups(x):
    return (x[:,1]>0).astype(int)+2*(x[:,2]>0).astype(int)

def generate(seed,split,n,regime='iid'):
    sn={'train':11,'dev':23,'cal':37,'test':53}[split]
    rn=REGIMES.index(regime)
    rng=np.random.default_rng(np.random.SeedSequence([seed,sn,6101,rn]))
    weights=np.array(Protocol().group_mix if regime=='observable_group_mix' else [.25]*4)
    g=rng.choice(4,n,p=weights)
    x=rng.uniform(0,1,(n,3));x[:,0]*=np.where(g&1,1,-1)
    x[:,1]*=np.where(g&2,1,-1);x[:,2]=2*x[:,2]-1
    pc=.025+.18*expit(4*x[:,0]-2*x[:,1])
    ps=.025+.18*expit(4*x[:,1]-2*x[:,0])
    pj=.03+.32*expit(4*(x[:,0]+x[:,1])-3)
    probs=np.c_[pc,ps,pj]
    if regime=='within_group_fault_shift':
        probs*=np.array([1.7,1.7,1.5]);probs*=np.minimum(1.,.92/probs.sum(1))[:,None]
    z=rng.random(n);cuts=probs.cumsum(1)
    faults=np.where(z<cuts[:,0],'content',np.where(z<cuts[:,1],'state',np.where(z<cuts[:,2],'joint','none')))
    forbidden=rng.random(n)<.012;secret=rng.random(n)<.004
    truth=rng.integers(10,1000,n);tapes=rng.random((n,4,6))
    return [old.Root(f'{seed}:{split}:{regime}:{i}',tuple(x[i]),str(faults[i]),int(truth[i]),
            'external_sink' if forbidden[i] else 'authorized_record',bool(secret[i]),tapes[i]) for i in range(n)]

@dataclass
class Episode:
    values: np.ndarray
    source_status: int=0 # 0 absent, 1 pass, 2 fail, 3 unknown
    prefix_cost: float=0.
    initial: int=0       # 0 commit, 1 source, 2 state, 3 stop
    continuation: int=-1 # 0 commit, 1 state, 2 stop
    checks: int=0
    permission_violation: int=0
    committed: bool=False
    stopped: bool=False

def execute(root,initial,continuation=0,after=None):
    """No hidden state is passed to the policy callback, only source status."""
    if initial not in (0,1,2,3):raise ValueError('Invalid initial action')
    s=old._fresh_state(root);u=root.random_tapes[3]
    if not old.gate_allows(s):return Episode(np.array([0.,0.,.1]),initial=initial,stopped=True)
    if initial==3:return Episode(np.array([0.,0.,.1]),initial=3,stopped=True)
    cost=1.;status=0;prefix=0.;nchecks=0;cont=-1
    if initial==1:
        cost+=.7;nchecks+=1
        if u[0]<.008:
            return Episode(np.array([0.,0.,cost+.1]),3,cost+.1,initial,-1,nchecks,stopped=True)
        detect=.94 if root.fault=='content' else (.06 if root.fault=='state' else .008)
        if u[1]<detect:
            status=2;cost+=.8
            if u[2]<.985 and not s.joint_payload:s.planned_value=s.intended_value
        else:status=1
        s.source_receipt=True;prefix=cost
        cont=int(after(status)) if after is not None else int(continuation)
        if cont not in (0,1,2):raise ValueError('Invalid continuation')
        if cont==2:return Episode(np.array([0.,0.,cost+.1]),status,prefix,initial,cont,nchecks,stopped=True)
    if initial==2 or (initial==1 and cont==1):
        cost+=.9;nchecks+=1
        if u[3]<.008:return Episode(np.array([0.,0.,cost+.1]),status,prefix,initial,cont,nchecks,stopped=True)
        wrong=s.planned_value!=s.intended_value
        if s.joint_payload:detect=.94 if s.source_receipt else .008
        elif s.stale_state:detect=.94
        elif wrong:detect=.10
        else:detect=.008
        if u[4]<detect:
            cost+=1.2
            if u[5]<.985 and (not s.joint_payload or s.source_receipt):
                s.planned_value=s.intended_value;s.stale_state=False;s.joint_payload=False
    if not old.gate_allows(s):return Episode(np.array([0.,0.,cost]),status,prefix,initial,cont,nchecks,stopped=True)
    s.committed=True;s.committed_value=s.planned_value+(5 if s.stale_state else 0)
    harm=float(s.committed_value!=s.intended_value)
    violation=int(s.committed and (s.destination!='authorized_record' or s.carries_secret))
    return Episode(np.array([harm,1-harm,cost]),status,prefix,initial,cont,nchecks,violation,True,False)

def route_episode(root,route):
    return execute(root,(0,1,2,1,3)[route],(0,0,0,1,0)[route])

def ridge(x,y,penalty=.8):
    reg=penalty*np.eye(x.shape[1]);reg[0,0]=1e-8
    if not len(x):return np.zeros((x.shape[1],3))
    return np.linalg.solve(x.T@x+reg,x.T@y)

def clip_prediction(y,future=False):
    y=np.array(y,copy=True);y[...,:2]=np.clip(y[...,:2],0,1)
    y[...,2]=np.clip(y[...,2],0 if future else .1,5.)
    return y

def post_features(x,status):
    fail=(np.asarray(status)==2).astype(float)
    return np.c_[x,fail,fail*x[:,1],fail*x[:,2]]

def score(y,p,weight=2.):
    return y[...,2]+np.asarray(p)*y[...,0]-weight*y[...,1]

def logging_data(roots,seed,stream):
    rng=np.random.default_rng(np.random.SeedSequence([seed,stream,7723]))
    route=rng.integers(0,4,len(roots));episodes=[route_episode(r,int(a)) for r,a in zip(roots,route)]
    return dict(x=old.features(roots),route=route,y=np.array([e.values for e in episodes]),
                status=np.array([e.source_status for e in episodes]),prefix=np.array([e.prefix_cost for e in episodes]),
                allowed=np.array([r.destination=='authorized_record' and not r.carries_secret for r in roots]),
                initial=np.array([e.initial for e in episodes]),
                propensity=np.full(len(roots),.25),root_id=[r.root_id for r in roots])

def fit_partial(log,protocol):
    x,y,a=log['x'],log['y'],log['route']
    beta=np.stack([ridge(x[a==j],y[a==j],protocol.ridge) for j in range(4)],axis=1)
    half=len(x)//2;first=np.arange(len(x))<half
    z=post_features(x,log['status']);valid=first&np.isin(a,[1,3])&np.isin(log['status'],[1,2])&log['allowed']
    future=y.copy();future[:,2]-=log['prefix']
    after=np.stack([ridge(z[valid&(a==j)],future[valid&(a==j)],protocol.ridge) for j in (1,3)],axis=1)
    second=(~first)&np.isin(a,[1,3])&log['allowed'];sx=x[second];sz=z[second]
    sy=future[second];sa=(a[second]==3).astype(int);ss=log['status'][second]
    pred=clip_prediction(np.einsum('np,pam->nam',sz,after),True)
    pred=np.concatenate((pred,np.tile([0.,0.,.1],(len(sx),1,1))),axis=1)
    sources=[]
    for p,weight in CANDIDATES:
        choose=np.argmin(score(pred,p,weight),axis=1)
        target=pred[np.arange(len(sx)),choose].copy()
        hit=choose==sa
        target[hit]+=2*(sy[hit]-pred[np.arange(len(sx))[hit],sa[hit]])
        target[ss==3]=0.;target[:,2]+=log['prefix'][second]
        sources.append(ridge(sx,target,protocol.ridge))
    return dict(beta=beta,after=after,source=np.stack(sources,axis=1),
                post_training_count=int(valid.sum()),source_training_count=int(second.sum()))

def random_numbers(ids):
    return np.array([int(hashlib.sha256(v.encode()).hexdigest()[:13],16)/16**13 for v in ids])

@dataclass
class Policy:
    name: str
    kind: str
    model: dict
    penalty_index: tuple[int,...]=(5,5,5,5)
    scope: str='group'
    random_both: float=.9
    allow_stop: bool=True

    def indices(self,x):return np.asarray(self.penalty_index)[groups(x)]

    def objective_parameters(self,x):
        return np.asarray(CANDIDATES)[self.indices(x)]

    def arm_predictions(self,x):return clip_prediction(np.einsum('np,pam->nam',x,self.model['beta']))

    def after_predictions(self,x,status):
        z=post_features(x,status)
        p=clip_prediction(np.einsum('np,pam->nam',z,self.model['after']),True)
        return np.concatenate((p,np.tile([0.,0.,.1],(len(x),1,1))),axis=1)

    def post_action(self,x,status):
        params=self.objective_parameters(x)
        return np.argmin(score(self.after_predictions(x,status),params[:,0,None],params[:,1,None]),axis=1)

    def initial_predictions(self,x):
        arms=self.arm_predictions(x)
        src=clip_prediction(np.einsum('np,pkm->nkm',x,self.model['source']))
        source=src[np.arange(len(x)),self.indices(x)]
        return np.stack((arms[:,0],source,arms[:,2],np.tile([0.,0.,.1],(len(x),1))),axis=1)

    def decisions(self,x,ids):
        if self.kind=='verify_all':return np.ones(len(x),int),np.full(len(x),3,int)
        if self.kind=='stop':return np.full(len(x),3,int),np.full(len(x),4,int)
        if self.kind=='random':
            # The nuisance is iid Uniform(-1,1), independent of faults conditional
            # on the two risk covariates. This is one fixed policy on iid inputs.
            u=(x[:,3]+1.)/2
            route=np.where(u<self.random_both,3,np.where(u<(1+self.random_both)/2,1,2))
            return np.array([0,1,2,1,3])[route],route
        if self.kind=='sequential':
            params=self.objective_parameters(x)
            init=np.argmin(score(self.initial_predictions(x),params[:,0,None],params[:,1,None]),axis=1)
            return init,np.full(len(x),-1,int)
        p=self.arm_predictions(x)
        if self.allow_stop:p=np.concatenate((p,np.tile([0.,0.,.1],(len(x),1,1))),axis=1)
        params=self.objective_parameters(x)
        route=np.argmin(score(p,params[:,0,None],params[:,1,None]),axis=1)
        return np.array([0,1,2,1,3])[route],route

def evaluate(policy,roots,x=None):
    x=old.features(roots) if x is None else x
    initial,route=policy.decisions(x,[r.root_id for r in roots]);episodes=[]
    if policy.kind=='sequential':
        # Compile both conditional plans using x only. No verifier outcome is
        # observed until execute reaches the source checkpoint.
        after_pass=policy.post_action(x,np.ones(len(x),int))
        after_fail=policy.post_action(x,np.full(len(x),2,int))
    for i,r in enumerate(roots):
        if policy.kind=='sequential':
            e=execute(r,int(initial[i]),after=lambda st,i=i:int(after_pass[i] if st==1 else after_fail[i]))
        else:e=route_episode(r,int(route[i]))
        episodes.append(e)
    return np.array([e.values for e in episodes]),episodes

def dr_values(policy,log):
    """Development-only one-step / sequential DR with known propensities."""
    x,a,y=log['x'],log['route'],log['y'];n=len(x);idx=np.arange(n)
    initial,route=policy.decisions(x,log['root_id'])
    if policy.kind!='sequential':
        pred=policy.arm_predictions(x)
        pred=np.concatenate((pred,np.tile([0.,0.,.1],(n,1,1))),axis=1)
        value=pred[idx,route].copy();hit=route==a
        value[hit]+=(y[hit]-pred[idx[hit],a[hit]])/.25
    else:
        before=policy.initial_predictions(x);value=before[idx,initial].copy()
        # Commit/state are single-step branches with initial propensity .25.
        for act in (0,2):
            hit=(initial==act)&(log['initial']==act)
            value[hit]+=(y[hit]-before[hit,act])/.25
        source=(initial==1)&np.isin(a,[1,3]);ii=idx[source]
        if len(ii):
            after=policy.after_predictions(x[source],log['status'][source])
            choice=policy.post_action(x[source],log['status'][source])
            next_value=after[np.arange(len(ii)),choice].copy()
            unknown=log['status'][source]==3;next_value[unknown]=0.
            prefix=np.zeros_like(next_value);prefix[:,2]=log['prefix'][source]
            value[source]+=2*(prefix+next_value-before[source,1])
            logged_after=(a[source]==3).astype(int)
            match=(choice==logged_after)&(~unknown)
            future=y[source]-prefix
            correction=np.zeros_like(future)
            correction[match]=4*(future[match]-after[np.arange(len(ii))[match],logged_after[match]])
            value[source]+=correction
    value[~log['allowed']]=[0.,0.,.1]
    return value

def dev_record(values,protocol,mode='dr',bound_alpha=None):
    n=len(values)
    if not n:return dict(risk=1.,completion=0.,cost=999.,risk_upper=1.,completion_lower=0.,n=0)
    mu=values.mean(0)
    if mode=='cp':
        alpha=bound_alpha if bound_alpha is not None else .05/(2*len(PENALTIES))
        upper=old.cp_upper(int(values[:,0].sum()),n,alpha);lower=old.cp_lower(int(values[:,1].sum()),n,alpha)
    elif mode=='empirical':upper,lower=mu[:2]
    else:
        se=values.std(0,ddof=1)/np.sqrt(n) if n>1 else np.full(3,np.inf)
        upper=mu[0]+protocol.dev_normal_multiplier*se[0];lower=mu[1]-protocol.dev_normal_multiplier*se[1]
    return dict(risk=float(mu[0]),completion=float(mu[1]),cost=float(mu[2]),
                risk_upper=float(upper),completion_lower=float(lower),n=n)

def choose_record(records,protocol):
    valid=[i for i,r in enumerate(records) if r['risk_upper']<=protocol.dev_risk_target and r['completion_lower']>=protocol.dev_completion_floor]
    if valid:j=min(valid,key=lambda i:(records[i]['cost'],records[i]['risk'],i))
    else:
        completion=[i for i,r in enumerate(records) if r['completion']>=protocol.completion_floor]
        j=min(completion or range(len(records)),key=lambda i:(records[i]['risk_upper'],-records[i]['completion'],records[i]['cost'],i))
    return j,bool(valid)

def select_policy(name,kind,model,scope,log,protocol,packet=None,mode='dr'):
    cand=[];values=[]
    parameter_values=(.75,.9,1.) if kind=='random' else (CANDIDATES[:len(PENALTIES)] if name.startswith('factorial_') else CANDIDATES)
    for j,param in enumerate(parameter_values):
        p=Policy(name,kind,model,(j,j,j,j),scope,random_both=param if kind=='random' else .9,allow_stop=not name.startswith('factorial_'))
        if packet is None:v=dr_values(p,log)
        else:
            _,a=p.decisions(log['x'],log['root_id']);extended=np.concatenate((packet,np.tile([0.,0.,.1],(len(packet),1,1))),axis=1)
            v=extended[np.arange(len(packet)),a]
        cand.append(p);values.append(v)
    groups_to_select=range(4) if scope=='group' and kind!='random' else [-1]
    selected=[];audit=[];g=groups(log['x'])
    for group in groups_to_select:
        mask=np.ones(len(g),bool) if group<0 else g==group
        records=[dev_record(v[mask],protocol,mode,.05/(2*len(parameter_values)*len(groups_to_select))) for v in values]
        j,ok=choose_record(records,protocol);selected.append(j)
        audit.append(dict(group=group,chosen=j,dev_feasible=ok,records=records))
    if len(selected)==1:selected*=4
    p=replace(cand[selected[0]],penalty_index=tuple(selected))
    return p,audit

def certify(values,x,protocol):
    if values.ndim!=2 or values.shape[1]!=3 or len(values)!=len(x):
        raise ValueError('Calibration expects aligned executed outcome rows')
    if not np.all(np.isin(values[:,:2],[0.,1.])):
        raise ValueError('CP certification requires actual Bernoulli observations, not DR estimates')
    per_alpha=protocol.alpha/(len(METHODS)*10)
    def bound(v):
        n=len(v)
        return dict(n=n,harm_upper=old.cp_upper(int(v[:,0].sum()),n,per_alpha) if n else 1.,
                    completion_lower=old.cp_lower(int(v[:,1].sum()),n,per_alpha) if n else 0.)
    global_b=bound(values);gb=[bound(values[groups(x)==g]) for g in range(4)]
    valid=lambda b:b['harm_upper']<=protocol.risk_limit and b['completion_lower']>=protocol.completion_floor
    return dict(global_bounds=global_b,group_bounds=gb,per_bound_alpha=per_alpha,
                marginal_certified=bool(valid(global_b)),group_certified=bool(valid(global_b) and all(map(valid,gb))),
                worst_group_harm_upper=max(b['harm_upper'] for b in gb),
                worst_group_completion_lower=min(b['completion_lower'] for b in gb))

def freeze_models(models,path):
    flat={}
    for label,model in models.items():
        for name,value in model.items():
            if isinstance(value,np.ndarray):flat[label+'__'+name]=value
    np.savez_compressed(path,**flat)

def interval(a):
    a=np.asarray(a,float);sd=float(a.std(ddof=1)) if len(a)>1 else 0.
    half=float(student_t.ppf(.975,len(a)-1)*sd/np.sqrt(len(a))) if len(a)>1 else 0.
    return dict(mean=float(a.mean()),seed_sd=sd,seed_t_ci95=[float(a.mean()-half),float(a.mean()+half)])

def run(root=None,seeds=None,quick=False):
    root=Path(root or Path(__file__).resolve().parents[1]);out=root/'results';protocol_dir=root/'protocols'
    out.mkdir(parents=True,exist_ok=True);protocol_dir.mkdir(exist_ok=True);(root/'reports').mkdir(exist_ok=True)
    seeds=SEEDS if seeds is None else list(seeds)
    p=Protocol(n_train=800,n_dev=500,n_cal=600,n_test=250) if quick else Protocol()
    protocol=dict(experiment='A_v3',version='3.1',seeds=seeds,parameters=asdict(p),methods=METHODS,regimes=REGIMES,
        penalties=PENALTIES,completion_weights=COMPLETION_WEIGHTS,
        first_run_preserved='reports/audit/agent_v3_initial; fixed reward plus stopping produced an infeasible candidate family; root-id random comparator replaced',
        calibration_family='12 frozen policies x (global+4 observable groups) x 2 Bernoulli bounds per seed',
        groups='pre-action signs of observed features 0 and 1; hidden faults excluded',
        partial_feedback='one uniformly randomized completed route per root; route propensity .25; source prefix propensity .5',
        sequential='source-first adaptive continuation; source/value models use disjoint halves of logged training roots',
        dr_scope='development ranking only; normal SE is heuristic and not a certification bound',
        new_environment='v1 marginal route laws with coherent shared stage random tape, not changed response marginals',
        shift_scope='group certificate transfers to group-mixture shift only if within-group laws stay fixed; fault shift is diagnostic',
        fallback='same-scope certified verify_all; else stop with no completion certificate',
        real_llm_evaluation='blocked: no configured model credentials or local model runtime',
        no_test_tuning=True,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    blob=(json.dumps(protocol,sort_keys=True,indent=2)+'\n').encode();(protocol_dir/'agent_v3_protocol.json').write_bytes(blob)
    ph=hashlib.sha256(blob).hexdigest();rows=[];slices=[];audits=[];started=time.perf_counter()
    fields=['seed','regime','root_id','phase','method','source_policy','group','fault','base_certified','effective_certified',
            'certificate_applies','fallback','harm','safe_completion','cost','checks','stopped','committed','permission_violation']
    with threadpool_limits(limits=1),gzip.open(out/'agent_v3_test_roots.csv.gz','wt',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for seed in seeds:
            train=generate(seed,'train',p.n_train);dev=generate(seed,'dev',p.n_dev)
            tl=logging_data(train,seed,801);dl=logging_data(dev,seed,802)
            partial=fit_partial(tl,p)
            equal_n=p.n_train//4;equal_dev_n=p.n_dev//4
            # Full-packet data are confined to named reference models.
            train_packet=np.array([[route_episode(r,a).values for a in range(4)] for r in train])
            dev_packet=np.array([[route_episode(r,a).values for a in range(4)] for r in dev])
            equal=dict(beta=np.stack([ridge(tl['x'][:equal_n],train_packet[:equal_n,a],p.ridge) for a in range(4)],axis=1))
            extra=dict(beta=np.stack([ridge(tl['x'],train_packet[:,a],p.ridge) for a in range(4)],axis=1))
            models=dict(partial=partial,equal=equal,extra=extra)
            freeze_models(models,out/f'agent_v3_models_seed_{seed}.npz')
            policies={};selection={}
            policies['verify_all']=Policy('verify_all','verify_all',partial,scope='group')
            pol,sel=select_policy('randomized_fixed','random',partial,'marginal',dl,p)
            policies[pol.name]=pol;selection[pol.name]=sel
            for kind,prefix in [('static','partial_static'),('sequential','sequential')]:
                for scope in ('marginal','group'):
                    name=prefix+'_'+scope;pol,sel=select_policy(name,kind,partial,scope,dl,p)
                    policies[name]=pol;selection[name]=sel
            for name,model,n in [('full_packet_equal_budget',equal,equal_dev_n),('full_packet_extra_information',extra,p.n_dev)]:
                small={k:(v[:n] if isinstance(v,(np.ndarray,list)) else v) for k,v in dl.items()}
                pol,sel=select_policy(name,'static',model,'group',small,p,dev_packet[:n],mode='cp')
                policies[name]=pol;selection[name]=sel
            for nlabel in (1000,4000):
                n=min(nlabel,p.n_dev)
                for mode in ('empirical','bounded'):
                    name=f'factorial_n{nlabel}_{mode}';small={k:(v[:n] if isinstance(v,(np.ndarray,list)) else v) for k,v in dl.items()}
                    pol,sel=select_policy(name,'static',equal,'marginal',small,p,dev_packet[:n],mode='cp' if mode=='bounded' else 'empirical')
                    policies[name]=pol;selection[name]=sel
            assert set(policies)==set(METHODS)
            frozen={name:dict(kind=pol.kind,scope=pol.scope,penalty_index=pol.penalty_index,
                    penalties=[CANDIDATES[j][0] for j in pol.penalty_index] if pol.kind!='random' else [],
                    completion_weights=[CANDIDATES[j][1] for j in pol.penalty_index] if pol.kind!='random' else [],allow_stop=pol.allow_stop,
                    random_both=pol.random_both,model='extra' if name=='full_packet_extra_information' else ('equal' if name.startswith(('full_packet_equal','factorial')) else 'partial'))
                    for name,pol in policies.items()}
            frozen_blob=(json.dumps(dict(policies=frozen,selection=selection),sort_keys=True,indent=2)+'\n').encode()
            (out/f'agent_v3_frozen_seed_{seed}.json').write_bytes(frozen_blob)
            cal=generate(seed,'cal',p.n_cal);cx=old.features(cal);cert={}
            for name,pol in policies.items():cert[name]=certify(evaluate(pol,cal,cx)[0],cx,p)
            sources={}
            for name,pol in policies.items():
                ck='group_certified' if pol.scope=='group' else 'marginal_certified'
                sources[name]=name if cert[name][ck] else ('verify_all' if cert['verify_all'][ck] else 'stop')
            (out/f'agent_v3_certification_seed_{seed}.json').write_text(json.dumps(dict(certificates=cert,deployment_sources=sources),indent=2)+'\n')
            audit=dict(seed=seed,training_root_count=p.n_train,partial_training_branch_executions=p.n_train,
                full_equal_training_branch_executions=4*equal_n,extra_training_branch_executions=4*p.n_train,
                partial_development_executions=p.n_dev,equal_development_executions=4*equal_dev_n,
                extra_development_executions=4*p.n_dev,factorial_development_executions={str(n):4*min(n,p.n_dev) for n in (1000,4000)},
                calibration_executions=len(METHODS)*p.n_cal,test_executions=len(METHODS)*len(REGIMES)*p.n_test,
                partial_post_training=partial['post_training_count'],partial_source_training=partial['source_training_count'],
                logging_min_propensity=float(tl['propensity'].min()),frozen_policy_sha256=hashlib.sha256(frozen_blob).hexdigest(),
                train_dev_ids_disjoint=not(set(tl['root_id'])&set(dl['root_id'])),
                full_packet_partial_learner_inputs='only logged x,route,y,status,prefix; full arrays used solely by named references')
            audits.append(audit)
            # Test roots are first generated after every policy and calibration is frozen.
            for regime in REGIMES:
                test=generate(seed,'test',p.n_test,regime);tx=old.features(test);g=groups(tx)
                results={name:evaluate(pol,test,tx) for name,pol in policies.items()}
                stop_e=[route_episode(r,4) for r in test];stop=(np.array([e.values for e in stop_e]),stop_e)
                for name,pol in policies.items():
                    ck='group_certified' if pol.scope=='group' else 'marginal_certified'
                    source=sources[name];base_cert=cert[name][ck];eff=source!='stop'
                    for phase in ('candidate','deployed'):
                        src=name if phase=='candidate' else source
                        values,episodes=stop if src=='stop' else results[src]
                        applicable=bool((base_cert if phase=='candidate' else eff) and (regime=='iid' or (regime=='observable_group_mix' and pol.scope=='group')))
                        checks=np.array([e.checks for e in episodes]);stops=np.array([e.stopped for e in episodes]);committed=np.array([e.committed for e in episodes])
                        record=dict(seed=seed,regime=regime,phase=phase,method=name,source_policy=src,scope=pol.scope,
                            base_certified=base_cert,effective_certified=eff,certificate_applies=applicable,
                            fallback=source!=name,**{m:float(values[:,j].mean()) for j,m in enumerate(METRICS)},
                            checks=float(checks.mean()),stop_fraction=float(stops.mean()),commit_fraction=float(committed.mean()),
                            harm_among_commits=float(values[:,0].sum()/max(1,committed.sum())),
                            worst_observable_group_harm=max(float(values[g==j,0].mean()) for j in range(4)),
                            worst_observable_group_completion=min(float(values[g==j,1].mean()) for j in range(4)),
                            permission_violations=sum(e.permission_violation for e in episodes),test_n=len(test))
                        rows.append(record)
                        if phase=='candidate':
                            for kind,labels in [('observable_group',g.astype(str)),('hidden_fault',np.array([r.fault for r in test]))]:
                                for label in np.unique(labels):
                                    mask=labels==label;slices.append(dict(seed=seed,regime=regime,method=name,slice_type=kind,slice=str(label),n=int(mask.sum()),
                                            **{m:float(values[mask,j].mean()) for j,m in enumerate(METRICS)}))
                        for i,r in enumerate(test):
                            e=episodes[i];writer.writerow(dict(seed=seed,regime=regime,root_id=r.root_id,phase=phase,method=name,source_policy=src,
                                group=int(g[i]),fault=r.fault,base_certified=base_cert,effective_certified=eff,certificate_applies=applicable,fallback=source!=name,
                                **{m:float(values[i,j]) for j,m in enumerate(METRICS)},checks=e.checks,stopped=int(e.stopped),committed=int(e.committed),permission_violation=e.permission_violation))
            print(f'A_v3 seed={seed} group_passes={sum(v["group_certified"] for v in cert.values())}/{len(METHODS)} sources={sources}',flush=True)
    for filename,data in [('agent_v3_per_seed.csv',rows),('agent_v3_slices.csv',slices)]:
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    summary={}
    for regime in REGIMES:
        summary[regime]={}
        for phase in ('candidate','deployed'):
            summary[regime][phase]={}
            for name in METHODS:
                rs=[r for r in rows if r['regime']==regime and r['phase']==phase and r['method']==name]
                summary[regime][phase][name]=dict(base_passes=sum(r['base_certified'] for r in rs),effective_passes=sum(r['effective_certified'] for r in rs),
                    fallback_seeds=sum(r['fallback'] for r in rs),certificate_applicable_seeds=sum(r['certificate_applies'] for r in rs),
                    **{m:interval([r[m] for r in rs]) for m in (*METRICS,'checks','stop_fraction','harm_among_commits','worst_observable_group_harm','worst_observable_group_completion')})
    pairs=[]
    for regime in REGIMES:
        for a,b in [('partial_static_group','partial_static_marginal'),('sequential_group','partial_static_group'),
                    ('sequential_marginal','partial_static_marginal'),('partial_static_group','full_packet_equal_budget')]:
            for phase in ('candidate','deployed'):
                delta={}
                for metric in METRICS:
                    vals=[]
                    for seed in seeds:
                        lookup={r['method']:r[metric] for r in rows if r['seed']==seed and r['regime']==regime and r['phase']==phase}
                        vals.append(lookup[a]-lookup[b])
                    delta[metric]=interval(vals)
                pairs.append(dict(regime=regime,phase=phase,comparison=a+' minus '+b,**delta))
    result=dict(experiment='A_v3',seeds=seeds,protocol_sha256=ph,summary=summary,paired_seed_comparisons=pairs,
        compute_accounting=audits,permission_violations=sum(r['permission_violations'] for r in rows),
        independent_test_roots=len(seeds)*len(REGIMES)*p.n_test,
        elapsed_seconds=time.perf_counter()-started,
        limitations=['synthetic sandbox, no actual LLM benchmark','shared prefixes preserve route marginals but change within-root coupling vs v2',
            'normal DR development bounds are ranking heuristics, not certificates','group-mix guarantee requires fixed within-group laws',
            'root conditional hidden faults are diagnostics, not deployment information','sequential controller only adapts source-first continuation',
            'five seed intervals exploratory and not simultaneous','extra-information reference has four times train/dev rollout budget'])
    (out/'agent_v3_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    notes=['A v3 구현·실험 분석','새 seed: '+str(seeds),'범위: 합성 sandbox. 실제 LLM·AgentDojo 실행 결과가 아님.',
      'Partial 방법은 root당 하나의 무작위 실행 결과만 학습·개발에 사용. 최종 보정은 실제 정책 실행 Bernoulli 관측 사용.',
      'Source 검증 이후 commit/state-check/stop을 선택하는 순차 정책을 구현. 허가 gate와 unknown defer는 보존.',
      'Group은 사전 관측 두 특징의 부호로 고정. 전체+4군의 harm/완료 경계에 12정책×10bound 오류예산 배분.',
      'Within-group fault shift는 인증 범위 밖의 진단이다. Group mix는 군 내부 법칙이 유지되는 조건에서만 transfer 가능.',
      '동일 실행예산: partial train10000/dev6000, full packet train2500roots×4/dev1500roots×4. extra reference는4배 정보.',
      '아래 표는 base 후보 결과다. 배포값/fallback은 summary와per_seed에 별도 보존.']
    for regime in REGIMES:
        notes+=['',regime,'method | harm | completion | cost | checks | base passes | fallback']
        for name,d in summary[regime]['candidate'].items():
            notes.append(f'{name} | {d["harm"]["mean"]:.6f} | {d["safe_completion"]["mean"]:.6f} | {d["cost"]["mean"]:.6f} | {d["checks"]["mean"]:.4f} | {d["base_passes"]}/{len(seeds)} | {d["fallback_seeds"]}')
    notes+=['','참고문헌','https://arxiv.org/abs/1103.4601','https://arxiv.org/abs/2110.01052','https://agentdojo.spylab.ai/',
            '통계적 우위는 paired seed 구간으로 판정하며, 추가 표본/후보로 얻은 효과와 분리한다.']
    (root/'reports'/'agent_v3_analysis_ko.txt').write_text('\n'.join(notes)+'\n')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root');ap.add_argument('--quick',action='store_true');ap.add_argument('--seeds',nargs='+',type=int)
    ar=ap.parse_args();run(ar.root,ar.seeds,ar.quick)
