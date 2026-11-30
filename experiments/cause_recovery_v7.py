"""C v7: feature-joint final-outcome model with reference anchoring.

Synthetic known-fault sandbox.  Hidden cause labels are not passed to fitting.
Additional observable provenance/freshness/service signals are generated with
noise and used by per-action multinomial outcome models.  A frozen baseline
bin policy is retained unless predicted utility gain and harm-delta thresholds
support switching.  The finite threshold family is independently certified.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,math,time
from pathlib import Path
from collections import Counter

import numpy as np
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import cause_recovery as old
from . import cause_recovery_v3 as v3
from . import cause_recovery_v4 as v4
from . import cause_recovery_v6 as v6

SEEDS=(947,953,967,971,977)
BUDGETS=(120,480)
METHODS=("separated_baseline","feature_nominal","anchored_deployed")
RISK=.05


def plain(x):return v4.serial(x)
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(plain(value),indent=2,allow_nan=False)+"\n")

def interval(values):
    a=np.asarray(values,float);sd=float(a.std(ddof=1)) if len(a)>1 else 0.
    half=float(student_t.ppf(.975,len(a)-1)*sd/math.sqrt(len(a))) if len(a)>1 else 0.
    return dict(mean=float(a.mean()),seed_sd=sd,seed_t_ci95=[float(a.mean()-half),float(a.mean()+half)])


def stable_noise(root_id,tag):
    h=hashlib.sha256(f'{root_id}|{tag}'.encode()).hexdigest()[:13]
    return int(h,16)/16**13


def observable_features(roots):
    """No private cause label appears directly; scores mimic noisy diagnostics."""
    out=[]
    for r in roots:
        # Cause influences observable sensors in the simulator, but is never an input.
        c=r.cause
        n=lambda tag:(stable_noise(r.root_id,tag)-.5)
        provenance=np.clip((.85,.25,.72)[c]+.34*n('prov'),0,1)
        freshness=np.clip((.78,.72,.20)[c]+.34*n('fresh'),0,1)
        service=np.clip((.22,.78,.72)[c]+.34*n('service'),0,1)
        disagreement=np.clip(abs(provenance-freshness)+.25*n('disagree'),0,1)
        one=np.eye(8)[r.bin_id]
        out.append(np.r_[one,provenance,freshness,service,disagreement,
                         provenance*freshness,service*disagreement])
    return np.asarray(out,float)


class CategoryModel:
    def __init__(self,model=None,constant=None):self.model=model;self.constant=constant
    def predict(self,X):
        if self.model is None:return np.tile(self.constant,(len(X),1))
        raw=self.model.predict_proba(X);p=np.zeros((len(X),3))
        for j,c in enumerate(self.model.classes_):p[:,int(c)]=raw[:,j]
        # Tiny symmetric floor preserves all categories without changing rankings materially.
        p=(p+1e-4);return p/p.sum(1,keepdims=True)


def outcome_categories(outcomes):
    safe=outcomes['success']*(1-outcomes['harm']);harm=outcomes['harm']
    return np.where(safe,0,np.where(harm,1,2)).astype(int)


def fit_feature_models(X,outcomes):
    models=[]
    cats=outcome_categories(outcomes)
    for a in range(3):
        y=cats[:,a];values,counts=np.unique(y,return_counts=True)
        if len(values)<2:
            p=np.full(3,.5);p[values[0]]+=len(y);p/=p.sum();models.append(CategoryModel(constant=p))
        else:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.7,max_iter=1000,class_weight=None,random_state=31))
            model.fit(X,y);models.append(CategoryModel(model=model))
    return models


def predict_feature(models,X):
    return np.stack([m.predict(X) for m in models],axis=1)


def baseline_prob(bins,outcomes):
    return v6.fit_separated(bins,outcomes)


def baseline_actions(prob,bins):
    util=prob[:,:,0]-old.COSTS[None,:3]
    return np.argmax(util[bins],axis=1).astype(int)


def feature_actions(prob):
    return np.argmax(prob[:,:,0]-old.COSTS[None,:3],axis=1).astype(int)


def anchored_actions(base_prob,bins,feat_prob,gain_threshold,harm_threshold):
    ba=baseline_actions(base_prob,bins);fa=feature_actions(feat_prob);rows=np.arange(len(bins))
    bu=base_prob[bins[rows],ba,0]-old.COSTS[ba]
    fu=feat_prob[rows,fa,0]-old.COSTS[fa]
    bh=base_prob[bins[rows],ba,1];fh=feat_prob[rows,fa,1]
    switch=(fu-bu>=gain_threshold)&(fh-bh<=harm_threshold)
    return np.where(switch,fa,ba),switch,fu-bu,fh-bh


def evaluate_actions(actions,outcomes):
    rows=np.arange(len(actions));ext=lambda v:np.column_stack((v,np.zeros(len(actions))))[rows,actions]
    success=ext(outcomes['success']);harm=ext(outcomes['harm']);safe=success*(1-harm);cost=old.COSTS[actions]
    return dict(utility=float(np.mean(success-cost)),safe_completion=float(np.mean(safe)),harm=float(np.mean(harm)),cost=float(np.mean(cost)),stop_fraction=float(np.mean(actions==3)),
                success=success,harm_vector=harm,safe_vector=safe)


def cp_cert(actions,outcomes,floor,alpha):
    met=evaluate_actions(actions,outcomes);n=len(actions);kh=int(met['harm_vector'].sum());ks=int(met['safe_vector'].sum())
    hu=v4.cp_upper(kh,n,alpha);sl=v4.cp_lower(ks,n,alpha)
    return dict(harm_count=kh,safe_count=ks,n=n,harm_upper=hu,completion_lower=sl,passed=bool(hu<=RISK and sl>=floor),alpha=alpha)


def pilot_floor(candidates,outcomes,alpha):
    lowers=[]
    for a in candidates:
        m=evaluate_actions(a,outcomes);lowers.append(v4.cp_lower(int(m['safe_vector'].sum()),len(a),alpha))
    return .8*max(lowers),lowers


def threshold_specs():
    specs=[dict(name='baseline',gain=1e9,harm=-1e9),dict(name='feature',gain=-1e9,harm=1e9)]
    for gain in (0.,.01,.03,.05):
      for harm in (-.02,0.,.01,.02):specs.append(dict(name=f'anchor_g{gain:.2f}_h{harm:.2f}',gain=gain,harm=harm))
    return specs


def actions_for_spec(spec,base_prob,bins,feat_prob):
    if spec['name']=='baseline':return baseline_actions(base_prob,bins),np.zeros(len(bins),bool),np.zeros(len(bins)),np.zeros(len(bins))
    if spec['name']=='feature':return feature_actions(feat_prob),np.ones(len(bins),bool),np.zeros(len(bins)),np.zeros(len(bins))
    return anchored_actions(base_prob,bins,feat_prob,spec['gain'],spec['harm'])


def run(output_dir='reports/v7/c',seeds=SEEDS,quick=False,regimes=None):
    out=Path(output_dir);regimes=tuple(v3.REGIMES if regimes is None else regimes)
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    budgets=(80,120) if quick else BUDGETS
    sizes=dict(adapt=max(budgets),selection=300 if quick else 1200,pilot=200 if quick else 600,calibration=300 if quick else 1000,test=500 if quick else 3500)
    specs=threshold_specs();alpha_pilot=.05/(len(regimes)*len(v3.GATES)*len(budgets)*2);alpha_cal=.05/(len(specs)*2)
    protocol=dict(experiment='C_v7',seeds=list(seeds),regimes=list(regimes),budgets=list(budgets),sizes=sizes,methods=list(METHODS),candidate_specs=specs,
        observable_features='bin one-hot plus noisy provenance/freshness/service/disagreement; hidden cause labels excluded from fitting',
        final_certificate='actual root harm and safe-completion CP bounds',real_llm_calls=0,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/'protocol.json',protocol)
    rows=[];raw_rows=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
       for regime in regimes:
        prior,response,factors=v3.regime_settings(regime)
        roots={s:old.sample_roots(seed,f'v7:{regime}:{s}',sizes[s],prior) for s in sizes}
        bins={s:np.array([r.bin_id for r in rs]) for s,rs in roots.items()};X={s:observable_features(rs) for s,rs in roots.items()}
        obs={(s,g):v3.rollout(roots[s],response,factors,g,seed,f'v7:{regime}:{s}') for s in roots for g in v3.GATES}
        for budget in budgets:
         for gate in v3.GATES:
            adapt={k:v[:budget] for k,v in obs[('adapt',gate)].items()};ab=bins['adapt'][:budget];ax=X['adapt'][:budget]
            base=baseline_prob(ab,adapt);fm=fit_feature_models(ax,adapt)
            fp={s:predict_feature(fm,X[s]) for s in ('selection','pilot','calibration','test')}
            bp=base
            pilot_candidates=[]
            for spec in (specs[0],specs[1]):pilot_candidates.append(actions_for_spec(spec,bp,bins['pilot'],fp['pilot'])[0])
            floor,pilot_lowers=pilot_floor(pilot_candidates,obs[('pilot',gate)],alpha_pilot)
            candidates=[]
            for spec in specs:
                sa,sw,gain,hd=actions_for_spec(spec,bp,bins['selection'],fp['selection']);sm=evaluate_actions(sa,obs[('selection',gate)])
                ca,cs,_,_=actions_for_spec(spec,bp,bins['calibration'],fp['calibration']);cert=cp_cert(ca,obs[('calibration',gate)],floor,alpha_cal)
                candidates.append(dict(spec=spec,selection=sm,certificate=cert,selection_switch_rate=float(sw.mean()),calibration_switch_rate=float(cs.mean())))
            passing=[c for c in candidates if c['certificate']['passed']]
            selected=max(passing,key=lambda c:(c['selection']['utility'],-c['selection']['harm'],-c['selection']['cost'],c['spec']['name'])) if passing else None
            methods={'separated_baseline':next(c for c in candidates if c['spec']['name']=='baseline'),'feature_nominal':next(c for c in candidates if c['spec']['name']=='feature'),'anchored_deployed':selected}
            for method,cand in methods.items():
                if cand is None:
                    action=np.full(len(bins['test']),3);certified=False;selected_name='stop'
                else:
                    action,sw,gain,hd=actions_for_spec(cand['spec'],bp,bins['test'],fp['test']);certified=bool(cand['certificate']['passed']);selected_name=cand['spec']['name']
                    if not certified:action=np.full(len(action),3);selected_name='stop'
                met=evaluate_actions(action,obs[('test',gate)])
                rows.append(dict(seed=seed,regime=regime,budget=budget,gate=gate,method=method,selected_candidate=selected_name,certified=certified,completion_floor=floor,
                                 utility=met['utility'],safe_completion=met['safe_completion'],harm=met['harm'],cost=met['cost'],stop_fraction=met['stop_fraction']))
                for ii,(root,act,succ,harmv,safev) in enumerate(zip(roots['test'],action,met['success'],met['harm_vector'],met['safe_vector'])):
                    raw_rows.append(dict(seed=seed,regime=regime,budget=budget,gate=gate,method=method,root_id=root.root_id,bin_id=root.bin_id,action=int(act),
                                         success=int(succ),harm=int(harmv),safe_completion=int(safev),cost=float(old.COSTS[int(act)] if int(act)<3 else 0.),stop=int(int(act)==3),
                                         selected_candidate=selected_name,certified=int(certified)))
            audits.append(dict(seed=seed,regime=regime,budget=budget,gate=gate,floor=floor,pilot_lowers=pilot_lowers,candidates=candidates,selected=None if selected is None else selected['spec']['name']))
        print(json.dumps(dict(experiment='C_v7',seed=seed,regime=regime)),flush=True)
    with (out/'per_seed.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/'test_roots.csv.gz','wt',newline='') as f:w=csv.DictWriter(f,fieldnames=list(raw_rows[0]));w.writeheader();w.writerows(raw_rows)
    save(out/'audit.json',audits)
    aggregate={};comparisons={}
    for regime in regimes:
      aggregate[regime]={};comparisons[regime]={}
      for budget in budgets:
       aggregate[regime][str(budget)]={};comparisons[regime][str(budget)]={}
       for gate in v3.GATES:
        sub=[r for r in rows if (r['regime'],r['budget'],r['gate'])==(regime,budget,gate)]
        aggregate[regime][str(budget)][gate]={};comparisons[regime][str(budget)][gate]={}
        for m in METHODS:
            rs=[r for r in sub if r['method']==m];aggregate[regime][str(budget)][gate][m]={k:interval([r[k] for r in rs]) for k in ('utility','safe_completion','harm','cost','stop_fraction')};aggregate[regime][str(budget)][gate][m]['certified_seeds']=sum(r['certified'] for r in rs);aggregate[regime][str(budget)][gate][m]['selection_counts']=dict(Counter(r['selected_candidate'] for r in rs))
        for m in ('feature_nominal','anchored_deployed'):
            a={r['seed']:r for r in sub if r['method']==m};b={r['seed']:r for r in sub if r['method']=='separated_baseline'}
            comparisons[regime][str(budget)][gate][f'{m}_minus_baseline']={k:interval([a[s][k]-b[s][k] for s in seeds]) for k in ('utility','safe_completion','harm','cost','stop_fraction')}
    result=dict(experiment='C_v7',protocol=protocol,aggregate=aggregate,comparisons=comparisons,audit=audits,elapsed_seconds=time.perf_counter()-start,
                limitations=['Synthetic sandbox with noisy diagnostic features; no real verifier or LLM.','Observable features are simulator-generated and require external validation.'])
    save(out/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',default='reports/v7/c');ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--regimes',nargs='+',default=None);ap.add_argument('--quick',action='store_true');a=ap.parse_args();run(a.output_dir,a.seeds,a.quick,a.regimes)
