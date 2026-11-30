"""PHT v7: engine-selective efficiency gating.

CPU postprediction pilot.  A constant safety path is retained as reference and
a centered-MSE path is used only for engines predicted to gain waste without
creating a new unsafe alarm outcome.  Gate thresholds are frozen before exact
engine-level risk calibration.  This is not the original PHT-LSTM.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,math,time
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor,HistGradientBoostingRegressor as HGBR
from threadpoolctl import threadpool_limits

from . import pht_alarm as v1
from . import pht_alarm_v2 as v2
from . import pht_alarm_v3 as v3
from . import pht_alarm_v4 as v4
from . import pht_alarm_v5 as v5

SEEDS=(947,953,967,971,977)
METHODS=("constant","global_head","selective_gate","best_certified")


def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(plain(value),indent=2,allow_nan=False)+"\n")

def interval(values):
    a=np.asarray(values,float);sd=float(a.std(ddof=1)) if len(a)>1 else 0.
    half=float(student_t.ppf(.975,len(a)-1)*sd/math.sqrt(len(a))) if len(a)>1 else 0.
    return dict(mean=float(a.mean()),seed_sd=sd,seed_t_ci95=[float(a.mean()-half),float(a.mean()+half)])


def engine_features(engine,prediction,h):
    n=max(6,min(len(prediction),max(8,int(.35*len(prediction)))))
    f=np.asarray(prediction[:n],float);x=np.asarray(engine.x[:n],float)
    w=min(5,n)
    slope=(f[-1]-f[-w])/max(1,w-1)
    curvature=(f[-1]-2*f[-max(2,w//2)]+f[-w])/max(1,w-1)
    feats=[f[-1]/max(h,1),slope/max(h,1),curvature/max(h,1),float(np.std(f)/max(h,1)),float(np.min(f)/max(h,1)),float(n/len(prediction))]
    # Prefix-only sensor/condition summaries.
    for j in range(min(6,x.shape[1])):
        feats.extend([float(np.mean(x[:,j])),float(np.std(x[:,j])),float(x[-1,j])])
    return np.asarray(feats,float)


def fit_gate(features,new_unsafe,waste_diff):
    X=np.asarray(features,float);y=np.asarray(new_unsafe,int);d=np.asarray(waste_diff,float)
    if len(np.unique(y))<2:clf=None;constant=float(y[0])
    else:
        clf=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=9,learning_rate=.08,l2_regularization=2.,random_state=23).fit(X,y);constant=None
    reg=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=9,learning_rate=.08,l2_regularization=2.,random_state=29).fit(X,d)
    return dict(classifier=clf,class_constant=constant,regressor=reg,positive_rate=float(y.mean()))


def gate_scores(model,X):
    X=np.asarray(X,float)
    risk=np.full(len(X),model['class_constant']) if model['classifier'] is None else model['classifier'].predict_proba(X)[:,1]
    gain=model['regressor'].predict(X)
    return np.clip(risk,0,1),gain


def candidate_specs():
    specs=[dict(name='constant',threshold=-1.),dict(name='global_head',threshold=2.)]
    for threshold in (.03,.06,.10,.18,.30):specs.append(dict(name=f'gate_{threshold:.2f}',threshold=threshold))
    return specs


def selected_shapes(spec,features,constant_shapes,head_shapes,gate):
    if spec['name']=='constant':use=np.zeros(len(features),bool);risk=np.ones(len(features));gain=np.zeros(len(features))
    elif spec['name']=='global_head':use=np.ones(len(features),bool);risk=np.zeros(len(features));gain=np.zeros(len(features))
    else:
        risk,gain=gate_scores(gate,features);use=(risk<=spec['threshold'])&(gain<0)
    shapes=[head_shapes[i] if use[i] else constant_shapes[i] for i in range(len(use))]
    return shapes,use,risk,gain


def evaluate_engines(engines,predictions,shapes,margin,h,delay,blackout):
    out=[]
    for e,f,g in zip(engines,predictions,shapes):
        q=v3.alarm_prediction(f,g,margin);out.append(v3.exact_outcome(q,e.failure,h,delay,blackout))
    return out


def run_one(groups,seed,dataset,output,quick=False):
    public=dataset!='synthetic';h,delay,blackout=(20. if public else 9.),5,4;epsilon=.1 if public else .05
    x=np.concatenate([e.x[::3] for e in groups['base']]);y=np.concatenate([e.y[::3] for e in groups['base']])
    base=HGBR(max_iter=70,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1.,random_state=seed).fit(x,y)
    pred={s:[base.predict(e.x) for e in es] for s,es in groups.items()}
    margin=max(v2.required_margin(f,h,delay,blackout) for f in pred['margin'])
    shape_models=v3.fit_shapes(groups,pred,margin)
    comp={s:[v3.shape_components(e,f,shape_models,h) for e,f in zip(es,pred[s])] for s,es in groups.items()}
    ages=[e.x[:,-1] for e in groups['endpoint']];age_mean=float(v4.engine_mean(ages));age_scale=max(float(np.sqrt(v4.engine_mean([(a-age_mean)**2 for a in ages]))),1e-8)
    bases={s:[v4.basis_features(e,f,c,h,age_mean,age_scale) for e,f,c in zip(es,pred[s],comp[s])] for s,es in groups.items()}
    bound=2*h;theta_mse,mse_fit=v4.fit_centered_mse(bases['endpoint'],groups['endpoint'],pred['endpoint'],bound)
    constant={s:[np.full(len(f),margin) for f in pred[s]] for s in groups}
    head={}
    for s in groups:
        values,_=v4.centered_values(bases[s],theta_mse,bound,bases['endpoint']);head[s]=[margin+r for r in values]
    # Training-only heuristic margins for gate labels.
    s_const=float(np.nextafter(max(v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred['head'],constant['head'])),np.inf))
    s_head=float(np.nextafter(max(v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred['head'],head['head'])),np.inf))
    idx=np.arange(len(groups['cost']));rng=np.random.default_rng(np.random.SeedSequence([seed,7701]));idx=rng.permutation(idx);cut=max(2,len(idx)//2);itr,idev=idx[:cut],idx[cut:]
    features=[engine_features(e,f,h) for e,f in zip(groups['cost'],pred['cost'])]
    oc=evaluate_engines(groups['cost'],pred['cost'],constant['cost'],s_const,h,delay,blackout)
    oh=evaluate_engines(groups['cost'],pred['cost'],head['cost'],s_head,h,delay,blackout)
    gate=fit_gate([features[i] for i in itr],[int(oc[i]['unsafe']==0 and oh[i]['unsafe']==1) for i in itr],[oh[i]['waste']-oc[i]['waste'] for i in itr])
    specs=candidate_specs();delta=.05/len(specs);candidate_records=[]
    for spec in specs:
        calfeat=[engine_features(e,f,h) for e,f in zip(groups['cal'],pred['cal'])]
        calshape,use,rs,gn=selected_shapes(spec,calfeat,constant['cal'],head['cal'],gate)
        scores=np.array([v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred['cal'],calshape)])
        cert=v3.calibrate_shift(scores,len(groups['test']),epsilon,delta,public)
        devfeat=[features[i] for i in idev];devc=[constant['cost'][i] for i in idev];devh=[head['cost'][i] for i in idev]
        devshape,duse,_,_=selected_shapes(spec,devfeat,devc,devh,gate)
        deveng=[groups['cost'][i] for i in idev];devpred=[pred['cost'][i] for i in idev]
        devo=evaluate_engines(deveng,devpred,devshape,cert['safety_margin'],h,delay,blackout) if cert['certified'] else []
        candidate_records.append(dict(spec=spec,certification=cert,dev_waste=float(np.mean([o['waste'] for o in devo])) if devo else float('inf'),dev_risk=float(np.mean([o['unsafe'] for o in devo])) if devo else 1.,dev_head_rate=float(duse.mean()) if len(duse) else 0.))
    # Method-specific records.
    byname={r['spec']['name']:r for r in candidate_records}
    constant_rec=byname['constant'];head_rec=byname['global_head'];gate_good=[r for r in candidate_records if r['spec']['name'].startswith('gate_') and r['certification']['certified']]
    gate_rec=min(gate_good,key=lambda r:(r['dev_waste'],r['dev_risk'],r['spec']['threshold'])) if gate_good else constant_rec
    all_good=[r for r in candidate_records if r['certification']['certified']];best=min(all_good,key=lambda r:(r['dev_waste'],r['dev_risk'],r['spec']['name'])) if all_good else constant_rec
    chosen={'constant':constant_rec,'global_head':head_rec,'selective_gate':gate_rec,'best_certified':best}
    rows=[];results=[]
    for method,rec in chosen.items():
        feat=[engine_features(e,f,h) for e,f in zip(groups['test'],pred['test'])]
        shp,use,rs,gn=selected_shapes(rec['spec'],feat,constant['test'],head['test'],gate)
        out=evaluate_engines(groups['test'],pred['test'],shp,rec['certification']['safety_margin'],h,delay,blackout)
        results.append(dict(method=method,selected_spec=rec['spec'],certification=rec['certification'],risk=float(np.mean([o['unsafe'] for o in out])),waste=float(np.mean([o['waste'] for o in out])),mean_blackout_failure=float(np.mean([o['mean_blackout_failure'] for o in out])),head_rate=float(use.mean())))
        for e,o,u,rp,gp in zip(groups['test'],out,use,rs,gn):rows.append(dict(seed=seed,dataset=dataset,method=method,root_id=e.root,selected_spec=rec['spec']['name'],unsafe=o['unsafe'],waste=o['waste'],mean_blackout_failure=o['mean_blackout_failure'],used_head=int(u),predicted_new_unsafe=rp,predicted_waste_difference=gp))
    detail=dict(seed=seed,dataset=dataset,results=results,theta_mse=theta_mse.tolist(),mse_fit=mse_fit,gate_positive_rate=gate['positive_rate'],train_shift_constant=s_const,train_shift_head=s_head,candidates=candidate_records)
    save(output/'results'/f'run_{dataset}_{seed}.json',detail);return detail,rows


def run(project_root,output,seeds=SEEDS,datasets=('synthetic','FD002','FD004'),quick=False):
    project_root=Path(project_root);output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    (output/'results').mkdir(parents=True,exist_ok=True)
    protocol=dict(experiment='PHT_v7',seeds=list(seeds),datasets=list(datasets),methods=list(METHODS),gate='engine-prefix classifier for new unsafe plus waste regressor',
                  final_risk_calibration='exact engine-level required shift for every frozen gate threshold',original_pht_lstm_reproduction=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(output/'protocol.json',protocol);details=[];allrows=[];rows=[];start=time.perf_counter()
    sizes=dict(base=80 if quick else 150,margin=60 if quick else 120,endpoint=40 if quick else 70,head=40 if quick else 75,cal=160 if quick else 400,cost=120 if quick else 400,test=250 if quick else 1000)
    with threadpool_limits(limits=1):
      for seed in seeds:
       for dataset in datasets:
        groups=v1.synthetic_fleet(seed,sizes) if dataset=='synthetic' else v5.public_groups(project_root/'baseline_v2'/'data',dataset,seed)
        d,r=run_one(groups,seed,dataset,output,quick);details.append(d);allrows.extend(r)
        for x in d['results']:rows.append(dict(seed=seed,dataset=dataset,method=x['method'],selected_spec=x['selected_spec']['name'],certified=x['certification']['certified'],risk=x['risk'],waste=x['waste'],mean_blackout_failure=x['mean_blackout_failure'],head_rate=x['head_rate']))
        print(json.dumps(dict(experiment='PHT_v7',seed=seed,dataset=dataset,selection={x['method']:x['selected_spec']['name'] for x in d['results']})),flush=True)
    with gzip.open(output/'roots.csv.gz','wt',newline='') as f:w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    with (output/'per_seed.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={}
    for dataset in datasets:
      summary[dataset]={}
      for m in METHODS:
        rs=[r for r in rows if r['dataset']==dataset and r['method']==m]
        summary[dataset][m]={k:interval([r[k] for r in rs]) for k in ('risk','waste','mean_blackout_failure','head_rate')};summary[dataset][m]['certified_seeds']=sum(r['certified'] for r in rs);summary[dataset][m]['selection_counts']={s:sum(r['selected_spec']==s for r in rs) for s in sorted(set(r['selected_spec'] for r in rs))}
    comparisons={}
    for dataset in datasets:
      comparisons[dataset]={}
      for m in ('global_head','selective_gate','best_certified'):
        a={r['seed']:r for r in rows if r['dataset']==dataset and r['method']==m};b={r['seed']:r for r in rows if r['dataset']==dataset and r['method']=='constant'}
        comparisons[dataset][f'{m}_minus_constant']={k:interval([a[s][k]-b[s][k] for s in seeds]) for k in ('risk','waste','mean_blackout_failure')}
    result=dict(experiment='PHT_v7',protocol=protocol,summary=summary,comparisons=comparisons,details=details,elapsed_seconds=time.perf_counter()-start,
                limitations=['HGBR postprediction pilot; not original PHT-LSTM.','Public engines are reused across seeds and are not a new external cohort.'])
    save(output/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',default='.');ap.add_argument('--output',default='reports/v7/pht');ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--datasets',nargs='+',default=['synthetic','FD002','FD004']);ap.add_argument('--quick',action='store_true');a=ap.parse_args();run(a.project_root,a.output,a.seeds,tuple(a.datasets),a.quick)
