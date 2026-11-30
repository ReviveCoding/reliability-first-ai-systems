"""ABC v7: risk-calibrated scalar/per-edge routing.

Synthetic fixed-correspondence geometry only.  The detector/class/NMS stages are
not modeled.  Two frozen v6 heads (scalar and per-edge) are routed using only
inference-time features.  The full finite family of lambda/router thresholds is
jointly calibrated before test evaluation.
"""
from __future__ import annotations

import argparse, csv, gzip, hashlib, json, math, time
from pathlib import Path

import numpy as np
from scipy.stats import beta, t as student_t
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from . import box_correction_v6 as v6

SEEDS=(947,953,967,971,977)
METHODS=("scalar","per_edge","router_risk","router_dual")
RISK_LIMIT=.085
ALPHA=.05


def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [plain(v) for v in x]
    return x


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(plain(value),indent=2,allow_nan=False)+"\n")


def cp_upper(k,n,alpha):
    if n<=0:return 1.
    if k>=n:return 1.
    return float(beta.ppf(1-alpha,k+1,n-k))


def interval(values):
    a=np.asarray(values,float);sd=float(a.std(ddof=1)) if len(a)>1 else 0.
    half=float(student_t.ppf(.975,len(a)-1)*sd/math.sqrt(len(a))) if len(a)>1 else 0.
    return dict(mean=float(a.mean()),seed_sd=sd,seed_t_ci95=[float(a.mean()-half),float(a.mean()+half)])


def image_features(data,u_scalar,u_edge,lam_scalar,lam_edge):
    """Inference-only image features; never uses GT or infeasible labels."""
    x=np.asarray(data['x'],float)
    diff=np.asarray(u_edge-u_scalar,float)
    # Aggregate object-level detector and geometric features.
    feats=[x.mean(1),x.std(1),x.max(1),
           np.mean(np.abs(diff),axis=(1,2))[:,None],
           np.max(np.abs(diff),axis=(1,2))[:,None],
           np.std(u_edge,axis=(1,2))[:,None],
           np.std(diff,axis=(1,2))[:,None],
           np.full((len(x),1),float(lam_scalar)),
           np.full((len(x),1),float(lam_edge)),
           np.full((len(x),1),float(lam_edge-lam_scalar))]
    return np.concatenate(feats,axis=1)


def eval_two(data,u_scalar,u_edge,lam_scalar,lam_edge):
    es=v6.evaluate(data,u_scalar,lam_scalar);ee=v6.evaluate(data,u_edge,lam_edge)
    return es,ee


def fit_router(data,u_scalar,u_edge,lambda_pairs):
    xx=[];yy=[];gain=[]
    for lam_scalar,lam_edge in lambda_pairs:
        es,ee=eval_two(data,u_scalar,u_edge,lam_scalar,lam_edge)
        xx.append(image_features(data,u_scalar,u_edge,lam_scalar,lam_edge))
        yy.append(((ee['risk']>0)&(es['risk']==0)).astype(int))
        gain.append(ee['excess']-es['excess'])
    X=np.concatenate(xx);y=np.concatenate(yy);g=np.concatenate(gain)
    if len(np.unique(y))<2:
        clf=None;constant=float(y[0])
    else:
        clf=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,learning_rate=.06,l2_regularization=2.,random_state=17,class_weight='balanced')
        clf.fit(X,y);constant=None
    reg=HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,learning_rate=.06,l2_regularization=2.,random_state=19).fit(X,g)
    return dict(classifier=clf,class_constant=constant,gain=reg,positive_rate=float(y.mean()),n=len(y))


def router_scores(router,data,u_scalar,u_edge,lam_scalar,lam_edge):
    X=image_features(data,u_scalar,u_edge,lam_scalar,lam_edge)
    if router['classifier'] is None:risk=np.full(len(X),router['class_constant'])
    else:risk=router['classifier'].predict_proba(X)[:,1]
    gain=router['gain'].predict(X)
    return np.clip(risk,0,1),gain


def combine_eval_pair(data,u_scalar,u_edge,lam_scalar,lam_edge,use_edge):
    bs=v6.boxes(data,lam_scalar*u_scalar);be=v6.boxes(data,lam_edge*u_edge)
    box=np.where(use_edge[:,None,None],be,bs)
    rec,prec,f1,ex=v6.metrics(box,data['gt']);risk=(rec.min(1)<v6.RHO).astype(float)
    return dict(risk=risk,recall=rec.mean(1),precision=prec.mean(1),f1=f1.mean(1),excess=ex.mean(1),min_recall=rec.min(1))


def candidate_specs(lambda_scalar_grid,lambda_edge_grid,threshold_grid):
    specs=[]
    for ls in lambda_scalar_grid:specs.append(dict(method='scalar',lam_scalar=float(ls),lam_edge=float(ls),threshold=None))
    for le in lambda_edge_grid:specs.append(dict(method='per_edge',lam_scalar=float(le),lam_edge=float(le),threshold=None))
    for ls in lambda_scalar_grid:
      for le in lambda_edge_grid:
        for threshold in threshold_grid:
            specs.append(dict(method='router_risk',lam_scalar=float(ls),lam_edge=float(le),threshold=float(threshold)))
            specs.append(dict(method='router_dual',lam_scalar=float(ls),lam_edge=float(le),threshold=float(threshold)))
    return specs


def evaluate_spec(spec,data,u_scalar,u_edge,router):
    ls,le=spec['lam_scalar'],spec['lam_edge'];method=spec['method']
    if method=='scalar':use=np.zeros(len(data['gt']),bool);risk_score=np.ones(len(use));gain=np.zeros(len(use))
    elif method=='per_edge':use=np.ones(len(data['gt']),bool);risk_score=np.zeros(len(use));gain=np.zeros(len(use))
    else:
        risk_score,gain=router_scores(router,data,u_scalar,u_edge,ls,le)
        use=risk_score<=spec['threshold']
        if method=='router_dual':use &= gain<0
    ev=combine_eval_pair(data,u_scalar,u_edge,ls,le,use)
    return ev,use,risk_score,gain


def select_candidates(cal,u_scalar,u_edge,router,specs):
    """Vectorized finite-family calibration; each lambda/pair is evaluated once."""
    alpha=ALPHA/len(specs);records=[]
    scalar_cache={};edge_cache={};score_cache={}
    for spec in specs:
        ls,le=spec['lam_scalar'],spec['lam_edge']
        if ls not in scalar_cache:scalar_cache[ls]=v6.evaluate(cal,u_scalar,ls)
        if le not in edge_cache:edge_cache[le]=v6.evaluate(cal,u_edge,le)
        if spec['method'].startswith('router') and (ls,le) not in score_cache:
            score_cache[(ls,le)]=router_scores(router,cal,u_scalar,u_edge,ls,le)
    metrics=('risk','recall','precision','f1','excess','min_recall')
    for idx,spec in enumerate(specs):
        ls,le=spec['lam_scalar'],spec['lam_edge'];method=spec['method']
        es,ee=scalar_cache[ls],edge_cache[le]
        if method=='scalar':use=np.zeros(len(cal['gt']),bool);rs=np.ones(len(use));gain=np.zeros(len(use))
        elif method=='per_edge':use=np.ones(len(cal['gt']),bool);rs=np.zeros(len(use));gain=np.zeros(len(use))
        else:
            rs,gain=score_cache[(ls,le)];use=rs<=spec['threshold']
            if method=='router_dual':use &= gain<0
        ev={m:np.where(use,ee[m],es[m]) for m in metrics}
        k=int(ev['risk'].sum());upper=cp_upper(k,len(ev['risk']),alpha)
        records.append(dict(index=idx,**spec,n=len(ev['risk']),risk_count=k,risk=float(ev['risk'].mean()),risk_upper=upper,
                            excess=float(ev['excess'].mean()),f1=float(ev['f1'].mean()),recall=float(ev['recall'].mean()),
                            precision=float(ev['precision'].mean()),per_edge_rate=float(use.mean()),
                            risk_score_mean=float(rs.mean()),predicted_gain_mean=float(gain.mean()),passed=bool(upper<=RISK_LIMIT)))
    selected={}
    for method in METHODS:
        good=[r for r in records if r['method']==method and r['passed']]
        selected[method]=None if not good else min(good,key=lambda r:(r['excess'],-r['f1'],r['risk_upper'],r['index']))
    return selected,records,alpha


def run(root='.',seeds=SEEDS,quick=False):
    root=Path(root);out=root/'reports'/'v7'/'abc'
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    counts=dict(model_train=220 if quick else 900,router_train=300 if quick else 1600,cal=700 if quick else 3000,test=800 if quick else 4000)
    lambda_scalar_grid=np.linspace(.50,.70,4 if quick else 7)
    lambda_edge_grid=np.linspace(.68,.86,4 if quick else 7)
    threshold_grid=np.array([.02,.05,.10,.20,.35,.50,.70,.90]) if not quick else np.array([.05,.10,.30,.70])
    router_train_pairs=np.array([(ls,le) for ls in (.52,.60,.68) for le in (.72,.79,.86)])
    specs=candidate_specs(lambda_scalar_grid,lambda_edge_grid,threshold_grid)
    protocol=dict(experiment='ABC_v7',seeds=list(seeds),counts=counts,methods=list(METHODS),risk_limit=RISK_LIMIT,
        alpha=ALPHA,candidate_count=len(specs),lambda_scalar_grid=lambda_scalar_grid.tolist(),lambda_edge_grid=lambda_edge_grid.tolist(),threshold_grid=threshold_grid.tolist(),
        router_training_pairs=router_train_pairs.tolist(),router_features='inference-only detector/geometric aggregates and scalar/per-edge disagreement',
        geometry='synthetic fixed correspondence; no detector/class/NMS',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/'protocol.json',protocol)
    rows=[];raw=[];audits=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        train=v6.generate(counts['model_train'],seed,'v7-model-train')
        route_train=v6.generate(counts['router_train'],seed,'v7-router-train')
        cal=v6.generate(counts['cal'],seed,'v7-cal')
        test=v6.generate(counts['test'],seed,'v7-test')
        target,feasible,queries=v6.teacher_targets(train);models=v6.fit_models(train,target)
        us_route=v6.predict(route_train,models,'scalar_direct');ue_route=v6.predict(route_train,models,'per_edge_direct')
        router=fit_router(route_train,us_route,ue_route,router_train_pairs)
        us_cal=v6.predict(cal,models,'scalar_direct');ue_cal=v6.predict(cal,models,'per_edge_direct')
        selected,frontier,alpha=select_candidates(cal,us_cal,ue_cal,router,specs)
        us_test=v6.predict(test,models,'scalar_direct');ue_test=v6.predict(test,models,'per_edge_direct')
        seed_audit=dict(seed=seed,router_positive_rate=router['positive_rate'],router_training_n=router['n'],teacher_feasible=float(feasible.mean()),teacher_queries=queries,
                        selected=selected,calibration_alpha_per_candidate=alpha)
        audits.append(seed_audit);save(out/f'frontier_seed{seed}.json',frontier);save(out/f'selected_seed{seed}.json',seed_audit)
        root_eval={}
        for method in METHODS:
            sel=selected[method]
            if sel is None:
                # Explicit nondeployment record; do not silently borrow another method.
                rec=dict(seed=seed,method=method,certified=False,lambda_value=0.,threshold=None,risk=0.,recall=0.,precision=0.,f1=0.,excess=0.,per_edge_rate=0.)
                rows.append(rec);continue
            ev,use,rs,gain=evaluate_spec(sel,test,us_test,ue_test,router)
            rec=dict(seed=seed,method=method,certified=True,lambda_value=sel['lam_edge'] if method!='scalar' else sel['lam_scalar'],lambda_scalar=sel['lam_scalar'],lambda_edge=sel['lam_edge'],threshold=sel['threshold'],risk=float(ev['risk'].mean()),
                     recall=float(ev['recall'].mean()),precision=float(ev['precision'].mean()),f1=float(ev['f1'].mean()),excess=float(ev['excess'].mean()),
                     per_edge_rate=float(use.mean()),calibration_risk_upper=sel['risk_upper'])
            rows.append(rec);root_eval[method]=(ev,use,rs,gain)
            for i,rid in enumerate(test['root_id']):
                raw.append(dict(seed=seed,method=method,root_id=rid,lambda_value=sel['lam_edge'] if method!='scalar' else sel['lam_scalar'],lambda_scalar=sel['lam_scalar'],lambda_edge=sel['lam_edge'],threshold=sel['threshold'],risk=float(ev['risk'][i]),
                                recall=float(ev['recall'][i]),precision=float(ev['precision'][i]),f1=float(ev['f1'][i]),excess=float(ev['excess'][i]),
                                used_per_edge=int(use[i]),risk_score=float(rs[i]),predicted_gain=float(gain[i]),infeasible=int(np.any(test['infeasible'][i]))))
        # Oracle diagnostic at the selected scalar/per lambdas, never used for deployment.
        if selected['scalar'] is not None and selected['per_edge'] is not None:
            es=v6.evaluate(test,us_test,selected['scalar']['lam_scalar']);ee=v6.evaluate(test,ue_test,selected['per_edge']['lam_edge'])
            oracle_use=(ee['risk']<=es['risk'])&(ee['excess']<es['excess'])
            eo=np.where(oracle_use[:,None],np.column_stack((ee['risk'],ee['excess'])),np.column_stack((es['risk'],es['excess'])))
            seed_audit['oracle_safe_gain_rate']=float(oracle_use.mean());seed_audit['oracle_risk']=float(eo[:,0].mean());seed_audit['oracle_excess']=float(eo[:,1].mean())
        print(json.dumps(dict(experiment='ABC_v7',seed=seed,selected={m:(None if selected[m] is None else [selected[m]['lam_scalar'],selected[m]['lam_edge'],selected[m]['threshold']]) for m in METHODS})),flush=True)
    with (out/'per_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/'test_roots.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    summary={}
    for m in METHODS:
        rs=[r for r in rows if r['method']==m]
        summary[m]={metric:interval([r[metric] for r in rs]) for metric in ('risk','recall','precision','f1','excess','per_edge_rate','lambda_value')}
        summary[m]['certified_seeds']=sum(r['certified'] for r in rs)
    comparisons={}
    for m in ('per_edge','router_risk','router_dual'):
        comparisons[f'{m}_minus_scalar']={metric:interval([next(r[metric] for r in rows if r['seed']==s and r['method']==m)-next(r[metric] for r in rows if r['seed']==s and r['method']=='scalar') for s in seeds]) for metric in ('risk','recall','precision','f1','excess')}
    result=dict(experiment='ABC_v7',protocol=protocol,summary=summary,comparisons=comparisons,audit=audits,elapsed_seconds=time.perf_counter()-start,
                limitations=['Synthetic fixed-correspondence geometry; no detector, class error, candidate miss, or NMS.','Router labels use GT only in training; inference and calibration use observable features and realized risk.'])
    save(out/'summary.json',result);return result


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--quick',action='store_true');a=ap.parse_args();run(a.root,a.seeds,a.quick)
