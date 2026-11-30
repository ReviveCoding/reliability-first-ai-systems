"""PHT v6: separated-alarm placement and variance-sensitive cost selection.

CPU postprediction pilot.  It preserves the v4 exact blackout replay and risk
calibration, adds a three-parameter head trained to place two late separated
alarm opportunities, and compares four paired cost gates on the same frozen
certified challenger.  This is not a reproduction of the original PHT-LSTM.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,json,math,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

from . import pht_alarm as v1
from . import pht_alarm_v3 as v3
from . import pht_alarm_v4 as v4
from . import pht_alarm_v5 as v5

SEEDS=(907,911,919,929,937)
METHODS=("constant","v3_cost_prefix","centered_mse","centered_cost","pair_placement")
SELECTORS=("hoeffding","paired_t","paired_bootstrap","empirical_bernstein","joint_t")


def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [plain(v) for v in x]
    return x

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(plain(value),indent=2,allow_nan=False)+"\n")

def interval(values):
    a=np.asarray(values,float)
    sd=float(a.std(ddof=1)) if len(a)>1 else 0.0
    half=float(student_t.ppf(.975,len(a)-1)*sd/math.sqrt(len(a))) if len(a)>1 else 0.0
    return dict(mean=float(a.mean()),seed_sd=sd,seed_t_ci95=[float(a.mean()-half),float(a.mean()+half)])


def pair_targets(engines,predictions,margin,h,blackout,bound):
    targets=[];pairs=[]
    for e,f in zip(engines,predictions):
        n=max(1,e.failure-5)
        z=np.asarray(f[:n])-margin-h
        best=None
        for j in range(blackout,n):
            # Prefix-best predecessor for this j; direct loop is small and train-only.
            for i in range(0,j-blackout+1):
                req=max(0.,z[i]+.5)+max(0.,z[j]+.5)
                early=.08*((n-1-i)+(n-1-j))/max(1,n-1)
                score=req+early
                if best is None or score<best[0]: best=(score,i,j)
        t=np.zeros(len(f));
        if best is not None:
            _,i,j=best
            t[i]=min(bound/2,max(0.,z[i]+.75))
            t[j]=min(bound/2,max(0.,z[j]+.75))
            # Preserve a zero engine-mean residual so the final shift remains identifiable.
            t-=t.mean();pairs.append((int(i),int(j)))
        else:pairs.append(None)
        targets.append(t)
    return targets,pairs


def fit_pair_head(bases,engines,predictions,margin,h,blackout,bound):
    target,pairs=pair_targets(engines,predictions,margin,h,blackout,bound)
    def objective(theta):
        values,_=v4.centered_values(bases,theta,bound,bases)
        return float(np.mean([np.mean((a-b)**2) for a,b in zip(values,target)])/(bound*bound)+1e-4*np.dot(theta,theta))
    fit=minimize(objective,np.zeros(3),method="L-BFGS-B",bounds=[(-4,4)]*3,options=dict(maxiter=60,ftol=1e-10))
    return fit.x,dict(success=bool(fit.success),objective=float(fit.fun),nfev=int(fit.nfev),pairs=pairs,targets_positive=sum(int(np.any(t>0)) for t in target))


def hoeffding_upper(x,alpha):
    x=np.asarray(x,float);rad=math.sqrt(2*math.log(1/alpha)/len(x))
    return dict(mean=float(x.mean()),upper=float(min(1,x.mean()+rad)),radius=rad,n=len(x),assumption="bounded [-1,1]")

def t_upper(x,alpha):
    x=np.asarray(x,float);sd=float(x.std(ddof=1)) if len(x)>1 else 0.;rad=float(student_t.ppf(1-alpha,len(x)-1)*sd/math.sqrt(len(x))) if len(x)>1 else float('inf')
    return dict(mean=float(x.mean()),upper=float(x.mean()+rad),radius=rad,sd=sd,n=len(x),assumption="paired differences approximately normal")

def bootstrap_upper(x,alpha,seed,reps=3000):
    x=np.asarray(x,float);rng=np.random.default_rng(seed);n=len(x)
    means=np.empty(reps)
    for k in range(0,reps,200):
        m=min(200,reps-k);idx=rng.integers(0,n,(m,n));means[k:k+m]=x[idx].mean(1)
    return dict(mean=float(x.mean()),upper=float(np.quantile(means,1-alpha)),n=n,reps=reps,assumption="iid paired engines; percentile bootstrap")

def eb_upper(x,alpha):
    x=np.asarray(x,float);n=len(x);v=float(x.var(ddof=1)) if n>1 else 0.;rad=math.sqrt(2*v*math.log(3/alpha)/n)+3*2*math.log(3/alpha)/n
    return dict(mean=float(x.mean()),upper=float(min(1,x.mean()+rad)),radius=float(rad),variance=v,n=n,assumption="bounded paired difference in [-1,1]")


def choose_selector(rows,details,seed,dataset,selector,kappa=.002,risk_delta=.01):
    cost=[r for r in rows if r['split']=='cost'];by={m:{} for m in METHODS}
    for r in cost:by[r['method']][r['root_id']]=r
    ids=sorted(set.intersection(*(set(v) for v in by.values())))
    rng=np.random.default_rng(np.random.SeedSequence([seed,6601,len(ids)]));ids=np.array(ids,dtype=object)[rng.permutation(len(ids))]
    cut=len(ids)//2;screen,confirm=ids[:cut],ids[cut:]
    certified={r['method']:bool(r['calibration']['certified']) for r in details['results']}
    candidates=[m for m in METHODS if certified[m]]
    if 'constant' not in candidates:return dict(selected_method=None,reason='constant_not_certified')
    screen_mean={m:float(np.mean([by[m][i]['waste'] for i in screen])) for m in candidates}
    challenger=min(candidates,key=lambda m:(screen_mean[m],METHODS.index(m)))
    if challenger=='constant':return dict(selected_method='constant',reason='constant_best_on_screen',challenger=challenger,screen_means=screen_mean,screen_n=len(screen),confirm_n=len(confirm))
    dcost=np.array([by[challenger][i]['waste']-by['constant'][i]['waste'] for i in confirm])
    drisk=np.array([by[challenger][i]['unsafe']-by['constant'][i]['unsafe'] for i in confirm])
    alpha=.025 if dataset!='synthetic' else .05
    if selector=='hoeffding':bound=hoeffding_upper(dcost,alpha)
    elif selector=='paired_t':bound=t_upper(dcost,alpha)
    elif selector=='paired_bootstrap':bound=bootstrap_upper(dcost,alpha,seed+911)
    elif selector=='empirical_bernstein':bound=eb_upper(dcost,alpha)
    elif selector=='joint_t':bound=t_upper(dcost,alpha/2)
    else:raise ValueError(selector)
    risk_bound=t_upper(drisk,alpha/2) if selector=='joint_t' else None
    passed=bound['upper']<=-kappa and (risk_bound is None or risk_bound['upper']<=risk_delta)
    return dict(selected_method=challenger if passed else 'constant',reason=f'{selector}_pass' if passed else f'{selector}_insufficient',challenger=challenger,screen_means=screen_mean,cost_bound=bound,risk_difference_bound=risk_bound,screen_n=len(screen),confirm_n=len(confirm),kappa=kappa,risk_delta=risk_delta)


def run_one(groups,seed,dataset,output,protocol_sha):
    public=dataset!='synthetic';h,delay,blackout=(20. if public else 9.),5,4;epsilon=.1 if public else .05
    risk_delta=.05/(len(METHODS)*(2 if public else 1))
    x=np.concatenate([e.x[::3] for e in groups['base']]);y=np.concatenate([e.y[::3] for e in groups['base']])
    from sklearn.ensemble import HistGradientBoostingRegressor
    base=HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1.,random_state=seed).fit(x,y)
    pred={s:[base.predict(e.x) for e in es] for s,es in groups.items()}
    from . import pht_alarm_v2 as v2
    margin=max(v2.required_margin(f,h,delay,blackout) for f in pred['margin'])
    shape_models=v3.fit_shapes(groups,pred,margin)
    comp={s:[v3.shape_components(e,f,shape_models,h) for e,f in zip(es,pred[s])] for s,es in groups.items()}
    old_choice,old_search=v3.select_cost_shape(groups['head'],pred['head'],comp['head'],h,delay,blackout)
    ages=[e.x[:,-1] for e in groups['endpoint']];age_mean=float(v4.engine_mean(ages));age_scale=max(float(np.sqrt(v4.engine_mean([(a-age_mean)**2 for a in ages]))),1e-8)
    bases={s:[v4.basis_features(e,f,c,h,age_mean,age_scale) for e,f,c in zip(es,pred[s],comp[s])] for s,es in groups.items()}
    bound=2*h;theta_mse,mse_fit=v4.fit_centered_mse(bases['endpoint'],groups['endpoint'],pred['endpoint'],bound)
    theta_cost,cost_search=v4.optimize_centered(theta_mse,bases['head'],bases['endpoint'],groups['head'],pred['head'],bound,margin,h,delay,blackout,seed)
    theta_pair,pair_fit=fit_pair_head(bases['endpoint'],groups['endpoint'],pred['endpoint'],margin,h,blackout,bound)
    shapes={m:{} for m in METHODS}
    for s in groups:
        shapes['constant'][s]=[np.full(len(f),margin) for f in pred[s]]
        shapes['v3_cost_prefix'][s]=[v3.make_shape(c,old_choice) for c in comp[s]]
        for m,t in (("centered_mse",theta_mse),("centered_cost",theta_cost),("pair_placement",theta_pair)):
            values,_=v4.centered_values(bases[s],t,bound,bases['endpoint']);shapes[m][s]=[margin+r for r in values]
    calibrations={};results=[];rows=[];records={}
    for m in METHODS:
        scores=np.array([v3.required_shift(f,g,h,delay,blackout) for f,g in zip(pred['cal'],shapes[m]['cal'])])
        calibrations[m]=v3.calibrate_shift(scores,len(groups['test']),epsilon,risk_delta,public)
    for split in ('cost','test'):
      for m in METHODS:
        cal=calibrations[m];out=[]
        for e,f,g in zip(groups[split],pred[split],shapes[m][split]):
            q=v3.alarm_prediction(f,g,cal['safety_margin']);o=v3.exact_outcome(q,e.failure,h,delay,blackout);out.append(o)
            rows.append(dict(seed=seed,dataset=dataset,split=split,root_id=e.root,method=m,certified=cal['certified'],safety_margin=cal['safety_margin'],**o))
        records[(split,m)]=out
    for m in METHODS:
        out=records[('test',m)];results.append(dict(method=m,test_n=len(out),test_failures=sum(o['unsafe'] for o in out),calibration=calibrations[m],risk=float(np.mean([o['unsafe'] for o in out])),waste=float(np.mean([o['waste'] for o in out])),mean_blackout_failure=float(np.mean([o['mean_blackout_failure'] for o in out]))))
    detail=dict(seed=seed,dataset=dataset,results=results,parameters=dict(h=h,delay=delay,blackout=blackout,margin=margin,theta_mse=theta_mse.tolist(),theta_cost=theta_cost.tolist(),theta_pair=theta_pair.tolist()),pair_fit=pair_fit,mse_fit=mse_fit,cost_search=cost_search,old_search=old_search)
    save(output/'results'/f'run_{dataset}_{seed}.json',detail)
    return detail,rows


def run(project_root,output,seeds=SEEDS,datasets=('synthetic','FD002','FD004'),quick=False):
    project_root=Path(project_root);output=Path(output)
    if output.exists() and any(output.iterdir()):raise FileExistsError(output)
    (output/'results').mkdir(parents=True,exist_ok=True)
    protocol=dict(experiment='PHT_v6',seeds=list(seeds),datasets=list(datasets),methods=list(METHODS),selectors=list(SELECTORS),original_pht_lstm_reproduction=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(output/'protocol.json',protocol);ph=hashlib.sha256((output/'protocol.json').read_bytes()).hexdigest()
    sizes=dict(base=150,margin=120,endpoint=70,head=75,cal=400,cost=400,test=1000)
    details=[];allrows=[];deploy=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
       for dataset in datasets:
        groups=v1.synthetic_fleet(seed,sizes) if dataset=='synthetic' else v5.public_groups(project_root/'baseline_v2'/'data',dataset,seed)
        d,rows=run_one(groups,seed,dataset,output,ph);details.append(d);allrows.extend(rows)
        for selector in SELECTORS:
            sel=choose_selector(rows,d,seed,dataset,selector);method=sel.get('selected_method') or 'constant'
            test=[r for r in rows if r['split']=='test' and r['method']==method]
            deploy.append(dict(seed=seed,dataset=dataset,selector=selector,selected_method=method,risk=float(np.mean([r['unsafe'] for r in test])),waste=float(np.mean([r['waste'] for r in test])),mean_blackout_failure=float(np.mean([r['mean_blackout_failure'] for r in test])),selection=sel))
        print(json.dumps(dict(experiment='PHT_v6',seed=seed,dataset=dataset,selections={s:deploy[-len(SELECTORS)+i]['selected_method'] for i,s in enumerate(SELECTORS)})),flush=True)
    with gzip.open(output/'roots.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
    with (output/'deployment_per_seed.csv').open('w',newline='') as f:
        flat=[{k:v for k,v in r.items() if k!='selection'} for r in deploy];w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    summary={}
    for dataset in datasets:
        summary[dataset]={}
        for sel in SELECTORS:
            rs=[r for r in deploy if r['dataset']==dataset and r['selector']==sel]
            summary[dataset][sel]=dict(selection_counts={m:sum(r['selected_method']==m for r in rs) for m in METHODS},risk=interval([r['risk'] for r in rs]),waste=interval([r['waste'] for r in rs]),mean_blackout_failure=interval([r['mean_blackout_failure'] for r in rs]))
    result=dict(experiment='PHT_v6',protocol=protocol,summary=summary,details=details,elapsed_seconds=time.perf_counter()-start,limitations=['HGBR postprediction pilot; not original PHT-LSTM.','Public engines are reused across seeds and are not a new external cohort.'])
    save(output/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--project-root',default='.');ap.add_argument('--output',default='reports/v6/pht');ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--datasets',nargs='+',default=['synthetic','FD002','FD004']);ap.add_argument('--quick',action='store_true')
    a=ap.parse_args();run(a.project_root,a.output,a.seeds,tuple(a.datasets),a.quick)
