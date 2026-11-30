"""ABC v6: minimal reliable per-edge box correction.

Synthetic fixed-correspondence geometry only.  Each object has four independent
edge interpolation coordinates between a conservative outer box and a baseline
inner box.  A finite geometry teacher finds a minimum-excess box satisfying
region recall >= .90; linear scalar/per-edge models are compared after an
independent monotone risk calibration over a shared outer-to-prediction path.
"""
from __future__ import annotations

import argparse,csv,gzip,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
from scipy.stats import beta,binom,t as student_t
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

SEEDS=(907,911,919,929,937)
METHODS=("scalar_direct","per_edge_direct","minimal_reliable","minimal_reliable_highcap")
RHO=.90;RHO_TEACH=.95;EPS=.10;ALPHA=.05


def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(plain(value),indent=2,allow_nan=False)+"\n")


def generate(n,seed,split):
    tag=int(hashlib.sha256(split.encode()).hexdigest()[:8],16);rng=np.random.default_rng(np.random.SeedSequence([seed,tag,7711]))
    k=3;centers=np.broadcast_to(np.array([[.18,.25],[.50,.67],[.82,.25]]),(n,k,2)).copy()+rng.normal(0,.004,(n,k,2))
    scale=rng.uniform(.85,1.15,(n,k));aspect=rng.uniform(.75,1.30,(n,k));unc=rng.uniform(0,1,(n,k));conf=np.clip(.92-.35*unc+rng.normal(0,.04,(n,k)),.05,.99)
    gt_w=.145*scale*aspect;gt_h=.145*scale/aspect
    gt_center=centers+rng.normal(0,.004+.006*unc[...,None],(n,k,2))
    gt=np.stack((gt_center[...,0]-gt_w/2,gt_center[...,1]-gt_h/2,gt_center[...,0]+gt_w/2,gt_center[...,1]+gt_h/2),axis=-1)
    # Baseline is biased and asymmetric.  Outer is candidate-supported and usually conservative.
    bias=rng.normal(0,.014+.010*unc[...,None],(n,k,4))
    baseline=gt.copy();baseline[...,:2]+=np.maximum(bias[...,:2],-.02);baseline[...,2:]+=np.minimum(bias[...,2:],.02)
    # Guarantee valid baseline dimensions.
    baseline[...,2]=np.maximum(baseline[...,2],baseline[...,0]+.025);baseline[...,3]=np.maximum(baseline[...,3],baseline[...,1]+.025)
    margins=np.stack((rng.uniform(.008,.028,(n,k))*(1+.5*unc),rng.uniform(.008,.028,(n,k))*(1+.5*unc),rng.uniform(.008,.028,(n,k))*(1+.5*unc),rng.uniform(.008,.028,(n,k))*(1+.5*unc)),axis=-1)
    # Candidate evidence usually encloses the visible GT while the baseline can be biased.
    outer=baseline.copy();outer[...,0]=np.minimum(baseline[...,0],gt[...,0])-margins[...,0];outer[...,1]=np.minimum(baseline[...,1],gt[...,1])-margins[...,1];outer[...,2]=np.maximum(baseline[...,2],gt[...,2])+margins[...,2];outer[...,3]=np.maximum(baseline[...,3],gt[...,3])+margins[...,3]
    outer=np.clip(outer,0,1);baseline=np.clip(baseline,0,1);gt=np.clip(gt,0,1)
    # Some deliberately infeasible objects exceed the supplied outer evidence.
    infeasible=rng.random((n,k))<.005
    gt[infeasible,0]-=.035;gt[infeasible,1]-=.025;gt[infeasible,2]+=.035;gt[infeasible,3]+=.025;gt=np.clip(gt,0,1)
    edge_extent=np.abs(baseline-outer)
    pos=np.stack((centers[...,0]-.5,centers[...,1]-.5),axis=-1)
    x=np.concatenate((conf[...,None],unc[...,None],scale[...,None],aspect[...,None],pos,edge_extent,edge_extent**2),axis=-1)
    ids=np.array([f"{split}:{seed}:{i}" for i in range(n)])
    return dict(x=x,outer=outer,inner=baseline,gt=gt,root_id=ids,infeasible=infeasible)


def boxes(data,u):
    return data['outer']+u*(data['inner']-data['outer'])

def metrics(box,gt):
    wh=np.maximum(0,np.minimum(box[...,2:],gt[...,2:])-np.maximum(box[...,:2],gt[...,:2]));tp=wh[...,0]*wh[...,1]
    area=np.maximum(0,box[...,2]-box[...,0])*np.maximum(0,box[...,3]-box[...,1]);ga=np.maximum(1e-12,(gt[...,2]-gt[...,0])*(gt[...,3]-gt[...,1]))
    rec=tp/ga;prec=tp/np.maximum(area,1e-12);f1=2*rec*prec/np.maximum(rec+prec,1e-12);ex=(area-tp)/ga
    return rec,prec,f1,ex


def candidate_values(outer,inner,gt):
    vals=[]
    for e in range(4):
        den=inner[e]-outer[e];align=0. if abs(den)<1e-12 else (gt[e]-outer[e])/den
        vals.append(np.unique(np.clip([0.,.35,.65,1.,align],0,1)))
    return vals


def teacher_targets(data, batch_size=256):
    n,k=data['gt'].shape[:2];m=n*k
    outer=data['outer'].reshape(m,4);inner=data['inner'].reshape(m,4);gt=data['gt'].reshape(m,4)
    den=inner-outer
    align=np.divide(gt-outer,den,out=np.zeros_like(gt),where=np.abs(den)>1e-12)
    align=np.clip(align,0,1)
    vals=np.stack((np.zeros_like(align),np.full_like(align,.35),np.full_like(align,.65),np.ones_like(align),align),axis=-1)
    combos=np.array(list(itertools.product(range(5),repeat=4)),dtype=int)
    target=np.zeros((m,4));feasible=np.zeros(m,bool)
    for st in range(0,m,batch_size):
        en=min(m,st+batch_size);vb=vals[st:en]
        u=np.stack([vb[:,e,combos[:,e]] for e in range(4)],axis=-1)
        box=outer[st:en,None,:]+u*(inner[st:en,None,:]-outer[st:en,None,:])
        rec,prec,f1,ex=metrics(box,gt[st:en,None,:])
        good=rec>=RHO_TEACH
        loss=ex+1e-4*np.sum((u-.5)**2,axis=-1)
        masked=np.where(good,loss,np.inf);idx=np.argmin(masked,axis=1)
        ok=np.isfinite(masked[np.arange(en-st),idx])
        target[st:en]=u[np.arange(en-st),idx];target[st:en][~ok]=0.;feasible[st:en]=ok
    return target.reshape(n,k,4),feasible.reshape(n,k),int(m*len(combos))


def fit_models(train,target):
    n,k,p=train['x'].shape;X=train['x'].reshape(n*k,p);Y=target.reshape(n*k,4)
    scaler=StandardScaler().fit(X);Xs=scaler.transform(X)
    scalar=Ridge(alpha=8.).fit(Xs,Y.mean(1))
    direct_target=np.clip((train['gt']-train['outer'])/np.where(np.abs(train['inner']-train['outer'])<1e-9,1,train['inner']-train['outer']),0,1).reshape(n*k,4)
    per=Ridge(alpha=8.).fit(Xs,direct_target)
    minimal=Ridge(alpha=8.).fit(Xs,Y)
    # Higher-capacity but still auditable quadratic expansion.
    Xh=np.c_[Xs,Xs**2];high=Ridge(alpha=16.).fit(Xh,Y)
    return dict(scaler=scaler,scalar=scalar,per=per,minimal=minimal,high=high)


def predict(data,models,method):
    n,k,p=data['x'].shape;Xs=models['scaler'].transform(data['x'].reshape(n*k,p))
    if method=='scalar_direct':u=np.repeat(models['scalar'].predict(Xs)[:,None],4,axis=1)
    elif method=='per_edge_direct':u=models['per'].predict(Xs)
    elif method=='minimal_reliable':u=models['minimal'].predict(Xs)
    elif method=='minimal_reliable_highcap':u=models['high'].predict(np.c_[Xs,Xs**2])
    else:raise ValueError(method)
    return np.clip(u.reshape(n,k,4),0,1)


def critical_lambda(data,u,iterations=36):
    lo=np.zeros(len(data['gt']));hi=np.ones(len(data['gt']))
    # If outer is already unsafe, retain zero critical value.
    r0=metrics(boxes(data,np.zeros_like(u)),data['gt'])[0].min(1);bad=r0<RHO
    for _ in range(iterations):
        mid=(lo+hi)/2;rec=metrics(boxes(data,mid[:,None,None]*u),data['gt'])[0].min(1);ok=rec>=RHO
        lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    lo[bad]=0.
    return lo


def calibrate(scores,alpha,n_test):
    n=len(scores);valid=[k for k in range(1,n+1) if binom.cdf(k-1,n,EPS)<=alpha]
    if not valid:return dict(certified=False,lambda_value=0.,reason='sample_count')
    k=max(valid);boundary=float(np.sort(scores)[k-1]);lam=float(np.nextafter(boundary,-np.inf))
    return dict(certified=True,lambda_value=max(0,min(1,lam)),order_k=k,alpha=alpha,calibration_failures=int(np.sum(scores<lam)),scope='iid_synthetic_image_population')


def evaluate(data,u,lam):
    rec,prec,f1,ex=metrics(boxes(data,lam*u),data['gt']);risk=(rec.min(1)<RHO).astype(float)
    return dict(risk=risk,recall=rec.mean(1),precision=prec.mean(1),f1=f1.mean(1),excess=ex.mean(1),min_recall=rec.min(1))


def interval(values):
    a=np.asarray(values,float)
    sd=float(a.std(ddof=1)) if len(a)>1 else 0.0
    half=float(student_t.ppf(.975,len(a)-1)*sd/math.sqrt(len(a))) if len(a)>1 else 0.0
    return dict(mean=float(a.mean()),seed_sd=sd,seed_t_ci95=[float(a.mean()-half),float(a.mean()+half)])


def run(root='.',seeds=SEEDS,quick=False):
    root=Path(root);out=root/'reports'/'v6'/'abc'
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    counts=dict(train=180 if quick else 800,cal=400 if quick else 2200,test=500 if quick else 3000)
    protocol=dict(experiment='ABC_v6',seeds=list(seeds),methods=list(METHODS),counts=counts,risk_limit=EPS,recall_threshold=RHO,teacher_recall_threshold=RHO_TEACH,geometry='synthetic fixed correspondence with four independent edge coordinates; no detector/NMS/classification',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/'protocol.json',protocol)
    rows=[];seed_records=[];start=time.perf_counter()
    with threadpool_limits(limits=1):
      for seed in seeds:
        train=generate(counts['train'],seed,'train');cal=generate(counts['cal'],seed,'cal');test=generate(counts['test'],seed,'test')
        target,feasible,queries=teacher_targets(train);models=fit_models(train,target)
        method_results={}
        for method in METHODS:
            uc=predict(cal,models,method);ut=predict(test,models,method);scores=critical_lambda(cal,uc)
            cert=calibrate(scores,ALPHA/len(METHODS),len(test));ev=evaluate(test,ut,cert['lambda_value'])
            rec=dict(seed=seed,method=method,certified=cert['certified'],lambda_value=cert['lambda_value'],risk=float(ev['risk'].mean()),recall=float(ev['recall'].mean()),precision=float(ev['precision'].mean()),f1=float(ev['f1'].mean()),excess=float(ev['excess'].mean()),teacher_feasible=float(feasible.mean()),teacher_queries=queries)
            rows.append(rec);method_results[method]=rec
            for i,rid in enumerate(test['root_id']):
                seed_records.append(dict(seed=seed,method=method,root_id=rid,lambda_value=cert['lambda_value'],risk=float(ev['risk'][i]),recall=float(ev['recall'][i]),precision=float(ev['precision'][i]),f1=float(ev['f1'][i]),excess=float(ev['excess'][i]),infeasible=int(np.any(test['infeasible'][i]))))
            save(out/f'calibration_{method}_{seed}.json',cert)
        print(json.dumps(dict(experiment='ABC_v6',seed=seed,lambda_values={m:method_results[m]['lambda_value'] for m in METHODS})),flush=True)
    with (out/'per_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with gzip.open(out/'test_roots.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(seed_records[0]));w.writeheader();w.writerows(seed_records)
    summary={m:{metric:interval([r[metric] for r in rows if r['method']==m]) for metric in ('risk','recall','precision','f1','excess','lambda_value')} for m in METHODS}
    comparisons={}
    for m in METHODS[1:]:
        comparisons[f'{m}_minus_scalar_direct']={metric:interval([next(r[metric] for r in rows if r['seed']==s and r['method']==m)-next(r[metric] for r in rows if r['seed']==s and r['method']=='scalar_direct') for s in seeds]) for metric in ('risk','recall','precision','f1','excess')}
    result=dict(experiment='ABC_v6',protocol=protocol,summary=summary,comparisons=comparisons,elapsed_seconds=time.perf_counter()-start,limitations=['Geometry-only synthetic experiment; no detector, class error, candidate miss, or NMS.','Teacher uses GT only during training; calibration/test do not alter predictions with GT.'])
    save(out/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--quick',action='store_true');a=ap.parse_args();run(a.root,a.seeds,a.quick)
