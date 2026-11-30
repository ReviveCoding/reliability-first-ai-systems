"""ABC v3: shared monotone allocation paths and decision-aligned learning.

Synthetic fixed-correspondence geometry only. Calibration/test labels are never
model inputs. The continuous certificate is a high-probability IID risk bound,
not the expectation-only CRC guarantee. Every reported method is frozen before
test data are generated. The v1/v2 modules are imported without modification.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
from scipy.stats import binom, t as student_t

from . import box_correction as old
from . import box_correction_v2 as v2

SEEDS = [307, 331, 353, 379, 401]
GRID = v2.LAMBDA_GRID
TRAIN_LAMBDAS = (.55, .60, .625, .65)
FIXED_LAMBDAS = (.60, .625)
GRID_METHODS = ("uniform", "separate_checked", "shared_checked", "shared_joint",
                "shared_direct", "shared_highdim")
CONTINUOUS_METHODS = ("uniform", "shared_checked", "shared_joint",
                      "shared_direct", "shared_highdim")
METRICS = ("risk", "recall", "precision", "f1", "excess_area", "prediction_area")
COUNTS = dict(train=700, dev=400, calibration=3000, test=2000)
BETAS = (2., 6., 12.)


def features(data, highdim=False):
    x = data["x"]
    if not highdim:
        return x
    s, s2, unc, scale, aspect = np.moveaxis(x, -1, 0)
    extra = np.stack((s**3, unc**2, s*unc, s2*unc, s*scale, s*aspect,
                      unc*scale, unc*aspect, scale*aspect, scale**2,
                      aspect**2), axis=-1)
    return np.concatenate((x, extra), axis=-1)


def allocation(data, theta, highdim=False):
    if theta is None:
        return np.zeros_like(data["c"])
    x = features(data, highdim)
    return old.project(np.einsum("nkp,p->nk", x, np.asarray(theta)), data["c"])


def metrics_for_d(data, lam, d):
    m = old.rectangle_metrics(old.boxes_at(data["outer"], data["inner"], lam, d), data["gt"])
    return dict(risk=(m["recall"].min(axis=1) < .90).astype(float),
                recall=m["recall"].mean(axis=1), precision=m["precision"].mean(axis=1),
                f1=m["f1"].mean(axis=1), excess_area=m["excess"].mean(axis=1),
                prediction_area=m["area"].sum(axis=1),
                budget_error=np.abs(np.sum(data["c"]*d, axis=1)))


def evaluate(data, lam, theta, highdim=False):
    return metrics_for_d(data, lam, allocation(data, theta, highdim))


def box_at_u(data, u):
    return data["outer"]+u[..., None]*(data["inner"]-data["outer"])


def object_limits(data, iterations=55):
    """Largest safe interpolation coordinate, computed using training labels.

    -inf means outer is already unsafe. 1 means the inner endpoint is safe.
    For finite interior answers the stored lower bracket was evaluated safe.
    """
    shape = data["c"].shape
    lo, hi = np.zeros(shape), np.ones(shape)
    outer_safe = old.rectangle_metrics(data["outer"], data["gt"])["recall"] >= .9
    inner_safe = old.rectangle_metrics(data["inner"], data["gt"])["recall"] >= .9
    for _ in range(iterations):
        mid = (lo+hi)*.5
        safe = old.rectangle_metrics(box_at_u(data, mid), data["gt"])["recall"] >= .9
        lo, hi = np.where(safe, mid, lo), np.where(safe, hi, mid)
    return np.where(~outer_safe, -np.inf, np.where(inner_safe, 1., lo))


def critical_lambdas(data, d, iterations=55):
    """Safe lower bracket of each image's monotone failure threshold."""
    n = len(d)
    lo, hi = np.zeros(n), np.ones(n)
    outer_safe = old.rectangle_metrics(data["outer"], data["gt"])["recall"].min(axis=1) >= .9
    inner_safe = old.rectangle_metrics(data["inner"], data["gt"])["recall"].min(axis=1) >= .9
    for _ in range(iterations):
        mid = (lo+hi)*.5
        u = mid[:, None]+2*np.minimum(mid, 1-mid)[:, None]*d
        safe = old.rectangle_metrics(box_at_u(data, u), data["gt"])["recall"].min(axis=1) >= .9
        lo, hi = np.where(safe, mid, lo), np.where(safe, hi, mid)
    return np.where(~outer_safe, -np.inf, np.where(inner_safe, 1., lo))


def tolerance_order(n, epsilon, delta):
    if n < 1 or not 0 < epsilon < 1 or not 0 < delta < 1:
        raise ValueError("Invalid tolerance-order arguments")
    ks = np.arange(1, n+1)
    eligible = ks[binom.cdf(ks-1, n, epsilon) <= delta]
    return int(eligible[-1]) if len(eligible) else 0


def calibrate_continuous(data, d, epsilon, delta):
    n = len(d)
    k = tolerance_order(n, epsilon, delta)
    if not k:
        return dict(certified=False, lambda_value=0., reason="insufficient_samples", k=0,
                    calibration_n=n, alpha=delta, calibration_failures=int(metrics_for_d(data,0.,d)["risk"].sum()))
    scores = critical_lambdas(data, d)
    boundary = float(np.sort(scores)[k-1])
    if not np.isfinite(boundary) or boundary < 0:
        return dict(certified=False, lambda_value=0., reason="outer_endpoint_infeasible",
                    k=k, calibration_n=n, alpha=delta,
                    calibration_failures=int(metrics_for_d(data,0.,d)["risk"].sum()))
    lam = max(0., min(1., float(np.nextafter(boundary, -np.inf))))
    guard_steps = 0
    failures = int(metrics_for_d(data, lam, d)["risk"].sum())
    while failures >= k and lam > 0 and guard_steps < 128:
        lam = float(np.nextafter(lam, -np.inf)); guard_steps += 1
        failures = int(metrics_for_d(data, lam, d)["risk"].sum())
    certified = failures < k
    return dict(certified=bool(certified), lambda_value=lam,
                reason="iid_high_probability_tolerance" if certified else "float_guard_failed",
                k=k, calibration_n=n, alpha=delta, order_boundary=boundary,
                binomial_tail=float(binom.cdf(k-1,n,epsilon)), calibration_failures=failures,
                float_guard_steps=guard_steps)


def feasibility(data, lam, limits=None):
    """GT-informed free allocation diagnostic, never a deployed model."""
    r = object_limits(data) if limits is None else limits
    c = data["c"]
    alpha = 2*min(lam,1-lam)
    outer_ok = np.all(np.isfinite(r),axis=1)
    if alpha == 0:
        u = np.full_like(c,lam)
        ok = np.all(u <= r,axis=1)
        return dict(feasible=ok, outer_infeasible=~outer_ok, coordinate_infeasible=outer_ok & ~ok,
                    budget_infeasible=np.zeros(len(c),bool), witness=np.zeros_like(c))
    lower = lam-alpha*.45
    upper = np.minimum(lam+alpha*.45,r)
    coord_ok = outer_ok & np.all(upper >= lower,axis=1)
    budget_ok = np.sum(c*upper,axis=1) >= lam*c.sum(axis=1)
    ok = coord_ok & budget_ok
    capacity = np.maximum(upper-lower,0.)
    capacity = np.where(np.isfinite(capacity),capacity,0.)
    den = np.sum(c*capacity,axis=1)
    ratio = (lam-lower)*c.sum(axis=1)/np.maximum(den,1e-30)
    u = lower+np.minimum(ratio,1.)[:,None]*capacity
    d = (u-lam)/alpha
    d = np.where(ok[:,None],d,0.)
    return dict(feasible=ok, outer_infeasible=~outer_ok,
                coordinate_infeasible=outer_ok & ~coord_ok,
                budget_infeasible=coord_ok & ~budget_ok, witness=d)


def joint_cache(data, lam):
    """Exactly 25 bank evaluations plus one epsilon-good mean evaluation."""
    c = data["c"]
    original = old.teacher_candidates(c)
    candidates = [original[:,0]]+[original[:,j] for j in range(1,25,2)]
    for j in range(12):
        z = .4*np.cos(2*np.pi*j/12+np.arange(3)*2*np.pi/3)
        candidates.append(old.project(np.broadcast_to(z,c.shape),c))
    bank = np.stack(candidates,axis=1)
    losses = v2.objective(old.rectangle_metrics(
        old.boxes_at(data["outer"][:,None],data["inner"][:,None],lam,bank),data["gt"][:,None]))
    good = losses <= losses.min(axis=1,keepdims=True)+v2.TOLERANCE
    mean = np.sum(bank*good[...,None],axis=1)/good.sum(axis=1)[:,None]
    mean_loss = v2.evaluate_target_loss(data,lam,mean)
    best = losses.argmin(axis=1)
    target = np.where((mean_loss <= losses[np.arange(len(c)),best]+1e-12)[:,None],
                      mean,bank[np.arange(len(c)),best])
    return dict(checked=target,diagnostics=dict(geometry_queries_per_image=26,
        bank_size=25,checked_target_objective=float(np.minimum(mean_loss,losses.min(axis=1)).mean()),
        mean_target_objective=float(mean_loss.mean())))


def shared_fit(data, caches, epochs):
    # The mean target exactly minimizes the sum of the quadratic imitation
    # losses for a fixed shared prediction, so no target approximation is used.
    mean_target = np.mean([c["checked"] for c in caches],axis=0)
    return v2.fit_head(data,"checked_mean",dict(checked=mean_target),epochs=epochs)


def excess_and_derivative(data, u):
    b = box_at_u(data,u)
    delta = data["inner"]-data["outer"]
    g = data["gt"]
    wh = b[...,2:]-b[...,:2]
    wh_prime = delta[...,2:]-delta[...,:2]
    area_prime = wh_prime[...,0]*wh[...,1]+wh[...,0]*wh_prime[...,1]
    iw = np.maximum(0.,np.minimum(b[...,2:],g[...,2:])-np.maximum(b[...,:2],g[...,:2]))
    di = (delta[...,2:]*(b[...,2:] < g[...,2:])
          -delta[...,:2]*(b[...,:2] > g[...,:2]))*(iw > 0)
    intersection_prime = di[...,0]*iw[...,1]+iw[...,0]*di[...,1]
    ga = np.prod(g[...,2:]-g[...,:2],axis=-1)
    excess = (np.prod(wh,axis=-1)-np.prod(iw,axis=-1))/ga
    derivative = (area_prime-intersection_prime)/ga
    return excess,derivative


def decision_loss_gradient(data, d, r, beta, tau=.015):
    total_loss=0.; total_grad=np.zeros_like(d)
    n,k=d.shape
    possible=np.all(np.isfinite(r),axis=1)
    rr=np.where(np.isfinite(r),r,0.)
    for lam in TRAIN_LAMBDAS:
        alpha=2*min(lam,1-lam)
        u=lam+alpha*d
        excess,excess_grad=excess_and_derivative(data,u)
        margin=u-rr
        worst=margin.argmax(axis=1)
        v=margin[np.arange(n),worst]
        tail=tau*np.logaddexp(0.,v/tau)*possible
        sigmoid=np.exp(-np.logaddexp(0.,-v/tau))*possible
        grad=excess_grad/k/n
        grad[np.arange(n),worst] += beta*sigmoid/n
        total_grad += alpha*grad/len(TRAIN_LAMBDAS)
        total_loss += float((excess.mean()+beta*tail.mean())/len(TRAIN_LAMBDAS))
    return total_loss,total_grad


def fit_direct(data, initial, beta, epochs, highdim=False):
    x=features(data,highdim);c=data["c"]
    theta=np.zeros(x.shape[-1]);theta[:len(initial)]=initial
    moment=np.zeros_like(theta);variance=np.zeros_like(theta)
    limits=object_limits(data)
    history=[]
    for epoch in range(1,epochs+1):
        d=old.project(np.einsum("nkp,p->nk",x,theta),c)
        loss,grad_d=decision_loss_gradient(data,d,limits,beta)
        grad_z=old.projection_vjp(d,c,grad_d)
        gradient=np.einsum("nkp,nk->p",x,grad_z)+.0002*theta
        moment=.9*moment+.1*gradient;variance=.999*variance+.001*gradient**2
        theta-=.006*(moment/(1-.9**epoch))/(np.sqrt(variance/(1-.999**epoch))+1e-8)
        if epoch==1 or epoch%20==0 or epoch==epochs:
            history.append(dict(epoch=epoch,training_loss=loss))
    return theta,history


def development_score(data,theta,highdim=False):
    # A development-only operating point; this is not a certificate.
    d=allocation(data,theta,highdim)
    scores=critical_lambdas(data,d)
    order=max(0,int(np.floor(.08*len(scores)))-1)
    boundary=float(np.sort(scores)[order])
    lam=0. if not np.isfinite(boundary) else max(0.,float(np.nextafter(boundary,-np.inf)))
    result=metrics_for_d(data,lam,d)
    return dict(lambda_value=lam,excess=float(result["excess_area"].mean()),
                risk=float(result["risk"].mean()),objective=float(result["excess_area"].mean()))


def seed_interval(values):
    values=np.asarray(values,float);mean=float(values.mean())
    if len(values)<2:return dict(mean=mean,ci95=None,n=len(values))
    radius=float(student_t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
    return dict(mean=mean,ci95=[mean-radius,mean+radius],n=len(values),
                interpretation="exploratory paired-seed t interval, no multiplicity adjustment")


def run(root, seeds=None, quick=False):
    root=Path(root);out=root/'results';out.mkdir(exist_ok=True)
    protocols=root/'protocols';protocols.mkdir(exist_ok=True)
    seeds=list(SEEDS if seeds is None else seeds)
    counts=dict(train=120,dev=100,calibration=500,test=200) if quick else COUNTS.copy()
    epochs=15 if quick else 100
    direct_epochs=20 if quick else 120
    grid_units=1+(len(GRID)-1)*len(GRID_METHODS)
    family_units=grid_units+len(CONTINUOUS_METHODS)
    delta=.05/family_units
    protocol=dict(experiment="ABC_v3",seeds=seeds,counts=counts,quick=quick,
        grid=GRID,train_lambdas=TRAIN_LAMBDAS,fixed_lambdas=FIXED_LAMBDAS,
        grid_methods=GRID_METHODS,continuous_methods=CONTINUOUS_METHODS,
        risk_limit=.1,alpha=.05,grid_unique_policies=grid_units,
        continuous_certificate_units=len(CONTINUOUS_METHODS),total_family_units=family_units,
        alpha_per_unit=delta,imitation_epochs=epochs,direct_epochs=direct_epochs,
        beta_candidates=BETAS,direct_learning_rate=.006,tail_temperature=.015,
        development_rule="select smallest development excess at empirical 8% operating point; no certificate",
        geometry="fixed matched three-object nested rectangles; one allocation scalar per object",
        shared_monotonicity="lambda-independent d in [-.45,.45], du/dlambda >= .1",
        direct_objective="mean excess + beta*tau*softplus(max_i(u_i-r_i)/tau), averaged over train lambdas; skip unavoidable outer-infeasible tail only",
        gradient="analytic rectangle excess derivative and projection VJP; max-margin subgradient",
        fixed_lambda_scope="same coordinate budget; separate from calibrated operating point comparisons",
        certificate="IID high-probability population risk: simultaneous CP for grid, binomial tolerance order for frozen continuous paths",
        family_scope="one seed; all grid selections and five continuous heads jointly; no across-seed omnibus claim",
        test_access="test generated only after all weights, beta choices, and calibration selections frozen",
        higher_capacity="16 deterministic functions of same five observable features; no GT features",
        teacher_budget="each original or joint teacher uses exactly 26 geometry evaluations per image per lambda",
        original_data_use="new independent synthetic seeds; not original detector or real driving benchmark",
        stop_rule="one prespecified full run; no test-dependent retuning")
    encoded=json.dumps(protocol,sort_keys=True,indent=2).encode()+b'\n'
    protocol_hash=hashlib.sha256(encoded).hexdigest()
    (protocols/'box_v3_protocol.json').write_bytes(encoded)
    (out/'box_v3_protocol.json').write_bytes(encoded)
    started=time.perf_counter();all_seeds=[];frontier=[];raw=[]
    for seed in seeds:
        tick=time.perf_counter()
        data={split:v2.generate_images(n,seed*100+j,f'v3:s{seed}:{split}')
              for j,(split,n) in enumerate(counts.items()) if split!='test'}
        train=data['train'];dev=data['dev'];cal=data['calibration']
        caches={lam:v2.build_teacher_cache(train,lam) for lam in GRID if lam>0}
        separate={0.:np.zeros(5)}
        for lam in GRID:
            if lam>0:separate[lam]=v2.fit_head(train,'checked_mean',caches[lam],epochs)
        shared=shared_fit(train,[caches[x] for x in TRAIN_LAMBDAS],epochs)
        joints={lam:joint_cache(train,lam) for lam in TRAIN_LAMBDAS}
        joint=shared_fit(train,list(joints.values()),epochs)
        fitted={'uniform':None,'shared_checked':shared,'shared_joint':joint}
        tuning={}
        for method,highdim in [('shared_direct',False),('shared_highdim',True)]:
            rows=[]
            for beta in BETAS:
                theta,history=fit_direct(train,shared,beta,direct_epochs,highdim)
                score=development_score(dev,theta,highdim)
                rows.append(dict(beta=beta,theta=theta.tolist(),history=history,development=score))
            selected=min(rows,key=lambda x:(x['development']['objective'],x['beta']))
            fitted[method]=np.array(selected['theta'])
            tuning[method]=dict(candidates=rows,selected_beta=selected['beta'])
        candidates={m:[] for m in GRID_METHODS}
        for method in GRID_METHODS:
            for lam in GRID:
                theta=separate[lam] if method=='separate_checked' else fitted[method]
                highdim=method=='shared_highdim'
                cm=evaluate(cal,lam,theta,highdim);dm=evaluate(dev,lam,theta,highdim)
                failures=int(cm['risk'].sum());upper=old.cp_upper(failures,len(cal['c']),delta)
                row=dict(lambda_value=lam,calibration_failures=failures,
                    calibration_risk_upper=upper,certified=bool(upper<=.1),
                    development_excess=float(dm['excess_area'].mean()),
                    development_risk=float(dm['risk'].mean()),alpha=delta)
                candidates[method].append(row);frontier.append(dict(seed=seed,method=method,**row))
        selected={};parameter_map={}
        for method in GRID_METHODS:
            eligible=[r for r in candidates[method] if r['certified']]
            row=min(eligible,key=lambda r:(r['development_excess'],r['lambda_value'])) if eligible else candidates[method][0]
            selected['grid/'+method]=dict(row,reason='grid_pass' if eligible else 'uncertified_diagnostic_only')
        for method in CONTINUOUS_METHODS:
            d=allocation(cal,fitted[method],method=='shared_highdim')
            selected['continuous/'+method]=calibrate_continuous(cal,d,.1,delta)
        for lam in FIXED_LAMBDAS:
            for method in GRID_METHODS:
                candidate=next(r for r in candidates[method] if r['lambda_value']==lam)
                selected[f'fixed_{lam}/{method}']=dict(candidate,reason='prespecified_fixed_lambda_diagnostic')
        for key,choice in selected.items():
            method=key.split('/')[1]
            theta=separate[choice['lambda_value']] if method=='separate_checked' else fitted[method]
            parameter_map[key]=None if theta is None else theta.tolist()
        frozen=dict(seed=seed,protocol_sha256=protocol_hash,selected=selected,
            parameters=parameter_map,separate_heads={str(k):v.tolist() for k,v in separate.items()},
            tuning=tuning,teacher_stats={str(k):v['diagnostics'] for k,v in caches.items()},
            joint_teacher_stats={str(k):v['diagnostics'] for k,v in joints.items()})
        frozen_bytes=json.dumps(frozen,sort_keys=True,indent=2).encode()+b'\n'
        frozen_hash=hashlib.sha256(frozen_bytes).hexdigest()
        (out/f'box_v3_frozen_seed{seed}.json').write_bytes(frozen_bytes)
        # Test generation begins only here, after parameters and decisions exist on disk.
        test=v2.generate_images(counts['test'],seed*100+3,f'v3:s{seed}:test')
        splits=[set(d['root_id'].tolist()) for d in [*data.values(),test]]
        disjoint=all(not (splits[i]&splits[j]) for i in range(4) for j in range(i))
        test_limits=object_limits(test)
        oracle={}
        for lam in FIXED_LAMBDAS:
            f=feasibility(test,lam,test_limits)
            witness=metrics_for_d(test,lam,f['witness'])
            oracle[str(lam)]={k:int(v.sum()) for k,v in f.items() if k!='witness'}
            oracle[str(lam)]['strict_witness_failures']=int(np.sum(f['feasible']&(witness['risk']>0)))
            oracle[str(lam)]['witness_budget_max']=float(witness['budget_error'][f['feasible']].max(initial=0.))
        evaluations={}
        for key,choice in selected.items():
            scope,method=key.split('/')
            result=evaluate(test,choice['lambda_value'],parameter_map[key],method=='shared_highdim')
            report={metric:float(result[metric].mean()) for metric in result}
            report.update(n=len(test['c']),failures=int(result['risk'].sum()),
                          lambda_value=choice['lambda_value'],certified=choice['certified'])
            if scope.startswith('fixed_'):
                feasible=feasibility(test,choice['lambda_value'],test_limits)['feasible']
                report['feasible_failures']=int(np.sum(feasible & (result['risk']>0)))
            evaluations[key]=report
            for i,rid in enumerate(test['root_id']):
                raw.append(dict(seed=seed,root_id=rid,evaluation=scope,method=method,
                    lambda_value=choice['lambda_value'],certified=choice['certified'],
                    endpoint_infeasible=int(test['endpoint_infeasible'][i]),
                    **{m:float(result[m][i]) for m in result}))
        compute=dict(original_teacher_geometry_queries=counts['train']*26*(len(GRID)-1),
            joint_teacher_geometry_queries=counts['train']*26*len(TRAIN_LAMBDAS),
            original_teacher_queries_per_shared_arm=counts['train']*26*len(TRAIN_LAMBDAS),
            separate_head_fits=len(GRID)-1,shared_imitation_fits=2,direct_fits=2*len(BETAS),
            direct_full_batch_updates=2*len(BETAS)*direct_epochs,
            direct_geometry_objective_evaluations=2*len(BETAS)*direct_epochs*len(TRAIN_LAMBDAS)*counts['train'],
            direct_threshold_geometry_evaluations=2*len(BETAS)*55*counts['train'],
            note='shared teacher caches are reused; direct fits use more gradient/geometry work and are not claimed compute-matched to imitation')
        item=dict(seed=seed,frozen_sha256=frozen_hash,split_ids_disjoint=disjoint,
            evaluations=evaluations,feasibility_oracle=oracle,compute=compute,
            seconds=time.perf_counter()-tick)
        all_seeds.append(item)
        (out/f'box_v3_seed{seed}.json').write_text(json.dumps(item,indent=2)+'\n')
        print(json.dumps(dict(experiment='box_v3',seed=seed,seconds=round(item['seconds'],2),
            selected={k:round(v['lambda_value'],6) for k,v in selected.items() if not k.startswith('fixed')},
            certified={k:v['certified'] for k,v in selected.items() if not k.startswith('fixed')})),flush=True)
    aggregate={}
    for key in all_seeds[0]['evaluations']:
        aggregate[key]={m:seed_interval([s['evaluations'][key][m] for s in all_seeds]) for m in METRICS}
        aggregate[key]['lambda']=seed_interval([s['evaluations'][key]['lambda_value'] for s in all_seeds])
        aggregate[key]['certificates']=sum(s['evaluations'][key]['certified'] for s in all_seeds)
    comparisons={}
    pairs=[('grid/shared_checked','grid/separate_checked'),
        ('continuous/shared_checked','grid/shared_checked'),
        ('continuous/shared_direct','continuous/shared_checked'),
        ('continuous/shared_highdim','continuous/shared_direct'),
        ('continuous/shared_joint','continuous/shared_checked')]
    for scope in ['fixed_0.6','fixed_0.625']:
        pairs.extend([(scope+'/shared_direct',scope+'/shared_checked'),
                      (scope+'/shared_highdim',scope+'/shared_direct'),
                      (scope+'/shared_joint',scope+'/shared_checked')])
    for left,right in pairs:
        comparisons[left+' minus '+right]={m:seed_interval([
            s['evaluations'][left][m]-s['evaluations'][right][m] for s in all_seeds]) for m in METRICS}
    summary=dict(experiment='ABC_v3',protocol_sha256=protocol_hash,seeds=seeds,counts=counts,
        aggregate=aggregate,paired_seed_differences=comparisons,per_seed=all_seeds,
        independent_test_images=counts['test']*len(seeds),raw_rows=len(raw),
        elapsed_seconds=time.perf_counter()-started,limitations=[
            'synthetic fixed correspondence, no detector matching, missed objects, NMS or class errors',
            'GT feasibility is not a learnable bound under noisy observations',
            '16-feature model is a capacity diagnostic, not Bayes-optimal inference',
            'five seed t intervals are exploratory and not multiplicity-adjusted',
            'continuous operating points can use different coordinate budgets; fixed-lambda comparisons isolate that',
            'no universal algorithm novelty established',
            'the joint teacher replaces bank candidates at equal query count; it does not retain a guaranteed dominating candidate set'])
    (out/'box_v3_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    with gzip.open(out/'box_v3_test_roots.csv.gz','wt',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
    with (out/'box_v3_frontier.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(frontier[0]));writer.writeheader();writer.writerows(frontier)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='.')
    parser.add_argument('--quick',action='store_true');parser.add_argument('--seeds',nargs='+',type=int)
    args=parser.parse_args();run(args.root,args.seeds,args.quick)
