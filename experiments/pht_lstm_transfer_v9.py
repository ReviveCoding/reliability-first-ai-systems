"""Exploratory paper-inspired three-LSTM PHT transfer on complete FD002 units.

This is not a paper-exact replication.  It reconstructs the documented roles:
(1) sensor+training-RUL -> aligned physical timestep, (2) sensor -> PHT,
(3) sensor+inferred-PHT -> RUL.  Complete training trajectories are split by
engine into model/head/calibration/test cohorts.  The script also applies the
v9 constant/global postprediction safety comparison to frozen PHT predictions.
"""
from __future__ import annotations
import argparse,csv,json,hashlib,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset

from analysis.v8_metrics import interval,write_json
from . import pht_alarm as v1
from . import pht_alarm_v2 as v2
from . import pht_alarm_v3 as v3
from . import pht_alarm_v4 as v4

SEEDS=(1301,1303)
WIN=48

class LSTMReg(nn.Module):
    def __init__(self,inp):
        super().__init__();self.lstm=nn.LSTM(inp,35,batch_first=True);self.fc=nn.Sequential(nn.Linear(35,50),nn.ReLU(),nn.Dropout(.5),nn.Linear(50,1))
    def forward(self,x):
        y,_=self.lstm(x);return self.fc(y[:,-1]).squeeze(-1)

def pad_window(x,end):
    s=max(0,end-WIN);w=x[s:end]
    if len(w)<WIN:w=np.vstack([np.repeat(w[:1],WIN-len(w),axis=0),w])
    return w.astype('float32')

def samples(units,features,lives,maxlife,stride=12):
    xs=[];rul=[];pht=[];uids=[];ends=[]
    for u in units:
        x=features[u];life=lives[u]
        es=list(range(min(24,life),life+1,stride));
        if life not in es:es.append(life)
        for e in es:
            xs.append(pad_window(x,e));rul.append(min(120,life-e)/120);pht.append((maxlife-(life-e))/maxlife);uids.append(u);ends.append(e)
    return np.asarray(xs),np.asarray(rul,np.float32),np.asarray(pht,np.float32),np.asarray(uids),np.asarray(ends)

def train_model(model,x,y,seed,epochs=5):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    ds=TensorDataset(torch.tensor(x),torch.tensor(y));dl=DataLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    opt=torch.optim.Adam(model.parameters(),lr=.005);loss=nn.MSELoss();model.train()
    for _ in range(epochs):
        for xb,yb in dl:
            opt.zero_grad();pred=model(xb);l=loss(pred,yb);l.backward();opt.step()
    return model.eval()
@torch.no_grad()
def predict(model,x,batch=256):
    out=[]
    for i in range(0,len(x),batch):out.append(model(torch.tensor(x[i:i+batch])).cpu().numpy())
    return np.concatenate(out) if out else np.array([])

def prepare(data_path,seed):
    z=np.loadtxt(data_path);ids=np.unique(z[:,0]).astype(int);rng=np.random.default_rng(seed);ids=rng.permutation(ids)
    split={'model':ids[:140],'head':ids[140:170],'cal':ids[170:220],'test':ids[220:260]}
    train_rows=np.isin(z[:,0],split['model']);lo=z[train_rows,2:].min(0);hi=z[train_rows,2:].max(0);span=np.where(hi>lo,hi-lo,1)
    features={};lives={};raw={}
    for u in ids:
        rows=z[z[:,0]==u];x=(rows[:,2:]-lo)/span;features[u]=x.astype('float32');lives[u]=len(rows);raw[u]=rows
    return split,features,lives,raw

def infer_paths(units,features,lives,stage2,stage3,baseline,maxlife):
    pht_paths={};base_paths={}
    for u in units:
        x=features[u];wins=np.asarray([pad_window(x,e) for e in range(1,lives[u]+1)])
        pht=np.clip(predict(stage2,wins),0,1);xp=np.concatenate([wins,np.repeat(pht[:,None,None],WIN,axis=1)],axis=2)
        pht_paths[u]=np.clip(predict(stage3,xp)*120,0,160);base_paths[u]=np.clip(predict(baseline,wins)*120,0,160)
    return pht_paths,base_paths

def engines(units,raw,paths,domain):
    es=[]
    for u in units:
        rows=raw[u];life=len(rows);elapsed=np.arange(1,life+1);remaining=(life-elapsed).astype(float)
        es.append(v1.Engine(f'{domain}:{u}',v1.causal_features(rows[:,2:]),remaining,life,domain))
    return es,[paths[u] for u in units]

def rmse(paths,units,lives,endpoint=False):
    vals=[]
    for u in units:
        y=np.arange(lives[u]-1,-1,-1,dtype=float);p=paths[u]
        if endpoint:vals.append((p[-1]-y[-1])**2)
        else:vals.extend((p-y)**2)
    return float(np.sqrt(np.mean(vals)))

def run_seed(data_path,seed):
    split,features,lives,raw=prepare(data_path,seed);maxlife=max(lives[u] for u in split['model'])
    x,r,p,_,_=samples(split['model'],features,lives,maxlife)
    x1=np.concatenate([x,np.repeat(r[:,None,None],WIN,axis=1)],axis=2)
    stage1=train_model(LSTMReg(x1.shape[2]),x1,p,seed+1)
    p1=np.clip(predict(stage1,x1),0,1)
    stage2=train_model(LSTMReg(x.shape[2]),x,p1,seed+2)
    p2=np.clip(predict(stage2,x),0,1);x3=np.concatenate([x,np.repeat(p2[:,None,None],WIN,axis=1)],axis=2)
    stage3=train_model(LSTMReg(x3.shape[2]),x3,r,seed+3)
    baseline=train_model(LSTMReg(x.shape[2]),x,r,seed+4)
    all_post=np.concatenate([split['head'],split['cal'],split['test']])
    pp,bp=infer_paths(all_post,features,lives,stage2,stage3,baseline,maxlife)
    head_e,head_p=engines(split['head'],raw,pp,'FD002_PHT_HEAD');cal_e,cal_p=engines(split['cal'],raw,pp,'FD002_PHT_CAL');test_e,test_p=engines(split['test'],raw,pp,'FD002_PHT_TEST')
    h=20.;delay=5;blackout=4;margin=max(v2.required_margin(f,h,delay,blackout) for f in head_p)
    # Split head cohort to fit centered efficiency shape.
    ep_e,sh_e=head_e[:15],head_e[15:];ep_p,sh_p=head_p[:15],head_p[15:]
    sm=v3.fit_shapes({'endpoint':ep_e,'head':sh_e},{'endpoint':ep_p,'head':sh_p},margin)
    comps_ep=[v3.shape_components(e,f,sm,h) for e,f in zip(ep_e,ep_p)]; comps_sh=[v3.shape_components(e,f,sm,h) for e,f in zip(sh_e,sh_p)]
    ages=[e.x[:,-1] for e in ep_e];am=float(v4.engine_mean(ages));asc=max(float(np.sqrt(v4.engine_mean([(a-am)**2 for a in ages]))),1e-8)
    bases_ep=[v4.basis_features(e,f,c,h,am,asc) for e,f,c in zip(ep_e,ep_p,comps_ep)];theta,fit=v4.fit_centered_mse(bases_ep,ep_e,ep_p,2*h)
    def shapes(es,ps,alpha):
        comps=[v3.shape_components(e,f,sm,h) for e,f in zip(es,ps)];bases=[v4.basis_features(e,f,c,h,am,asc) for e,f,c in zip(es,ps,comps)];vals,_=v4.centered_values(bases,theta,2*h,bases_ep);return [np.full(len(f),margin)+alpha*r for f,r in zip(ps,vals)]
    results={}
    for alpha in (0.,1.):
        cal_shapes=shapes(cal_e,cal_p,alpha);scores=np.array([v3.required_shift(f,g,h,delay,blackout) for f,g in zip(cal_p,cal_shapes)])
        cert=v3.calibrate_shift(scores,len(test_e),.10,.025,True);shift=float(cert.get('safety_margin',0.))
        test_shapes=shapes(test_e,test_p,alpha);outs=[v3.exact_outcome(v3.alarm_prediction(f,g,shift),e.failure,h,delay,blackout) for e,f,g in zip(test_e,test_p,test_shapes)]
        results[str(alpha)]={'certified':bool(cert.get('certified',False)),'risk':float(np.mean([o['unsafe'] for o in outs])),'waste':float(np.mean([o['waste'] for o in outs])),'shift':shift,'certificate':cert}
    return {'seed':seed,'n_model_units':len(split['model']),'endpoint_rmse_pht':rmse(pp,split['test'],lives,True),'endpoint_rmse_baseline':rmse(bp,split['test'],lives,True),'trajectory_rmse_pht':rmse(pp,split['test'],lives,False),'trajectory_rmse_baseline':rmse(bp,split['test'],lives,False),'theta':theta.tolist(),'head_fit':fit,'postprediction':results}

def run(root='.',output=None,seeds=SEEDS):
    root=Path(root);out=Path(output or root/'full_v9/results/pht_lstm_transfer');out.mkdir(parents=True,exist_ok=True);data=root/'baseline_v2/data/train_FD002.txt';rows=[];start=time.perf_counter()
    for s in seeds:
        r=run_seed(data,s);rows.append(r);write_json(out/f'run_{s}.json',r);print(json.dumps({'experiment':'PHT_LSTM_transfer_v9','seed':s,'endpoint_rmse_pht':r['endpoint_rmse_pht']}),flush=True)
    agg={k:interval([r[k] for r in rows]) for k in ('endpoint_rmse_pht','endpoint_rmse_baseline','trajectory_rmse_pht','trajectory_rmse_baseline')}
    result={'experiment':'PHT_LSTM_transfer_v9','status':'EXPLORATORY_PAPER_INSPIRED_NOT_EXACT_REPLICATION','seeds':list(seeds),'aggregate':agg,'runs':rows,'elapsed_seconds':time.perf_counter()-start,'limitations':['Original MATLAB/Simulink source and checkpoints were unavailable.','This reconstruction uses complete FD002 training trajectories split by engine, not the official test cohort.','Only two engineering seeds are used; results are not confirmatory.']};write_json(out/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');ap.add_argument('--output',default=None);ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));a=ap.parse_args();run(a.root,a.output,tuple(a.seeds))
