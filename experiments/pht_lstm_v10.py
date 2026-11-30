"""Exploratory five-seed paper-inspired three-LSTM PHT stability track.

Not a paper-exact reproduction.  Complete FD002 training trajectories are split
by engine.  The three documented roles are reconstructed in PyTorch and a
frozen postprediction amplitude diagnostic is evaluated with independent
constant/amplitude safety shifts.
"""
from __future__ import annotations
import argparse,hashlib,json,random,time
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

SEEDS=(1409,1423,1433,1447,1451)
WIN=48

class LSTMReg(nn.Module):
    def __init__(self,inp):
        super().__init__();self.lstm=nn.LSTM(inp,35,batch_first=True);self.fc=nn.Sequential(nn.Linear(35,50),nn.ReLU(),nn.Dropout(.5),nn.Linear(50,1))
    def forward(self,x):y,_=self.lstm(x);return self.fc(y[:,-1]).squeeze(-1)

def pad_window(x,end):
    s=max(0,end-WIN);w=x[s:end]
    if len(w)<WIN:w=np.vstack([np.repeat(w[:1],WIN-len(w),axis=0),w])
    return w.astype('float32')

def samples(units,features,lives,maxlife,stride=12):
    xs=[];rul=[];pht=[]
    for u in units:
        x=features[u];life=lives[u];ends=list(range(min(24,life),life+1,stride))
        if life not in ends:ends.append(life)
        for e in ends:
            xs.append(pad_window(x,e));rul.append(min(120,life-e)/120);pht.append((maxlife-(life-e))/maxlife)
    return np.asarray(xs),np.asarray(rul,np.float32),np.asarray(pht,np.float32)

def train_model(model,x,y,seed,epochs=8):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed);torch.set_num_threads(1)
    ds=TensorDataset(torch.tensor(x),torch.tensor(y));dl=DataLoader(ds,batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(seed))
    opt=torch.optim.Adam(model.parameters(),lr=.005);loss=nn.MSELoss();model.train()
    for _ in range(epochs):
        for xb,yb in dl:
            opt.zero_grad();pred=model(xb);l=loss(pred,yb);l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
    return model.eval()
@torch.no_grad()
def predict(model,x,batch=256):
    return np.concatenate([model(torch.tensor(x[i:i+batch])).cpu().numpy() for i in range(0,len(x),batch)]) if len(x) else np.array([])

def prepare(path,seed):
    z=np.loadtxt(path);ids=np.unique(z[:,0]).astype(int);rng=np.random.default_rng(seed);ids=rng.permutation(ids)
    split={'model':ids[:140],'head':ids[140:170],'cal':ids[170:220],'test':ids[220:260]}
    mask=np.isin(z[:,0],split['model']);lo=z[mask,2:].min(0);hi=z[mask,2:].max(0);span=np.where(hi>lo,hi-lo,1)
    features={};lives={};raw={}
    for u in ids:
        rows=z[z[:,0]==u];features[u]=((rows[:,2:]-lo)/span).astype('float32');lives[u]=len(rows);raw[u]=rows
    return split,features,lives,raw

def infer(units,features,lives,s2,s3,base):
    pp={};bp={}
    for u in units:
        x=features[u];wins=np.asarray([pad_window(x,e) for e in range(1,lives[u]+1)])
        pht=np.clip(predict(s2,wins),0,1);xp=np.concatenate([wins,np.repeat(pht[:,None,None],WIN,axis=1)],axis=2)
        pp[u]=np.clip(predict(s3,xp)*120,0,160);bp[u]=np.clip(predict(base,wins)*120,0,160)
    return pp,bp

def engines(units,raw,paths,domain):
    es=[]
    for u in units:
        rows=raw[u];life=len(rows);elapsed=np.arange(1,life+1);es.append(v1.Engine(f'{domain}:{u}',v1.causal_features(rows[:,2:]),(life-elapsed).astype(float),life,domain))
    return es,[paths[u] for u in units]

def rmse(paths,units,lives,endpoint=False):
    vals=[]
    for u in units:
        y=np.arange(lives[u]-1,-1,-1,dtype=float);p=paths[u]
        vals.append((p[-1]-y[-1])**2) if endpoint else vals.extend((p-y)**2)
    return float(np.sqrt(np.mean(vals)))

def run_seed(path,seed,alpha=.25,epochs=8):
    split,features,lives,raw=prepare(path,seed);maxlife=max(lives[u] for u in split['model']);x,r,p=samples(split['model'],features,lives,maxlife)
    x1=np.concatenate([x,np.repeat(r[:,None,None],WIN,axis=1)],axis=2);s1=train_model(LSTMReg(x1.shape[2]),x1,p,seed+1,epochs);p1=np.clip(predict(s1,x1),0,1)
    s2=train_model(LSTMReg(x.shape[2]),x,p1,seed+2,epochs);p2=np.clip(predict(s2,x),0,1);x3=np.concatenate([x,np.repeat(p2[:,None,None],WIN,axis=1)],axis=2)
    s3=train_model(LSTMReg(x3.shape[2]),x3,r,seed+3,epochs);base=train_model(LSTMReg(x.shape[2]),x,r,seed+4,epochs)
    allp=np.concatenate([split['head'],split['cal'],split['test']]);pp,bp=infer(allp,features,lives,s2,s3,base)
    head_e,head_p=engines(split['head'],raw,pp,'FD002_PHT_HEAD');cal_e,cal_p=engines(split['cal'],raw,pp,'FD002_PHT_CAL');test_e,test_p=engines(split['test'],raw,pp,'FD002_PHT_TEST')
    h=20.;delay=5;blackout=4;margin=max(v2.required_margin(f,h,delay,blackout) for f in head_p);ep_e,sh_e=head_e[:15],head_e[15:];ep_p,sh_p=head_p[:15],head_p[15:]
    sm=v3.fit_shapes({'endpoint':ep_e,'head':sh_e},{'endpoint':ep_p,'head':sh_p},margin);comp=[v3.shape_components(e,f,sm,h) for e,f in zip(ep_e,ep_p)];ages=[e.x[:,-1] for e in ep_e];am=float(v4.engine_mean(ages));asc=max(float(np.sqrt(v4.engine_mean([(a-am)**2 for a in ages]))),1e-8)
    bases_ep=[v4.basis_features(e,f,c,h,am,asc) for e,f,c in zip(ep_e,ep_p,comp)];theta,fit=v4.fit_centered_mse(bases_ep,ep_e,ep_p,2*h)
    def shapes(es,ps,a):
        comps=[v3.shape_components(e,f,sm,h) for e,f in zip(es,ps)];bases=[v4.basis_features(e,f,c,h,am,asc) for e,f,c in zip(es,ps,comps)];vals,_=v4.centered_values(bases,theta,2*h,bases_ep);return [np.full(len(f),margin)+a*r0 for f,r0 in zip(ps,vals)]
    results={}
    for a in (0.,float(alpha)):
        cs=shapes(cal_e,cal_p,a);scores=np.array([v3.required_shift(f,g,h,delay,blackout) for f,g in zip(cal_p,cs)]);cert=v3.calibrate_shift(scores,len(test_e),.10,.025,True);shift=float(cert.get('safety_margin',0.));ts=shapes(test_e,test_p,a)
        outs=[v3.exact_outcome(v3.alarm_prediction(f,g,shift),e.failure,h,delay,blackout) for e,f,g in zip(test_e,test_p,ts)]
        results[str(a)]={'certified':bool(cert.get('certified',False)),'risk':float(np.mean([o['unsafe'] for o in outs])),'waste':float(np.mean([o['waste'] for o in outs])),'shift':shift,'certificate':cert}
    return {'seed':seed,'epochs':epochs,'alpha':alpha,'n_model_units':len(split['model']),'endpoint_rmse_pht':rmse(pp,split['test'],lives,True),'endpoint_rmse_baseline':rmse(bp,split['test'],lives,True),'trajectory_rmse_pht':rmse(pp,split['test'],lives,False),'trajectory_rmse_baseline':rmse(bp,split['test'],lives,False),'theta':theta.tolist(),'head_fit':fit,'postprediction':results}

def run(root='.',output=None,seeds=SEEDS,alpha=.25,quick=False):
    root=Path(root);out=Path(output or root/'full_v10/results/pht_lstm_transfer')
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);path=root/'baseline_v2/data/train_FD002.txt';rows=[];started=time.perf_counter();epochs=2 if quick else 8
    for s in seeds:
        r=run_seed(path,s,alpha,epochs);rows.append(r);write_json(out/f'run_{s}.json',r);print(json.dumps({'experiment':'PHT_LSTM_v10','seed':s,'endpoint_rmse_pht':r['endpoint_rmse_pht']}),flush=True)
    agg={k:interval([r[k] for r in rows]) for k in ('endpoint_rmse_pht','endpoint_rmse_baseline','trajectory_rmse_pht','trajectory_rmse_baseline')};diff=[r['endpoint_rmse_pht']-r['endpoint_rmse_baseline'] for r in rows]
    result={'experiment':'PHT_LSTM_v10','status':'EXPLORATORY_PAPER_INSPIRED_NOT_EXACT_REPLICATION','seeds':list(seeds),'aggregate':agg,'endpoint_difference':interval(diff),'runs':rows,'elapsed_seconds':time.perf_counter()-started,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'limitations':['Original MATLAB/Simulink source and checkpoints were unavailable.','Complete FD002 training trajectories are split by engine; this is not the official test cohort.','This is a Python paper-inspired stability track, not a paper-exact replication.']}
    write_json(out/'summary.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');ap.add_argument('--output',default=None);ap.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));ap.add_argument('--alpha',type=float,default=.25);ap.add_argument('--quick',action='store_true');a=ap.parse_args();run(a.root,a.output,tuple(a.seeds),a.alpha,a.quick)
