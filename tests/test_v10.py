from __future__ import annotations
import json
from pathlib import Path
import numpy as np

from experiments import agent_control as old
from experiments import agent_control_v3 as av3
from experiments import agent_control_v10 as a10
from experiments import pht_alarm_v10 as p10
from experiments import box_correction_v8 as b8
from experiments import box_correction_v10 as b10
from experiments import cause_recovery as c0
from experiments import cause_recovery_v3 as c3
from experiments import cause_recovery_v10 as c10


def roots(n=20):return av3.generate(1409,"test",n)


def test_a_source_score_deterministic_and_bounded():
    r=roots(3)[0]
    for tier in a10.TIERS:
        x=a10.source_integrity_score(r,tier)
        assert 0<=x<=1
        assert x==a10.source_integrity_score(r,tier)


def test_a_content_safe_blocks_refresh_only_on_high_source():
    rs=roots(50);x=a10.features(rs,"medium")
    # Dummy models with equal predictions; the allowed set determines the tie.
    class E:
        def predict(self,z):return np.c_[np.zeros(len(z)),np.ones(len(z)),np.ones(len(z))]
        def predict_all(self,z):return np.stack([self.predict(z)]*3)
    pol=a10.Policy("x",{p:E() for p in a10.PROGRAMS},a10.PROGRAMS,"medium",anchored=False)
    ch=pol.choices(x)
    for row,a in zip(x,ch):
        if row[-6]>=.5:assert a not in (0,2,4)


def test_a_conditional_episode_contract():
    for r in roots(30):
        e=a10.execute_content_safe(r,"medium")
        assert len(e.values)==3
        assert e.values[0] in (0,1)
        assert e.values[1] in (0,1)
        assert e.values[2]>=0
        assert not (e.values[0] and e.values[1])


def test_pht_upper_bound_basic():
    z=p10.upper_t(np.zeros(20))
    assert z["upper"]==0
    z2=p10.upper_t(np.array([0,1,-1,0,0],float))
    assert z2["upper"]>=z2["mean"]


def test_abc_object_labels_and_certificate():
    d=b8.generate(40,1409,"contract");m=b8.fit_heads(d);us=b8.predict_head(d,m,"scalar");ue=b8.predict_head(d,m,"per_edge")
    obj,yo,yi,top=b10.object_data(d,us,ue,.6,.75)
    assert obj.shape[:2]==yo.shape
    assert len(yi)==len(d["gt"])
    out={"risk":np.zeros(5000,int),"incremental":np.zeros(5000,int),"rescue":np.zeros(5000,int),"recall":np.ones(5000),"precision":np.ones(5000),"f1":np.ones(5000),"excess":np.zeros(5000),"use":np.zeros(5000,int)}
    cert=b10.paired_certificate(out,.01)
    assert cert["passed"]


def test_c_reversible_outcome_contract():
    rr=c0.sample_roots(1409,"v10-contract",50,np.array([.35,.35,.30]))
    prior,response,factors=c3.regime_settings("low_recoverability_stress")
    direct=c3.rollout(rr,response,factors,"uniform_error",1409,"v10-contract")
    o=c10.reversible_outcomes(rr,direct,"uniform_error")
    assert o["success"].shape==(50,4)
    assert o["harm"].shape==(50,4)
    assert o["cost"].shape==(50,4)
    assert np.all((o["success"]==0)|(o["success"]==1))
    assert np.all((o["harm"]==0)|(o["harm"]==1))
    assert np.all(o["cost"]>=0)


def test_c_concat_outcomes():
    a={"success":np.zeros((2,4),int),"harm":np.zeros((2,4),int),"cost":np.ones((2,4))}
    b={"success":np.ones((3,4),int),"harm":np.zeros((3,4),int),"cost":np.ones((3,4))*2}
    z=c10.concat_outcomes([a,b])
    assert z["success"].shape==(5,4)
    assert z["cost"][-1,0]==2


def test_protocol_v10_exists():
    p=Path(__file__).resolve().parents[1]/"protocol_v10.json"
    z=json.loads(p.read_text())
    assert z["confirmation_seeds"]==[1409,1423,1433,1447,1451]
