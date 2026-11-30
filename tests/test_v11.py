from pathlib import Path
import numpy as np
from experiments import box_correction_v11 as abc
from experiments import box_correction_v8 as v8
from experiments import box_correction_v6 as v6
from experiments import pht_alarm_v11 as pht
from experiments import agent_control_v11 as a
from experiments import agent_control_v3 as av3
from experiments import cause_mix_v11 as cm
from experiments import cause_recovery_v11 as cr
from experiments import cause_recovery as old
from experiments import cause_recovery_v3 as cv3


def test_abc_actions_ordered(): assert np.all(np.diff(abc.ACTIONS)>0) and abc.ACTIONS[0]==0 and abc.ACTIONS[-1]==1

def test_abc_interpolation_endpoints():
    x=np.zeros((2,3,4));y=np.ones((2,3,4));assert np.allclose(abc.interpolate(x,y,0),x);assert np.allclose(abc.interpolate(x,y,1),y)

def test_abc_scalar_policy_has_zero_incremental():
    d=v8.generate(40,9,"t");h=v8.fit_heads(d);us=v8.predict_head(d,h,"scalar");ue=v8.predict_head(d,h,"per_edge");sc=np.zeros((40,4,len(abc.ACTIONS)));o=abc.evaluate_policy(d,us,ue,.5,.7,sc,-1);assert int(o["incremental"].sum())==0 and np.all(o["alpha"]==0)

def test_abc_certificate_structure():
    d=v8.generate(80,10,"t2");h=v8.fit_heads(d);us=v8.predict_head(d,h,"scalar");ue=v8.predict_head(d,h,"per_edge");sc=np.zeros((80,4,len(abc.ACTIONS)));o=abc.evaluate_policy(d,us,ue,.5,.7,sc,-1);c=abc.certificate(o,.01);assert "selected_incremental_upper" in c and len(c["action_bounds"])==4

def test_pht_alpha_grid_contains_reference(): assert pht.ALPHAS[0]==0 and 1. in pht.ALPHAS

def test_pht_upper_t_monotone_mean():
    z=pht.upper_t(np.zeros(10));assert z["upper"]==0

def test_a_receipt_features_finite():
    r=av3.generate(2,"train",20);x=a.receipt_features(r);assert x.shape[0]==20 and np.isfinite(x).all()

def test_a_guard_never_unknown_action():
    r=av3.generate(3,"train",20);eps=[a.evidence_guard(q) for q in r];assert all(isinstance(e.initial,int) and 0 <= e.initial <= 10 for e in eps)

def test_cmix_weights_valid():
    for _,w in cm.WEIGHTS: assert np.isclose(w.sum(),1) and w[0]>=.5 and np.all(w>=0)

def test_cmix_stack_shape():
    p={f:(np.ones((5,4,3))/3,np.ones((5,4))) for f in cm.FAMILIES};q,c=cm.stack_predictions(p,cm.WEIGHTS[0][1]);assert q.shape==(5,4,3) and c.shape==(5,4)

def test_recovery_extended_shapes():
    prior,response,factors=cv3.regime_settings("low_recoverability_stress");roots=old.sample_roots(3,"x",30,prior);direct=cv3.rollout(roots,response,factors,"perfect",3,"x");o=cr.extended_outcomes(roots,direct,"perfect");assert o["success"].shape==(30,5) and o["cost"].shape==(30,5)

def test_recovery_oracle_returns_record():
    prior,response,factors=cv3.regime_settings("low_recoverability_stress");roots=old.sample_roots(4,"y",200,prior);direct=cv3.rollout(roots,response,factors,"perfect",4,"y");o=cr.extended_outcomes(roots,direct,"perfect");z=cr.oracle_lp(roots,o);assert "feasible" in z

def test_protocol_exists(): assert Path("protocol_v11.json").exists()
