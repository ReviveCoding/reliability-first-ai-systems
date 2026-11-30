from pathlib import Path
import numpy as np
from experiments import box_correction_v12 as abc
from experiments import agent_control_v12 as a
from experiments import agent_control_v3 as av3
from experiments import cause_mix_v12 as cm
from experiments import cause_recovery as old
from experiments import cause_recovery_v9 as v9


def test_abc_combo_space():
    assert abc.COMBOS.shape==(625,4)
    assert np.all(abc.ACTIONS[abc.COMBOS]>=0)

def test_abc_allocator_respects_budget():
    r=np.zeros((3,4,5));g=np.zeros_like(r)
    for j in range(5):r[:,:,j]=j*.001;g[:,:,j]=j
    idx=abc.allocate(r,g,.004)
    total=sum(r[np.arange(3),o,idx[:,o]] for o in range(4))
    assert np.all(total<=.004+1e-12)

def test_a_stop_structural():
    roots=av3.generate(7,"test",40);eps=[a.v11.run_program(r,7) for r in roots]
    assert all(e.stopped and not e.committed and e.values[0]==0 for e in eps)

def test_a_mapping_terminates():
    q={p:{"passed":False} for p in a.STATISTICAL};q[7]={"passed":True}
    admitted,m=a.compile_mapping(q)
    assert all(v==7 for k,v in m.items() if k!=7)

def test_cmix_policy_count():assert cm.POLICIES.shape==(65536,8)

def test_cmix_robust_dot_bounds():
    q=np.array([.2,.3,.5]);v=np.array([0.,1.,2.])
    lo=cm.robust_dot(q,.1,v,False);hi=cm.robust_dot(q,.1,v,True)
    assert 0<=lo<=q@v<=hi<=2

def test_cmix_latent_no_target_cause_interface():
    roots=old.sample_roots(3,"t",100,old.SOURCE_PRIOR);_,d=v9.diagnostic_features(roots,"medium","x");model=cm.fit_latent(d,3);q=cm.responsibilities(model,d)
    assert q.shape==(100,3) and np.allclose(q.sum(1),1)

def test_protocol_exists():assert Path("protocol_v12_top3.json").exists()
