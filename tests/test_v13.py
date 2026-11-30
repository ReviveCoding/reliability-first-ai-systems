from pathlib import Path
import inspect
import numpy as np
from experiments import agent_control_v13 as a
from experiments import box_correction_v13 as b
from experiments import cause_mix_v13 as c
from experiments.box_allocator_dp_v13 import allocate_dp

def test_a_strong_mask_shape():
    x=np.zeros((4,20));x[:,-6]=[.1,.2,.3,.1];x[:,-5]=[.11,.6,.31,.4]
    assert a.program3_strong(x,.12,.5).tolist()==[True,False,True,False]

def test_a_tail_limits_are_explicit():
    assert a.SEEDS==(1901,1907,1913,1931,1933,1949,1951)

def test_abc_frontier_returns_grid():
    from experiments import box_correction_v8 as v8
    d=v8.generate(100,1,'t');h=v8.fit_heads(d);u=v8.predict_head(d,h,'scalar');ch,fr=b.lambda_frontier(d,u,np.linspace(.35,.5,4));assert len(fr)==4 and 'lambda' in ch

def test_cmix_no_regime_label_activation_contract():
    src=inspect.getsource(c.run);assert 'regime=="mixture_shift"' not in src and 'shift_score>=activation_threshold' in src

def test_cmix_mix_policy_endpoints():
    class R:
        def __init__(self,i):self.root_id=str(i)
    roots=[R(i) for i in range(4)];base=np.zeros(4,int);exp=np.ones(4,int)
    assert np.all(c.mix_policy(base,exp,roots,0)==base);assert np.all(c.mix_policy(base,exp,roots,1)==exp)

def test_protocol_exists():assert Path('protocol_v13.json').exists()

def test_abc_dp_variable_count_and_budget():
    rng=np.random.default_rng(9);risk=rng.uniform(0,.002,(5,11,5));risk[:,:,0]=0;gain=rng.uniform(0,1,(5,11,5));gain[:,:,0]=0
    idx=allocate_dp(risk,gain,.004,bins=2000)
    total=sum(risk[np.arange(5),o,idx[:,o]] for o in range(11))
    assert idx.shape==(5,11) and np.all(total<=.004+1e-12)

def test_abc_dp_close_to_exact_four_object():
    rng=np.random.default_rng(11);risk=rng.uniform(0,.0015,(20,4,5));risk[:,:,0]=0;gain=rng.uniform(0,1,(20,4,5));gain[:,:,0]=0
    ex=b.v12.allocate(risk,gain,.004);dp=allocate_dp(risk,gain,.004,bins=8000)
    eg=sum(gain[np.arange(20),o,ex[:,o]] for o in range(4));dg=sum(gain[np.arange(20),o,dp[:,o]] for o in range(4))
    assert np.mean(dg)>=np.mean(eg)-.01
