import numpy as np
from experiments.cause_recovery_v5 import harm_aware_policy


def test_harm_aware_policy_respects_predicted_constraint_when_feasible():
    success=np.full((8,3),.6)
    harm=np.zeros((8,3));harm[:,0]=.2;harm[:,1]=.01;harm[:,2]=.03
    utility=success-np.array([.04,.10,.16])[None,:]
    p,a=harm_aware_policy(dict(success=success,harm=harm,utility=utility),np.ones(8)/8)
    assert a['predicted_harm'] <= .04+1e-12
    assert p.shape==(8,)
