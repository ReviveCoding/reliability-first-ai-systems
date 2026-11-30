import numpy as np
from experiments.agent_control_v5 import choose_group_record


def test_choose_group_record_prefers_feasible_low_cost():
    r=[dict(risk_upper=.03,completion_lower=.95,cost=3.,risk=.02,completion=.96),
       dict(risk_upper=.04,completion_lower=.94,cost=2.,risk=.03,completion=.95)]
    j,ok=choose_group_record(r,.05,.93)
    assert ok and j==1
