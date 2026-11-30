import numpy as np
from experiments.pht_alarm_v5 import paired_t_upper


def test_paired_t_upper_detects_clear_negative_difference():
    x=np.full(20,-.02)
    r=paired_t_upper(x,.05)
    assert r['upper'] < 0


def test_paired_t_upper_rejects_small_sample():
    r=paired_t_upper(np.array([-.1,.1]),.05)
    assert np.isinf(r['upper'])
