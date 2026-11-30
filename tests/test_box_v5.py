import numpy as np
from experiments.box_correction_v5 import tail_loss_gradient
from experiments import box_correction_v4 as v4


def test_tail_loss_gradient_shapes_and_weights():
    ledger=v4.Ledger()
    data=v4.generate_images(20,123,'test:v5',ledger)
    limits=v4.object_limits(data,ledger,'test')
    d=np.zeros_like(data['c'])
    loss,grad,diag=tail_loss_gradient(data,d,limits,6.,.2,2.)
    assert np.isfinite(loss)
    assert grad.shape==d.shape and np.all(np.isfinite(grad))
    assert diag['top_n']==4
    assert abs(diag['weight_mean']-1)<1e-12
