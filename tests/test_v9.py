from __future__ import annotations

import numpy as np

from experiments import agent_control_v3 as av3
from experiments import agent_control_v9 as a9
from experiments import box_correction_v8 as b8
from experiments import box_correction_v9 as b9
from experiments import cause_recovery as cold
from experiments import cause_recovery_v3 as c3
from experiments import cause_recovery_v9 as c9
from experiments import pht_alarm_v9 as p9


def test_a_state_score_is_observable_bounded_and_tiered():
    roots = av3.generate(1301, "train", 400)
    for tier in a9.TIERS:
        s = np.array([a9.state_version_score(r, tier) for r in roots])
        assert np.all((0 <= s) & (s <= 1))
    # Strong evidence should discriminate state-containing from non-state roots.
    ss = np.array([a9.state_version_score(r, "strong") for r in roots])
    y = np.array([r.fault in ("state", "joint") for r in roots])
    assert ss[y].mean() > ss[~y].mean()


def test_a_partial_logger_returns_one_route_per_root():
    roots = av3.generate(1301, "dev", 100)
    d = a9.logged_data(roots, 1301, "medium", 991)
    assert len(d["program"]) == len(roots)
    assert d["y"].shape == (len(roots), 3)
    assert np.allclose(d["propensity"], [a9.LOGGER_PROBS[a9.PROGRAMS.index(int(p))] for p in d["program"]])


def test_pht_alpha_zero_matches_constant_margin_shape():
    rng = np.random.default_rng(4)
    residual = rng.normal(0, 2, 20)
    margin = 7.5
    shape0 = np.full(20, margin) + 0.0 * residual
    shape1 = np.full(20, margin) + 1.0 * residual
    assert np.allclose(shape0, margin)
    assert np.allclose(shape1, margin + residual)


def test_pht_amplitude_grid_is_fixed_and_ordered():
    assert p9.ALPHAS == (0.0, 0.25, 0.5, 0.75, 1.0)
    assert all(a <= b for a, b in zip(p9.ALPHAS, p9.ALPHAS[1:]))


def test_box_structured_features_preserve_object_information():
    d = b8.generate(12, 1301, "features")
    heads = b8.fit_heads(d)
    us = b8.predict_head(d, heads, "scalar")
    ue = b8.predict_head(d, heads, "per_edge")
    x = b9.image_features(d, us, ue, .6, .77)
    obj = b8.object_features(d, us, ue, .6, .77).reshape(len(d["gt"]), d["gt"].shape[1], -1)
    xa = np.c_[obj.mean(1), obj.max(1), obj.std(1)]
    assert x.shape[0] == len(d["root_id"])
    assert x.shape[1] > xa.shape[1]
    assert np.all(np.isfinite(x))


def test_box_incremental_and_rescue_are_disjoint():
    hs = np.array([0, 0, 1, 1])
    he = np.array([0, 1, 0, 1])
    inc = ((hs == 0) & (he == 1)).astype(int)
    rescue = ((hs == 1) & (he == 0)).astype(int)
    assert not np.any(inc & rescue)
    assert inc.sum() == rescue.sum() == 1


def test_c_preview_plan_is_bounded_and_has_extra_cost():
    roots = cold.sample_roots(1301, "preview", 40, cold.SOURCE_PRIOR)
    _, response, factors = c3.regime_settings("mixture_shift")
    direct = c3.rollout(roots, response, factors, "uniform_error", 1301, "preview")
    ext = c9.extend_with_preview(roots, direct, "uniform_error")
    assert ext["success"].shape == (40, 4)
    assert ext["harm"].shape == (40, 4)
    assert ext["cost"].shape == (40, 4)
    assert np.all(ext["cost"][:, 3] >= c9.PREVIEW_BASE_COST)


def test_c_logged_action_is_single_uniform_plan():
    a, p = c9.logged_actions(1301, "unit", 500)
    assert a.shape == (500,)
    assert np.all((0 <= a) & (a < 4))
    assert np.allclose(p, .25)


def test_c_policy_can_stop_when_all_predicted_utility_nonpositive():
    prob = np.zeros((3, 4, 3)); prob[:, :, 2] = 1
    cost = np.ones((3, 4)) * .1
    pol = c9.policy_from_pred(prob, cost, True)
    assert np.all(pol == 4)
