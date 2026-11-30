"""A v4: fixed-size group calibration and complete-policy mixtures.

The v3 simulator and logged-feedback model remain unchanged. No real LLM calls.
Development DR values are only heuristics for learning. Certificates use actual
binary root outcomes and a predeclared simultaneous family for four comparisons.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from . import agent_control as old
from . import agent_control_v3 as v3

SEEDS = (701, 709, 719, 727, 733)
METHODS = ('grid_frozen', 'grid_postcal', 'dual_frozen', 'dual_postcal')
TARGETS = ((.05, .89), (.04, .91))


@dataclass(frozen=True)
class Protocol:
    n_train: int = 10000
    n_dev: int = 6000
    calibration_episode_budget_per_cell: int = 24000
    n_test: int = 5000
    dual_steps: int = 60
    alpha: float = .05
    risk_limit: float = .06
    completion_floor: float = .88
    groups: int = 4
    bank_size: int = 3

    def group_n(self, strategy):
        paths = 2 if strategy == 'frozen' else self.bank_size
        denominator = self.groups * paths
        if self.calibration_episode_budget_per_cell % denominator:
            raise ValueError('Fixed episode budget must divide into complete group samples')
        return self.calibration_episode_budget_per_cell // denominator

    def bound_alpha(self, strategy):
        paths = 2 if strategy == 'frozen' else self.bank_size
        # Four cells are covered jointly within one seed, conditional on learning.
        return self.alpha / (len(METHODS) * self.groups * paths * 2)


def _plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_plain(v) for v in x]
    return x


def write_json(path, data):
    Path(path).write_text(json.dumps(_plain(data), indent=2, allow_nan=False) + '\n')


def stratified_calibration(seed, stream, n_per_group):
    """Fixed group sample counts. No labels or execution costs affect sampling."""
    if n_per_group < 1:
        raise ValueError('At least one root per group is required')
    buckets = [[] for _ in range(4)]
    batch = 0
    screened = 0
    while any(len(b) < n_per_group for b in buckets):
        n = max(128, 5 * max(n_per_group - len(b) for b in buckets))
        roots = v3.generate(seed + 1000000 + stream * 10000 + batch, 'cal', n)
        gs = v3.groups(old.features(roots))
        screened += n
        for r, g in zip(roots, gs):
            if len(buckets[g]) < n_per_group:
                buckets[g].append(replace(r, root_id=f'v4cal:{seed}:{stream}:{batch}:{r.root_id}'))
        batch += 1
    return [r for b in buckets for r in b], screened


class DualPolicy:
    kind = 'sequential'
    scope = 'group'

    def __init__(self, name, model, harm_multiplier, completion_multiplier, source):
        self.name = name
        self.model = model
        self.harm_multiplier = np.asarray(harm_multiplier, float)
        self.completion_multiplier = np.asarray(completion_multiplier, float)
        self.source = np.asarray(source, float)

    def arm_predictions(self, x):
        return v3.clip_prediction(np.einsum('np,pam->nam', x, self.model['beta']))

    def after_predictions(self, x, status):
        z = v3.post_features(x, status)
        pred = v3.clip_prediction(np.einsum('np,pam->nam', z, self.model['after']), True)
        return np.concatenate((pred, np.tile([0., 0., .1], (len(x), 1, 1))), axis=1)

    def objective_parameters(self, x):
        g = v3.groups(x)
        return np.c_[self.harm_multiplier[g], self.completion_multiplier[g]]

    def post_action(self, x, status):
        par = self.objective_parameters(x)
        return np.argmin(v3.score(self.after_predictions(x, status), par[:, 0, None], par[:, 1, None]), axis=1)

    def initial_predictions(self, x):
        arms = self.arm_predictions(x)
        source = v3.clip_prediction(np.einsum('np,npm->nm', x, self.source[v3.groups(x)]))
        return np.stack((arms[:, 0], source, arms[:, 2], np.tile([0., 0., .1], (len(x), 1))), axis=1)

    def decisions(self, x, ids):
        par = self.objective_parameters(x)
        initial = np.argmin(v3.score(self.initial_predictions(x), par[:, 0, None], par[:, 1, None]), axis=1)
        return initial, np.full(len(x), -1, int)


def source_fit_inputs(log, model):
    n = len(log['x'])
    mask = (np.arange(n) >= n // 2) & np.isin(log['route'], [1, 3]) & log['allowed']
    x = log['x'][mask]
    status = log['status'][mask]
    z = v3.post_features(x, status)
    pred = v3.clip_prediction(np.einsum('np,pam->nam', z, model['after']), True)
    pred = np.concatenate((pred, np.tile([0., 0., .1], (len(x), 1, 1))), axis=1)
    future = log['y'][mask].copy()
    future[:, 2] -= log['prefix'][mask]
    return dict(x=x, status=status, pred=pred, future=future,
                action=(log['route'][mask] == 3).astype(int), prefix=log['prefix'][mask])


def fit_continuous_source(data, harm_multiplier, completion_multiplier, ridge=.8):
    coefficients = []
    idx = np.arange(len(data['x']))
    for lh, ls in zip(harm_multiplier, completion_multiplier):
        choice = np.argmin(v3.score(data['pred'], lh, ls), axis=1)
        target = data['pred'][idx, choice].copy()
        match = choice == data['action']
        target[match] += 2 * (data['future'][match] - data['pred'][idx[match], data['action'][match]])
        target[data['status'] == 3] = 0.
        target[:, 2] += data['prefix']
        coefficients.append(v3.ridge(data['x'], target, ridge))
    return np.asarray(coefficients)


def learn_dual(name, model, train_log, dev_log, risk_target, completion_target, steps):
    """Projected multiplier updates and per-group checkpoint choice on dev DR.

    No convergence or statistical guarantee is asserted for this optimizer.
    Nuisance continuation fits use the same disjoint training halves as v3.
    """
    data = source_fit_inputs(train_log, model)
    lh = np.full(4, 16.)
    ls = np.full(4, 8.)
    group = v3.groups(dev_log['x'])
    snapshots, audit = [], []
    p3 = replace(v3.Protocol(), dev_risk_target=risk_target, dev_completion_floor=completion_target)
    for step in range(steps):
        source = fit_continuous_source(data, lh, ls)
        pol = DualPolicy(name, model, lh.copy(), ls.copy(), source)
        values = v3.dr_values(pol, dev_log)
        records = [v3.dev_record(values[group == g], p3) for g in range(4)]
        snapshots.append(pol)
        audit.append(dict(step=step, harm_multiplier=lh.copy(), completion_multiplier=ls.copy(), groups=records))
        rate = 60. / np.sqrt(step + 1.)
        lh = np.clip(lh + rate * (np.array([r['risk'] for r in records]) - risk_target), 0., 512.)
        ls = np.clip(ls + rate * (completion_target - np.array([r['completion'] for r in records])), 0., 256.)
    chosen, feasible = [], []
    for g in range(4):
        j, ok = v3.choose_record([a['groups'][g] for a in audit], p3)
        chosen.append(j)
        feasible.append(ok)
    policy = DualPolicy(name, model,
        [snapshots[j].harm_multiplier[g] for g, j in enumerate(chosen)],
        [snapshots[j].completion_multiplier[g] for g, j in enumerate(chosen)],
        np.array([snapshots[j].source[g] for g, j in enumerate(chosen)]))
    return policy, dict(chosen_checkpoint=chosen, heuristic_dev_feasible=feasible, updates=audit)


def solve_group_mixture(cost, upper_harm, lower_completion, risk_limit, completion_floor):
    cost, h, s = map(lambda a: np.asarray(a, float), (cost, upper_harm, lower_completion))
    if cost.ndim != 1 or cost.shape != h.shape or h.shape != s.shape or not np.all(np.isfinite([cost, h, s])):
        raise ValueError('Expected finite aligned policy vectors')
    result = linprog(cost, A_ub=np.vstack((h, -s)),
        b_ub=[risk_limit - 1e-10, -completion_floor - 1e-10],
        A_eq=np.ones((1, len(cost))), b_eq=[1.], bounds=(0., None), method='highs')
    if not result.success:
        return None
    weights = np.maximum(result.x, 0.)
    weights /= weights.sum()
    if float(weights @ h) > risk_limit or float(weights @ s) < completion_floor:
        return None
    return weights


def development_mixture(bank, dev_log, p):
    values = [v3.dr_values(pol, dev_log) for pol in bank]
    group = v3.groups(dev_log['x'])
    cost = np.array([[float(v[group == g, 2].mean()) for v in values] for g in range(4)])
    weights, records, feasible = [], [], []
    p3 = v3.Protocol()
    for g in range(4):
        rec = [v3.dev_record(v[group == g], p3) for v in values]
        w = solve_group_mixture(cost[g], [r['risk_upper'] for r in rec],
                                [r['completion_lower'] for r in rec], .05, .89)
        feasible.append(w is not None)
        weights.append(np.array([1., 0., 0.]) if w is None else w)
        records.append(rec)
    return np.asarray(weights), cost, dict(groups=records, heuristic_feasible=feasible)


def group_bounds(values, x, alpha):
    if values.ndim != 2 or values.shape != (len(x), 3) or not np.all(np.isin(values[:, :2], [0., 1.])):
        raise ValueError('Certificates require executed binary outcomes, not pseudo labels')
    groups = v3.groups(x)
    bounds = []
    for g in range(4):
        v = values[groups == g]
        n = len(v)
        h, s = int(v[:, 0].sum()), int(v[:, 1].sum())
        bounds.append(dict(n=n, harm_count=h, completion_count=s,
            harm_upper=old.cp_upper(h, n, alpha) if n else 1.,
            completion_lower=old.cp_lower(s, n, alpha) if n else 0.))
    return bounds


def passes(b, p):
    return b['harm_upper'] <= p.risk_limit and b['completion_lower'] >= p.completion_floor


def mixture_choices(weights, groups, uniforms):
    weights, groups, uniforms = np.asarray(weights), np.asarray(groups), np.asarray(uniforms)
    if weights.ndim != 2 or weights.shape[0] != 4 or np.any(weights < 0) or not np.allclose(weights.sum(1), 1., atol=1e-12):
        raise ValueError('Each group needs probability weights summing to one')
    if np.any((uniforms < 0) | (uniforms >= 1)) or uniforms.shape != groups.shape:
        raise ValueError('Independent uniforms must align with root groups')
    return np.minimum((uniforms[:, None] >= np.cumsum(weights[groups], axis=1)).sum(1), weights.shape[1] - 1)


def evaluate_mixture(bank, weights, roots, x, uniforms, stopped_groups=()):
    groups = v3.groups(x)
    choice = mixture_choices(weights, groups, uniforms)
    stopped = np.isin(groups, list(stopped_groups))
    choice[stopped] = -1
    values = np.zeros((len(roots), 3))
    episodes = [None] * len(roots)
    for j in range(len(bank)):
        idx = np.flatnonzero(choice == j)
        if not len(idx):
            continue
        v, es = v3.evaluate(bank[j], [roots[i] for i in idx], x[idx])
        values[idx] = v
        for i, e in zip(idx, es):
            episodes[i] = e
    for i in np.flatnonzero(stopped):
        episodes[i] = v3.route_episode(roots[i], 4)
        values[i] = episodes[i].values
    return values, episodes, choice


def certification(bank, frozen_weights, costs, seed, strategy, p, stream):
    n = p.group_n(strategy)
    roots, screened = stratified_calibration(seed, stream, n)
    x = old.features(roots)
    alpha = p.bound_alpha(strategy)
    weights = frozen_weights.copy()
    stopped_groups, fallback_groups, certified_groups = [], [], []
    raw = {}
    if strategy == 'frozen':
        rng = np.random.default_rng(np.random.SeedSequence([seed, stream, 9041]))
        u = rng.random(len(roots))
        mv, _, choices = evaluate_mixture(bank, frozen_weights, roots, x, u)
        fv, _ = v3.evaluate(bank[0], roots, x)
        bounds = [group_bounds(mv, x, alpha), group_bounds(fv, x, alpha)]
        raw = dict(outcomes=np.stack([mv, fv]), choices=choices, uniforms=u)
        for g in range(4):
            if passes(bounds[0][g], p):
                certified_groups.append(g)
            elif passes(bounds[1][g], p):
                weights[g] = [1., 0., 0.]
                fallback_groups.append(g)
                certified_groups.append(g)
            else:
                stopped_groups.append(g)
        base_groups = [g for g in range(4) if passes(bounds[0][g], p)]
    else:
        outcomes = [v3.evaluate(pol, roots, x)[0] for pol in bank]
        bounds = [group_bounds(v, x, alpha) for v in outcomes]
        raw = dict(outcomes=np.stack(outcomes))
        for g in range(4):
            w = solve_group_mixture(costs[g], [b[g]['harm_upper'] for b in bounds],
                [b[g]['completion_lower'] for b in bounds], p.risk_limit, p.completion_floor)
            if w is None:
                stopped_groups.append(g)
            else:
                weights[g] = w
                certified_groups.append(g)
        base_groups = certified_groups.copy()
    raw.update(root_ids=np.array([r.root_id for r in roots]), observed=x,
               groups=v3.groups(x), candidate_weights=weights, frozen_weights=frozen_weights)
    executed_cost = float(raw['outcomes'][..., 2].sum())
    certificate = dict(strategy=strategy, group_n=n, screened_contexts=screened,
        per_bound_alpha=alpha, bound_count=len(bounds) * 4 * 2,
        bounds=bounds, weights=weights, stopped_groups=stopped_groups,
        fallback_groups=fallback_groups, certified_groups=certified_groups,
        base_certified_groups=base_groups, all_groups_certified=len(certified_groups) == 4,
        base_all_groups_certified=len(base_groups) == 4,
        calibration_policy_root_executions=int(raw['outcomes'].shape[0] * len(roots)),
        calibration_action_cost=executed_cost,
        maximum_support=int(np.max((weights > 1e-8).sum(1))),
        statistical_scope='per group means; fixed within-group law; all four cells jointly within seed')
    return certificate, raw


def planning_power(n, alpha, harm_probability, completion_probability, p):
    ks = np.arange(n + 1)
    h_valid = ks[binom.cdf(ks, n, p.risk_limit) <= alpha]
    s_valid = ks[binom.sf(ks - 1, n, p.completion_floor) <= alpha]
    hcut = int(h_valid[-1]) if len(h_valid) else -1
    scut = int(s_valid[0]) if len(s_valid) else n + 1
    ph = float(binom.cdf(hcut, n, harm_probability))
    ps = float(binom.sf(scut - 1, n, completion_probability))
    return dict(n=n, alpha=alpha, planning_harm_probability=harm_probability,
        planning_completion_probability=completion_probability,
        harm_count_cutoff=hcut, completion_count_cutoff=scut,
        marginal_harm_power=ph, marginal_completion_power=ps,
        four_group_eight_constraint_power_union_lower=max(0., 1. - 4 * (1 - ph) - 4 * (1 - ps)),
        status='planning calculation, not observed success or a fitted probability guarantee')


def policy_descriptor(pol):
    if isinstance(pol, DualPolicy):
        return dict(name=pol.name, kind='continuous_dual', harm_multiplier=pol.harm_multiplier,
                    completion_multiplier=pol.completion_multiplier, source=pol.source)
    return dict(name=pol.name, kind=pol.kind, penalty_index=pol.penalty_index,
                scope=pol.scope, allow_stop=pol.allow_stop, random_both=pol.random_both)


def metric_record(values, episodes, x):
    commits = sum(e.committed for e in episodes)
    harms = int(values[:, 0].sum())
    groups = v3.groups(x)
    return dict(harm=float(values[:, 0].mean()), safe_completion=float(values[:, 1].mean()),
        cost=float(values[:, 2].mean()), checks=float(np.mean([e.checks for e in episodes])),
        stop_fraction=float(np.mean([e.stopped for e in episodes])),
        harm_count=harms, committed_count=commits,
        harm_among_commits=harms / commits if commits else None,
        worst_group_harm=max(float(values[groups == g, 0].mean()) for g in range(4)),
        worst_group_completion=min(float(values[groups == g, 1].mean()) for g in range(4)),
        permission_violations=sum(e.permission_violation for e in episodes))


def run(root=None, seeds=SEEDS, quick=False):
    root = Path(root or Path(__file__).resolve().parents[1])
    out = root / 'reports' / 'v4' / 'a'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'summary.json').exists():
        raise FileExistsError('Refusing to overwrite a completed A v4 experiment')
    p = Protocol(n_train=800, n_dev=600, calibration_episode_budget_per_cell=2400,
                 n_test=300, dual_steps=12) if quick else Protocol()
    protocol = dict(experiment='A_v4', seeds=list(seeds), parameters=asdict(p), methods=METHODS,
        candidate_bank='verify_all plus two sequential policies with targets (.05,.89) and (.04,.91)',
        learner_factor='v3 discrete grid selection versus continuous per-group dual construction',
        calibration_factor='pre-frozen mixture plus verify_all versus post-calibration LP over three policies',
        primary_comparison='equal planned calibration policy-root executions, 24000 per cell at full scale',
        calibration_sizes={s: dict(n_per_group=p.group_n(s), alpha_per_bound=p.bound_alpha(s)) for s in ('frozen', 'postcal')},
        family='four cells x all candidate group harm upper/completion lower bounds, alpha=.05 within each seed',
        sample_size_rule='fixed root counts per group decided before outcomes, never stop by realized action cost',
        mixture_rule='one independent policy draw per root, then execute entire policy; group weights frozen after calibration',
        partial_failure='stop only groups without a certificate; mark whole-policy completion certificate false',
        dr_scope='logged-development heuristic only; no DR numbers enter final Bernoulli confidence bounds',
        shared_data='same train/dev logs across learners; same cal contexts within strategy across learners; all test regimes paired',
        limitations=['synthetic simulator only', 'no real LLM calls', 'constrained optimizer has no claimed convergence guarantee',
            'matched calibration executions do not imply matched action cost or CPU work',
            'within-group fault shift is outside calibration guarantee',
            'five-seed intervals are exploratory and not simultaneous'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        simulator_sha256=hashlib.sha256(Path(v3.__file__).read_bytes()).hexdigest(), no_test_tuning=True)
    write_json(out / 'protocol.json', protocol)
    powers = {s: [planning_power(p.group_n(s), p.bound_alpha(s), h, c, p)
                for h, c in ((.025, .95), (.04, .93), (.05, .90))] for s in ('frozen', 'postcal')}
    write_json(out / 'power_planning.json', powers)
    started = time.perf_counter()
    rows, accounting, frozen_hashes = [], [], []
    fields = ['seed', 'regime', 'method', 'phase', 'root_id', 'group', 'policy_index',
              'harm', 'safe_completion', 'cost', 'committed', 'stopped', 'permission_violation']
    with threadpool_limits(limits=1), gzip.open(out / 'test_roots.csv.gz', 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for seed in seeds:
            learn_start = time.perf_counter()
            train = v3.generate(seed, 'train', p.n_train)
            dev = v3.generate(seed, 'dev', p.n_dev)
            tl = v3.logging_data(train, seed, 1801)
            dl = v3.logging_data(dev, seed, 1802)
            model = v3.fit_partial(tl, v3.Protocol())
            verify = v3.Policy('verify_all', 'verify_all', model)
            banks = dict(grid=[verify], dual=[verify])
            learning_audit = {}
            for j, (rh, rs) in enumerate(TARGETS):
                pp = replace(v3.Protocol(), dev_risk_target=rh, dev_completion_floor=rs)
                pol, audit = v3.select_policy(f'grid_{j}', 'sequential', model, 'group', dl, pp)
                banks['grid'].append(pol)
                learning_audit[pol.name] = audit
                pol, audit = learn_dual(f'dual_{j}', model, tl, dl, rh, rs, p.dual_steps)
                banks['dual'].append(pol)
                learning_audit[pol.name] = audit
            mixes, costs, mixture_audit = {}, {}, {}
            for learner, bank in banks.items():
                mixes[learner], costs[learner], mixture_audit[learner] = development_mixture(bank, dl, p)
            v3.freeze_models(dict(shared=model), out / f'model_seed_{seed}.npz')
            frozen = dict(banks={name: [policy_descriptor(pol) for pol in bank] for name, bank in banks.items()},
                frozen_weights=mixes, costs=costs, mixture_development=mixture_audit,
                model_sha256=hashlib.sha256((out / f'model_seed_{seed}.npz').read_bytes()).hexdigest())
            write_json(out / f'frozen_seed_{seed}.json', frozen)
            frozen_hash = hashlib.sha256((out / f'frozen_seed_{seed}.json').read_bytes()).hexdigest()
            frozen_hashes.append(dict(seed=seed, sha256=frozen_hash))
            write_json(out / f'learning_seed_{seed}.json', learning_audit)
            learn_time = time.perf_counter() - learn_start
            certs = {}
            for name in METHODS:
                learner, strategy = name.split('_')
                stream = 40 if strategy == 'frozen' else 60
                cert, raw = certification(banks[learner], mixes[learner], costs[learner], seed, strategy, p, stream)
                certs[name] = cert
                np.savez_compressed(out / f'calibration_seed_{seed}_{name}.npz', **raw)
            write_json(out / f'certificates_seed_{seed}.json', certs)
            # No test roots have been generated above this point.
            test_calls = 0
            for regime in v3.REGIMES:
                test = v3.generate(seed, 'test', p.n_test, regime)
                x = old.features(test)
                groups = v3.groups(x)
                uniform = np.random.default_rng(np.random.SeedSequence([seed, 9271, v3.REGIMES.index(regime)])).random(len(test))
                for method in METHODS:
                    learner, strategy = method.split('_')
                    cert = certs[method]
                    for phase in ('candidate', 'deployed'):
                        weights = mixes[learner] if strategy == 'frozen' and phase == 'candidate' else np.asarray(cert['weights'])
                        stopped = cert['stopped_groups'] if phase == 'deployed' else ()
                        values, episodes, choices = evaluate_mixture(banks[learner], weights, test, x, uniform, stopped)
                        test_calls += len(test)
                        record = dict(seed=seed, regime=regime, method=method, phase=phase,
                            base_certified=cert['base_all_groups_certified'],
                            all_groups_certified=cert['base_all_groups_certified'] if phase == 'candidate' else cert['all_groups_certified'],
                            certified_group_count=len(cert['base_certified_groups'] if phase == 'candidate' else cert['certified_groups']),
                            stopped_group_count=len(cert['stopped_groups']) if phase == 'deployed' else 0,
                            fallback_group_count=len(cert['fallback_groups']) if phase == 'deployed' else 0,
                            certificate_applies=(cert['base_all_groups_certified'] if phase == 'candidate' else cert['all_groups_certified']) and regime != 'within_group_fault_shift',
                            calibration_action_cost=cert['calibration_action_cost'], test_n=len(test),
                            **metric_record(values, episodes, x))
                        rows.append(record)
                        for i, r in enumerate(test):
                            writer.writerow(dict(seed=seed, regime=regime, method=method, phase=phase,
                                root_id=r.root_id, group=int(groups[i]), policy_index=int(choices[i]),
                                harm=float(values[i, 0]), safe_completion=float(values[i, 1]), cost=float(values[i, 2]),
                                committed=int(episodes[i].committed), stopped=int(episodes[i].stopped),
                                permission_violation=episodes[i].permission_violation))
            if hashlib.sha256((out / f'frozen_seed_{seed}.json').read_bytes()).hexdigest() != frozen_hash:
                raise RuntimeError('Frozen model metadata changed after calibration')
            accounting.append(dict(seed=seed, training_logged_executions=p.n_train, development_logged_executions=p.n_dev,
                shared_learning_action_cost=float(tl['y'][:, 2].sum() + dl['y'][:, 2].sum()),
                learning_elapsed_seconds=learn_time,
                calibration_executions_by_cell={k: c['calibration_policy_root_executions'] for k, c in certs.items()},
                calibration_cost_by_cell={k: c['calibration_action_cost'] for k, c in certs.items()},
                test_policy_root_executions=test_calls, independent_test_roots=len(v3.REGIMES) * p.n_test,
                allowed_raw_learning_fields=['observed x', 'logged action', 'binary outcomes', 'source status', 'prefix cost', 'known propensity', 'permission attributes'],
                train_dev_root_ids_disjoint=not(set(tl['root_id']) & set(dl['root_id'])),
                frozen_sha256=frozen_hash))
            print('A_v4 seed=' + str(seed) + ' certified_groups=' + str({k: len(c['certified_groups']) for k, c in certs.items()}), flush=True)
    with (out / 'per_seed.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for regime in v3.REGIMES:
        summary[regime] = {}
        for phase in ('candidate', 'deployed'):
            summary[regime][phase] = {}
            for method in METHODS:
                rs = [r for r in rows if r['regime'] == regime and r['phase'] == phase and r['method'] == method]
                hc = sum(r['harm_count'] for r in rs)
                nc = sum(r['committed_count'] for r in rs)
                summary[regime][phase][method] = dict(
                    calibration_full_certificate_seeds=sum(r['all_groups_certified'] for r in rs),
                    regime_certificate_seeds=sum(r['certificate_applies'] for r in rs),
                    certified_groups=sum(r['certified_group_count'] for r in rs),
                    stopped_groups=sum(r['stopped_group_count'] for r in rs),
                    pooled_harm_among_commits=dict(numerator=hc, denominator=nc, value=hc / nc if nc else None),
                    **{m: v3.interval([r[m] for r in rs]) for m in ('harm', 'safe_completion', 'cost', 'stop_fraction',
                            'worst_group_harm', 'worst_group_completion', 'calibration_action_cost')})
    pairs = []
    for regime in v3.REGIMES:
        for phase in ('candidate', 'deployed'):
            for a, b in (('grid_frozen', 'grid_postcal'), ('dual_frozen', 'dual_postcal'),
                         ('dual_frozen', 'grid_frozen'), ('dual_postcal', 'grid_postcal')):
                result = dict(regime=regime, phase=phase, comparison=f'{a} minus {b}')
                for metric in ('harm', 'safe_completion', 'cost', 'stop_fraction'):
                    lookup = {(r['seed'], r['method']): r[metric] for r in rows if r['regime'] == regime and r['phase'] == phase}
                    result[metric] = v3.interval([lookup[(s, a)] - lookup[(s, b)] for s in seeds])
                pairs.append(result)
    total_cost = []
    for method in METHODS:
        for deployment_n in (1000, 10000, 100000, 1000000):
            vals = []
            for rec in accounting:
                rr = next(r for r in rows if r['seed'] == rec['seed'] and r['method'] == method and r['regime'] == 'iid' and r['phase'] == 'deployed')
                vals.append(rec['shared_learning_action_cost'] + rec['calibration_cost_by_cell'][method] + deployment_n * rr['cost'])
            total_cost.append(dict(method=method, deployment_n=deployment_n, action_cost=v3.interval(vals),
                interpretation='Cost must be read with completion and certificate coverage; CPU training cost excluded'))
    result = dict(experiment='A_v4', seeds=list(seeds), protocol=asdict(p), summary=summary,
        paired_seed_comparisons=pairs, compute_accounting=accounting, total_action_cost_scenarios=total_cost,
        frozen_policies=frozen_hashes, permission_violations=sum(r['permission_violations'] for r in rows),
        independent_test_roots=len(seeds) * len(v3.REGIMES) * p.n_test,
        elapsed_seconds=time.perf_counter() - started, real_llm_calls=0,
        limitations=protocol['limitations'])
    write_json(out / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args()
    run(args.root, args.seeds, args.quick)
