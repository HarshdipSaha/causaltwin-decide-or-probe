"""Versioned policy execution and hidden-plant evaluation, separate from planning.

Only plan_policy is a planner entry point: it receives fitted worlds and observed
rows, never a Scenario or Plant. Hidden state is confined to execution/scoring.
"""
from __future__ import annotations

from copy import deepcopy
from time import perf_counter

import numpy as np

from .confidence import binomial_upper, inflate_worlds, update_weights
from .engine import TAU
from .plant import FAIL_DEV, IDX, LEVER_COST, make_scenario
from .pipeline import CANDS, prepare
from .trajectory import TrajectoryConfig, action_forecast, select_trajectory

POLICIES = ('full', 'map', 'robust', 'random', 'matched_map')
VERSION = 'trajectory-execution-v1'
STRATA = ('low_ambiguity', 'high_ambiguity', 'latent_confounding', 'changed_short_deadline')


def plan_policy(worlds, weights, history, candidates, horizon, config, seed, random_probe=False):
    """Observation-only boundary, also used by safe random-probe acquisition."""
    return select_trajectory(worlds, weights, history, candidates, horizon=horizon,
                             config=config, seed=seed, initial_prior=weights,
                             random_probe=random_probe)


def _force(history, fix):
    return None if fix is None else {fix[0]: float(history[-1, IDX[fix[0]]] + fix[1])}


def _continuation_score(plant, hist, horizon, fix, seed, samples):
    if horizon < 1:
        raise ValueError('Execution must leave a positive continuation horizon.')
    paths, _ = plant.rollout(hist, horizon, samples, np.random.default_rng(seed),
                            forced=_force(hist[0, :, :9], fix))
    failed = (paths[:, :, IDX['rk']] > FAIL_DEV).any(axis=1)
    count = int(failed.sum())
    return float(failed.mean()), binomial_upper(count, samples), bool(failed[0])


def execute_policy(prep, seed, policy, config=None, horizon=30, execution_seed=None,
                   candidates=None, score_samples=160, selected=None, source=None):
    """Execute one observation branch, then independently score its continuation.

    A branch risk is 1 after any prefix failure; otherwise it is continuation
    Monte Carlo risk. Average independent branches to estimate adaptive risk.
    _endpoint_hist is private execution state and must be stripped for export.
    """
    if policy not in POLICIES:
        raise ValueError(f'Unknown policy: {policy}')
    if horizon < 1 or score_samples < 1:
        raise ValueError('Positive horizon and scoring sample count required.')
    if policy == 'matched_map' and source is None:
        raise ValueError('Matched MAP requires the full policy execution transcript.')
    started = perf_counter()
    config = config or TrajectoryConfig()
    candidates = CANDS if candidates is None else candidates
    worlds = inflate_worlds(prep.worlds, config.residual_scale)
    prior = np.asarray([w.weight for w in worlds], float)
    prior /= prior.sum()
    weights = prior.copy()
    history = np.asarray(prep.A[-TAU-1:], float).copy()
    hidden_hist = prep.sc.hist.copy()
    execution_seed = seed * 100003 + 701 if execution_seed is None else execution_seed
    transcript = []
    elapsed = 0
    prefix_failed = False
    probe_cost = 0.
    model_sequence = None
    alternatives = []
    if policy == 'matched_map':
        transcript = deepcopy(source['transcript'])
        hidden_hist = source['_endpoint_hist'].copy()
        elapsed = source['elapsed']
        prefix_failed = source['failed_probe']
        probe_cost = source['probe_cost']
        mode = source['mode']
        for entry in transcript:
            path = np.asarray(entry['observations'], float)
            weights = update_weights(worlds, weights, prior, history, path,
                                     set(entry['forced_absolute']), config.temperature,
                                     config.log_bf_limit)
            history = np.vstack([history, path])[-TAU-1:]
    elif policy in ('full', 'random'):
        if selected is None:
            planning = plan_policy(worlds, weights, history, candidates, horizon,
                                   config, seed, random_probe=policy == 'random')
            selected = planning['selected']
            alternatives = planning['alternatives']
        mode = selected['mode']
        model_sequence = selected.get('risk')
        if mode in ('probe', 'stabilize_probe'):
            lever, step, duration = selected['probe']
            duration = int(duration)
            if not 0 < duration < horizon:
                raise ValueError('Probe duration must leave a positive remaining horizon.')
            forced = {lever: float(history[-1, IDX[lever]] + step)}
            stabilize = selected.get('stabilization')
            if stabilize is not None:
                if stabilize[0] == lever:
                    raise ValueError('Stabilization and probe cannot force the same lever.')
                forced.update(_force(history, stabilize))
            prefix, hidden_hist = prep.sc.plant.rollout(hidden_hist, duration, 1,
                                      np.random.default_rng(execution_seed), forced=forced)
            path = prefix[0, :, :9]
            prefix_failed = bool((path[:, IDX['rk']] > FAIL_DEV).any())
            elapsed = duration
            # Full stabilization action charge, matching the selector's accounting.
            probe_cost = float(selected.get('probe_cost',
                .04 * duration + .02 * abs(step) * LEVER_COST[lever] * duration
                + (0. if stabilize is None else stabilize[2])))
            transcript = [{'forced_absolute': forced, 'observations': path.tolist(),
                           'duration': duration, 'execution_seed': execution_seed,
                           'prefix_failed': prefix_failed}]
            weights = update_weights(worlds, weights, prior, history, path, set(forced),
                                     config.temperature, config.log_bf_limit)
            history = np.vstack([history, path])[-TAU-1:]
    else:
        mode = 'immediate'

    final_risk = final_upper = None
    fix = None
    kind = 'FAILED_PREFIX' if prefix_failed else 'ABSTAIN'
    final_worlds = worlds
    final_weights = weights
    if policy in ('map', 'matched_map'):
        index = int(np.argmax(weights))
        final_worlds, final_weights = [worlds[index]], np.array([1.])
    released_nodes = set(transcript[-1]['forced_absolute']) if transcript else set()
    release_context = {'history':np.asarray(prep.A[-TAU-1:],float).copy(),
                       'duration':elapsed} if transcript else None
    if not prefix_failed:
        if mode == 'escalate' and policy in ('full', 'random'):
            # Escalation has no assumed human rescue. Score unattended evolution.
            kind = 'ABSTAIN'
            _, final_risk, final_upper = action_forecast(worlds, weights, history, [],
                horizon - elapsed, config, seed if elapsed == 0 else seed + 733,
                validate=True, released_nodes=released_nodes, release_context=release_context)
        elif selected is not None and mode == 'immediate' and policy in ('full', 'random'):
            fix, kind = selected.get('fix'), selected.get('kind', 'UNVERIFIED')
            final_risk, final_upper = selected.get('risk'), selected.get('mc_upper')
        else:
            decision, final_risk, final_upper = action_forecast(final_worlds, final_weights,
                history, candidates, horizon - elapsed, config, seed if elapsed == 0 else seed + 733,
                validate=True, released_nodes=released_nodes, release_context=release_context)
            fix, kind = decision.fix, decision.kind
        risk, empirical_upper, realized = _continuation_score(prep.sc.plant, hidden_hist,
            horizon - elapsed, fix, execution_seed + 99001, score_samples)
    else:
        risk, empirical_upper, realized = 1., 1., True
    fix_cost = 0. if fix is None else float(fix[2])
    # Parent incident processing fills the common no-action reference and harm.
    return {'policy': policy, 'seed': seed, 'version': VERSION, 'mode': mode, 'kind': kind,
            'horizon': horizon, 'elapsed': elapsed, 'failed_probe': prefix_failed,
            'fix': None if fix is None else list(fix), 'fix_cost': fix_cost,
            'probe_cost': probe_cost, 'total_cost': probe_cost + fix_cost,
            'p_fail': risk, 'realized_failure': realized,
            'model_sequence_risk': model_sequence,
            'model_final_conditional_risk': final_risk, 'model_final_mc_upper': final_upper,
            'empirical_continuation_mc_upper': empirical_upper,
            'weights': weights.tolist(), 'transcript': transcript,
            'alternatives': alternatives, 'recommendation_and_execution_s': perf_counter() - started,
            'uncertainty_scope': {'model_sequence_risk': 'Fitted-world sequence estimate; sparse nested Monte Carlo.',
                'weights': 'Tempered model-family posterior; not true-world coverage.',
                'model_final_mc_upper': 'One-sided 95% conditional fitted-model Monte Carlo bound.',
                'empirical_continuation_mc_upper': 'One-sided 95% hidden-plant continuation MC bound; not full-policy or field guarantee.'},
            '_endpoint_hist': hidden_hist}


def public_row(row):
    return {key: value for key, value in row.items() if not key.startswith('_')}


def scenario_for_stratum(seed, stratum):
    if stratum not in STRATA:
        raise ValueError(f'Unknown stratum: {stratum}')
    scenario = make_scenario(seed, ambiguity=0 if stratum == STRATA[0] else 3,
                             extra_conf=stratum in STRATA[2:])
    horizon = 10 if stratum == STRATA[3] else 30
    if stratum == STRATA[3]:
        # Unannounced second mechanism change AFTER the observed history. Its
        # hidden identity/magnitude is never passed to the planner.
        scenario.plant.maint_scale['chiller'] *= .5
        scenario.plant.maint_scale['pump'] *= .7
    return scenario, horizon


def evaluate_incident(seed, stratum, config=None, branches=4, score_samples=160,
                      policies=POLICIES):
    if branches < 1:
        raise ValueError('At least one execution branch required.')
    started = perf_counter()
    result = {'seed': seed, 'stratum': stratum, 'rows': [], 'requested_branches': branches}
    try:
        scenario, horizon = scenario_for_stratum(seed, stratum)
        result['horizon'] = horizon
        if not scenario.ok:
            result.update(excluded=True, reason='Incident generator did not meet its dangerous-incident eligibility rule.')
            return result
        prepared = prepare(scenario, seed)
        baseline, _, _ = _continuation_score(scenario.plant, scenario.hist, horizon, None,
                                            seed * 100003 + 600, score_samples)
        # Evaluation-only recoverability within declared one-lever positive grid.
        oracle_risks = [_continuation_score(scenario.plant, scenario.hist, horizon, fix,
                         seed * 100003 + 600, score_samples)[0] for fix in CANDS]
        result.update(p_nothing=baseline, oracle_grid_min_risk=min(oracle_risks),
                      oracle_recoverable=min(oracle_risks) <= .15,
                      n_worlds=len(prepared.worlds), preparation_s=perf_counter()-started)
    except Exception as error:
        result.update(preparation_error=type(error).__name__, reason=str(error))
        return result
    config = config or TrajectoryConfig()
    planned = {}
    planning_seconds = {}
    planning_errors = {}
    for policy in policies:
        if policy not in ('full', 'random'):
            continue
        try:
            planning_started = perf_counter()
            worlds = inflate_worlds(prepared.worlds, config.residual_scale)
            weights = np.asarray([w.weight for w in worlds], float)
            weights /= weights.sum()
            planned[policy] = plan_policy(worlds, weights, prepared.A[-TAU-1:], CANDS,
                horizon, config, seed, random_probe=policy == 'random')
            planning_seconds[policy] = perf_counter() - planning_started
        except Exception as error:
            planning_errors[policy] = error
    for branch in range(branches):
        source = None
        execution_seed = seed * 100003 + branch * 1009 + 701
        for policy in policies:
            # Deterministic immediate decisions need one branch; score_samples
            # continuation draws still estimate their stochastic outcome risk.
            if branch and policy in ('map', 'robust'):
                continue
            try:
                if policy in planning_errors:
                    raise planning_errors[policy]
                row = execute_policy(prepared, seed, policy, config, horizon,
                    execution_seed=execution_seed, score_samples=score_samples, source=source,
                    selected=planned[policy]['selected'] if policy in planned else None)
                if policy in planned:
                    row['alternatives'] = planned[policy]['alternatives']
                    row['shared_initial_planning_s'] = planning_seconds[policy]
                row['runtime_scope'] = ('Shared initial acquisition planning recorded separately; execution metric includes hidden-plant scoring. '
                                        'Matched MAP shares acquisition and has no independent planner latency.')
                row.update(branch=branch, harm=row['p_fail'] > baseline + .05,
                           success=row['p_fail'] <= .15)
                if policy == 'full':
                    source = row
                result['rows'].append(public_row(row))
            except Exception as error:
                result['rows'].append({'policy':policy,'branch':branch,'seed':seed,
                                       'error':type(error).__name__,'reason':str(error)})
    result['total_s'] = perf_counter() - started
    return result
