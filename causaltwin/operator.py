"""Deterministic operator context from model evidence; never dispatches plant actions.

This layer explains the existing verdict. It does not change numerical decisions,
calibrate probabilities, or consume hidden outcomes from a simulation replay.
"""
from math import isfinite

EXPLANATION_VERSION = 'operator-review-v1'
LEVERS = {'u_chw': 'chilled-water cooling', 'u_pump': 'pump cooling', 'u_air': 'air cooling'}


def explain_incident(result):
    """Return JSON-ready next steps and auditable reasons for a cooling incident.

    Input is the public observation-analysis contract (including per-world action
    risks). Only model evidence is read, even when a caller supplies hidden truth.
    Human approval and site-specific emergency procedures remain external.
    """
    worlds, actions = result['worlds'], result['actions']
    weights = [float(w['weight']) for w in worlds]
    if (not weights or any(not isfinite(w) or w < 0 for w in weights)
            or abs(sum(weights) - 1) > 1e-5):
        raise ValueError('World weights must be finite, nonnegative and normalized.')
    cutoff = float(result.get('min_world_weight', .05))
    checked = [i for i, w in enumerate(weights) if w >= cutoff] or list(range(len(worlds)))
    cfg = result.get('cfg', {})
    max_weighted, max_worst = float(cfg.get('max_w', .02)), float(cfg.get('max_worst', .05))
    no_harm = .05  # frozen cooling policy's per-world risk-increase threshold
    fix = list(result['fix']) if result.get('fix') is not None else None
    kind = result['kind']
    ready = result.get('readiness', {'status': 'NOT_EVALUATED', 'reason': 'No held-out forecast audit supplied.'})
    support = result.get('support', {})
    baseline = next((a for a in actions if a['fix'] is None), None)
    if baseline is None:
        raise ValueError('A no-change baseline is required to explain model harm checks.')
    for action in actions:
        risks = action['world_risks']
        if (len(risks) != len(worlds)
                or any(not isfinite(float(p)) or not 0 <= p <= 1 for p in risks)
                or any(not isfinite(float(action[k])) or not 0 <= action[k] <= 1 for k in ('risk', 'worst'))):
            raise ValueError('Every action must contain finite probabilities for every world.')
    model_risk, worst_risk = float(result['model_risk']), float(result['worst_checked_risk'])
    if any(not isfinite(p) or not 0 <= p <= 1 for p in [model_risk, worst_risk]):
        raise ValueError('Recommendation risks must be finite probabilities.')

    alternatives = []
    for action in actions:
        action_fix = list(action['fix']) if action['fix'] is not None else None
        if action_fix == fix:
            continue
        risks = action['world_risks']
        increases = [float(risks[i] - baseline['world_risks'][i]) for i in checked]
        harm_worlds = [worlds[i]['name'] for i in checked if risks[i] > baseline['world_risks'][i] + no_harm]
        worst = max(float(risks[i]) for i in checked)
        reasons = []
        if action['risk'] > max_weighted:
            reasons.append({'code': 'WEIGHTED_RISK', 'text': f"Weighted model risk {action['risk']:.1%} exceeds {max_weighted:.1%}."})
        if worst > max_worst:
            reasons.append({'code': 'WORST_WORLD_RISK', 'text': f'Worst checked-world model risk {worst:.1%} exceeds {max_worst:.1%}.'})
        if harm_worlds:
            reasons.append({'code': 'MODEL_HARM', 'text': f"Model risk rises by more than {no_harm:.0%} points versus no change in: {', '.join(harm_worlds)}."})
        passed = not reasons
        if passed:
            reasons.append({'code': 'POLICY_NOT_SELECTED', 'text': 'Passes these numerical checks but was not selected by the frozen cost/margin policy or live no-change preference; this does not establish intervention safety.'})
        alternatives.append({'fix': action_fix, 'model_estimated_failure_risk': float(action['risk']),
                             'worst_checked_world_risk': worst, 'model_checks_passed': passed,
                             'max_checked_risk_increase': max(increases), 'harm_worlds': harm_worlds,
                             'reasons': reasons})

    baseline_passes = (baseline['risk'] <= max_weighted
                       and max(baseline['world_risks'][i] for i in checked) <= max_worst)
    current = result.get('latest_rack_deviation')
    if current is not None and (not isfinite(float(current))):
        raise ValueError('Latest rack measurement must be finite.')
    if current is not None and current > 6:
        mode = 'ESCALATE_CURRENT_BREACH'
        instruction = ('The latest measured rack inlet exceeds 32°C. Follow the site incident procedure and '
                       'notify the responsible operator now; a future-risk estimate cannot undo this breach.')
    elif kind == 'DECIDE' and fix:
        mode = 'REVIEW_MODEL_ACTION'
        instruction = (f'Review a {fix[1]:+.2f} effort-unit change to {LEVERS.get(fix[0], fix[0])} with the '
                       'responsible operator. Confirm site limits, actuator direction and rollback before any authorized change.')
    elif kind == 'ABSTAIN' and baseline_passes:
        mode = 'HOLD_AND_MONITOR'
        instruction = ('No new model-directed change is justified because the no-change model risk passes the thresholds. '
                       'Continue existing site controls and monitoring; escalate if readings worsen or a site limit is reached.')
    else:
        mode = 'ESCALATE_AND_INVESTIGATE'
        instruction = ('Use the site incident procedure and ask the responsible operator to assess stabilization options. '
                       'The model provides insufficient support to execute its candidate; gather the evidence below before reconsidering it.')

    limitations = [
        'These are uncalibrated model-estimated failure probabilities, not measured intervention safety.',
        'Rival fitted worlds share a limited model family; omitted mechanisms and confounding can make them agree and all be wrong.',
        'Monte Carlo point estimates, including zero observed failures, are not confidence guarantees.',
        'Forecast readiness concerns observational forecasts only; passing does not validate causal effects.',
        'Worst-world and no-harm checks omit worlds below the weight cutoff unless none reaches it; every world enters weighted risk.',
    ]
    if support.get('context_outside_range'):
        limitations.append('Current signals outside observed ranges: ' + ', '.join(support['context_outside_range']) + '.')
    if support.get('command_within_range') is False:
        limitations.append('The proposed absolute actuator command leaves its observed training range.')
    evidence = [
        {'code': 'INTERVENTION_VALIDATION',
         'evidence': 'Independent site-specific intervention records or an operator-approved controlled test with a safe rollback and measured actuator response.',
         'decision_change': 'Could validate or falsify the predicted direction and distinguish rival worlds; requires a new fit and review, not automatic approval.'},
        {'code': 'SITE_CONSTRAINTS',
         'evidence': 'Verified sensor units/cadence, actuator direction, current equipment limits, maintenance state, and site escalation/rollback procedure.',
         'decision_change': 'A mismatch invalidates the proposed command and requires correcting assumptions before reanalysis.'},
    ]
    if ready['status'] != 'CHECKED':
        evidence.append({'code': 'FORECAST_AUDIT',
                         'evidence': 'Enough recent observations from the current regime for chronological held-out forecast checks against persistence and the declared coverage rule.',
                         'decision_change': 'Could remove the observational readiness restriction; cannot establish intervention safety.'})
    else:
        evidence.append({'code': 'FORECAST_DRIFT',
                         'evidence': 'New rack/sensor observations that depart from held-out forecast behavior or indicate a maintenance/regime change.',
                         'decision_change': 'Would trigger withdrawal of reliance on this fit and reanalysis of the new regime.'})
    if ready['status'] == 'OUT_OF_SUPPORT' or support.get('command_within_range') is False or support.get('context_outside_range'):
        evidence.append({'code': 'OPERATING_SUPPORT',
                         'evidence': 'Representative current-regime logs covering the current load and intended absolute actuator setting, plus joint/interventional support review.',
                         'decision_change': 'Could reduce extrapolation concerns; being inside marginal min/max ranges alone does not establish causal overlap.'})
    return {
        'schema_version': EXPLANATION_VERSION,
        'original_verdict': {'numerical': result.get('raw_model_kind', kind), 'displayed': kind},
        'recommended_action': {'mode': mode, 'fix': fix, 'instruction': instruction, 'execution_authorized': False},
        'assumptions': [
            'The documented cooling topology applies; rack nominal is 26°C and the modeled threshold is 32°C.',
            'Rows represent ordered one-minute observations; sensors and controls use the declared units.',
            'Positive effort means more cooling; operating range is 12 effort units, subject to stricter site equipment limits.',
            'The fitted current regime and modeled disturbances remain relevant over the 30-minute horizon.',
            'The candidate set and retained worlds do not cover every possible operational action or causal mechanism.',
        ],
        'rejected_alternatives': alternatives,
        'uncertainty': {
            'model_estimated_failure_risk': model_risk, 'worst_checked_world_risk': worst_risk,
            'empirical_intervention_safety': {'available': False, 'reason': 'No field counterfactual or intervention-safety measurement is established by this explanation.'},
            'forecast_readiness': {'status': ready['status'], 'scope': 'observational forecasts only', 'reason': ready.get('reason', '')},
            'checked_worlds': [worlds[i]['name'] for i in checked], 'world_weight_cutoff': cutoff,
            'thresholds': {'weighted_model_risk': max_weighted, 'worst_checked_world_risk': max_worst,
                           'max_checked_world_risk_increase': no_harm},
            'simulation_paths_per_world': result.get('simulation_paths_per_world'), 'limitations': limitations,
        },
        'evidence_that_would_change_recommendation': evidence,
        'monitoring': {
            'cadence_minutes': 1, 'horizon_minutes': 30,
            'signals': ['rk', 's_chw', 's_pump', 's_air', 'load', 'u_chw', 'u_pump', 'u_air'],
            'instructions': [
                'Verify actual rack and local sensor readings and achieved actuator settings at each one-minute sample; follow faster site monitoring if required.',
                'Record command, time, equipment limits and measured response. Compare with predictions; a mean trajectory is not a prediction interval.',
                'Reassess at each sample and after any load, maintenance or equipment change; do not wait for the 30-minute horizon to escalate.',
            ],
        },
        'escalation': {
            'owner': 'Responsible site operator / facilities incident lead (site must supply contact).',
            'triggers': [
                'Rack inlet exceeds 32°C (rk > 6 deviation), or any stricter site limit/alarm is reached.',
                'Temperature keeps rising, actuator response is missing/reversed, or observed behavior disagrees materially with the fitted model.',
                'Sensor data is stale/missing, operating support is violated, or no reviewed action is available before the site deadline.',
            ],
            'instructions': 'Follow the existing site incident and stabilization procedure. If a reviewed change worsens readings, use the preapproved rollback only when safe and notify the incident lead. The app cannot specify a universally safe fallback setpoint.',
        },
        'operator_review': {'status': 'PENDING_REAL_HUMAN_REVIEW', 'feedback_recorded': False,
                            'instruction': 'Record a real participant review with consent; no operator feedback has been supplied or inferred.'},
    }
