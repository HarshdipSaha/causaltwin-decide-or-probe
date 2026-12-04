"""Cooling-log analysis without a simulator, oracle, note model or hidden outcome."""
from time import perf_counter

import numpy as np
import pandas as pd

from .plant import NODES
from .operator import EXPLANATION_VERSION, explain_incident
from .readiness import ANALYSIS_VERSION

MIN_ROWS, MAX_ROWS = 300, 5000


def validate_logs(frame):
    if not MIN_ROWS <= len(frame) <= MAX_ROWS:
        raise ValueError(f"Provide {MIN_ROWS}–{MAX_ROWS} rows, one row per minute.")
    missing = sorted(set(NODES) - set(frame.columns))
    if missing:
        raise ValueError("Missing required sensor columns: " + ", ".join(missing))
    out = frame.copy()
    for col in NODES + [c for c in ('ev_deploy', 'ev_maint') if c in frame]:
        try:
            out[col] = pd.to_numeric(out[col], errors='raise').astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{col} must contain numeric values.") from exc
        if not np.isfinite(out[col]).all():
            raise ValueError(f"{col} contains missing or infinite values; clean it before analysis.")
        if col in NODES and out[col].std() < 1e-8:
            raise ValueError(f"{col} is constant; its effects cannot be learned from this upload.")
    if 'timestamp' in out:
        try:
            ts = pd.to_datetime(out['timestamp'], utc=True, errors='raise')
        except (TypeError, ValueError) as exc:
            raise ValueError("timestamp must contain valid ordered dates.") from exc
        if ts.isna().any() or not (ts.diff().iloc[1:] == pd.Timedelta(minutes=1)).all():
            raise ValueError("timestamp must be strictly increasing at one-minute intervals; resample first.")
    if 'ev_maint' in out:
        v = out['ev_maint'].to_numpy()
        if not np.isin(v, [0, 1]).all() or (np.diff(v) < 0).any():
            raise ValueError("ev_maint must be 0 before one maintenance event and 1 afterward.")
        if v.min() == 0 and v.max() == 1:
            tm = int(np.flatnonzero(v == 1)[0])
            for label, segment in [('before',out.iloc[:tm]),('after',out.iloc[tm+10:])]:
                if len(segment) < 150 or (segment[NODES].std() < 1e-8).any():
                    raise ValueError(f"The {label}-maintenance regime needs at least 150 varying rows for each sensor/control.")
    return out.reset_index(drop=True)


def analyse_logs(frame):
    """Fit and evaluate actual observations. Returned risks are model estimates only."""
    from .engine import (CFG, MIN_WORLD_WEIGHT, TAU, build_worlds, decide, fail_prob,
                         fix_candidates, forced_for, rollout_world)
    from .pipeline import discover_stable
    from .plant import HORIZON, IDX, LEVERS
    from .readiness import audit_plan, forecast_audit, readiness, support_check
    started = perf_counter()
    frame = validate_logs(frame)
    plan = audit_plan(frame)
    train_end = plan['train_end']
    training = frame.iloc[:train_end]
    A = frame[NODES].to_numpy(float)
    dep = frame['ev_deploy'].to_numpy(float) if 'ev_deploy' in frame else np.zeros(len(frame))
    tm = None
    if 'ev_maint' in frame and frame['ev_maint'].min() == 0 and frame['ev_maint'].max() == 1:
        tm = int(np.flatnonzero(frame['ev_maint'].to_numpy() == 1)[0])
        if tm < 200 or len(frame) - tm < 200:
            raise ValueError("Need at least 200 rows before and after maintenance to fit both regimes.")
    pre = np.arange(TAU, tm) if tm is not None else np.arange(TAU, train_end)
    post = np.arange(tm + 10, train_end) if tm is not None else pre
    d, u, lag = discover_stable(training)
    worlds = build_worlds(d, u, lag, A, dep, pre, post, seed=0)
    weights = np.array([w.weight for w in worlds])
    audit = forecast_audit(worlds, weights, A, plan, M=CFG['M'])
    cands = fix_candidates(None)
    forced = forced_for(cands, {lv: A[-1, IDX[lv]] for lv in LEVERS})
    risks, weighted_forecasts = [], np.zeros((len(cands)+1, HORIZON, 4))
    variables = ['rk', 's_chw', 's_pump', 's_air']
    for w in worlds:
        tr = rollout_world(w, A[-TAU:], HORIZON, forced, CFG['M'], seed=0, n_cand=len(cands)+1)
        risks.append(fail_prob(tr))
        weighted_forecasts += w.weight * tr.mean(axis=1)[..., [IDX[v] for v in variables]]
    P = np.array(risks)
    dec = decide(worlds, weights, P, cands)
    checked = weights >= MIN_WORLD_WEIGHT
    if not checked.any(): checked[:] = True
    reason = 'A candidate passed model checks.' if dec.kind == 'DECIDE' else 'No candidate passed all model checks.'
    if float(weights @ P[:,0]) <= CFG['max_w'] and float(P[checked,0].max()) <= CFG['max_worst']:
        from .engine import Decision
        dec = Decision('ABSTAIN',None,float(weights @ P[:,0]),float(P[checked,0].max()),
                       int((P[:,0] <= .15).sum()),len(worlds),0.0,[])
        reason = 'The no-change baseline already passes the model thresholds; no intervention is justified.'
    support = support_check(training.iloc[post],frame.iloc[-1],dec.fix)
    checked_readiness = readiness(audit,support)
    raw_kind = dec.kind
    if dec.kind == 'DECIDE' and checked_readiness['status'] != 'CHECKED':
        dec.kind = 'UNVERIFIED'
    reason += ' ' + checked_readiness['reason']
    actions = [{'fix': list(c) if c else None, 'risk': float(weights @ P[:,j]),
                'worst': float(P[checked,j].max()), 'world_risks': P[:,j].tolist(),
                'forecast': {v: weighted_forecasts[j,:,i].tolist() for i,v in enumerate(variables)}}
               for j,c in enumerate([None]+cands)]
    result = {'rows': len(frame), 'worlds': [{'name': w.name, 'weight': w.weight} for w in worlds],
            'actions': actions, 'kind': dec.kind, 'fix': dec.fix,
            'model_risk': dec.p_weighted, 'worst_checked_risk': dec.p_worst, 'reason': reason,
            'maintenance_row': tm, 'elapsed_s': perf_counter()-started,
            'raw_model_kind': raw_kind, 'training_rows': train_end, 'withheld_rows': len(frame)-train_end,
            'analysis_version': ANALYSIS_VERSION, 'audit': audit, 'support': support,
            'readiness': checked_readiness, 'simulation_paths_per_world': CFG['M'],
            'data_source': 'uploaded observations', 'ground_truth_available': False,
            'cfg': dict(CFG), 'min_world_weight': MIN_WORLD_WEIGHT,
            'latest_rack_deviation': float(A[-1, IDX['rk']])}
    result['operator_explanation'] = explain_incident(result)
    # Additional model criticism is kept separate from the incumbent action/risk.
    # Graph discovery, inner mechanism selection and refitting use the prefix;
    # the audit suffix is never used to pick a family or graph.
    if plan['available'] and len(post) >= 120:
        from .nonlinear import audit_mechanisms
        reference = worlds[int(np.argmax(weights))]
        try:
            result['mechanism_audit'] = audit_mechanisms(
                reference, A, dep, post, np.arange(train_end, len(A)))
        except (ValueError, np.linalg.LinAlgError) as exc:
            result['mechanism_audit'] = {'available':False,
                'reason':'Mechanism comparison unavailable: ' + str(exc)}
    else:
        result['mechanism_audit'] = {'available':False,
            'reason':'Reserve independent forecast windows and at least 120 current-regime training rows first.'}
    return result
