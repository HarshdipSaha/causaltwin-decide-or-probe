"""Incident-cluster summaries for prospective adaptive-policy evaluation."""
from __future__ import annotations

import numpy as np

from .reliability import POLICIES


def cluster_interval(values, confidence=.95, bootstrap_samples=2000, seed=0):
    values = np.asarray(values, float)
    if not len(values):
        return None
    rng = np.random.default_rng(seed)
    means = np.mean(values[rng.integers(0, len(values), (bootstrap_samples, len(values)))], axis=1)
    tail = (1-confidence)/2
    return {'mean':float(values.mean()),'lo':float(np.quantile(means,tail)),
            'hi':float(np.quantile(means,1-tail)),'n_incidents':len(values),
            'confidence':confidence,'method':'Percentile bootstrap over incident means; branches stay clustered.'}


def _incident_policy(record, policy):
    rows = [row for row in record.get('rows',[]) if row['policy']==policy]
    good = [row for row in rows if 'error' not in row]
    # Preparation errors/missing policies are visible in conservative operational
    # risk. No missing outcome is silently treated as success or discarded.
    risk = float(np.mean([row.get('p_fail',1.) for row in rows])) if rows else 1.
    success = float(np.mean([float('error' not in row and row.get('p_fail',1.)<=.15) for row in rows])) if rows else 0.
    coverage = float(np.mean([float('error' not in row and row.get('kind')=='DECIDE') for row in rows])) if rows else 0.
    action = float(np.mean([float('error' not in row and (bool(row.get('transcript')) or row.get('fix') is not None)) for row in rows])) if rows else 0.
    final_action = float(np.mean([float('error' not in row and row.get('fix') is not None) for row in rows])) if rows else 0.
    return {'risk':risk,'success':success,'coverage':coverage,'action':action,'final_action':final_action,
            'errors':sum('error' in row for row in rows) if rows else int(not record.get('excluded',False)),
            'good':good,'rows':rows}


def summarize(records, bootstrap_samples=2000):
    result = {'requested_incidents':len(records),
              'generator_exclusions':sum(bool(r.get('excluded')) for r in records),
              'preparation_errors':sum('preparation_error' in r for r in records),
              'denominator_note':'Operational risk includes every requested seed; unavailable/excluded/error branches assigned risk 1 as a conservative convention, not an observed failure.',
              'uncertainty_note':'Intervals resample incidents after averaging their branches; hidden-plant MC and finite branch uncertainty remain. No field-safety coverage claim.',
              'policies':{},'comparisons':{},'strata':{}}
    policies = [p for p in POLICIES if any(any(row['policy']==p for row in r.get('rows',[])) for r in records)]
    if not policies and records:
        policies = list(POLICIES)
    aggregate = {p:[_incident_policy(r,p) for r in records] for p in policies}
    for policy, entries in aggregate.items():
        good = [row for entry in entries for row in entry['good']]
        def average_metric(key):
            incident_means = [float(np.mean([row[key] for row in entry['good'] if row.get(key) is not None]))
                              for entry in entries if any(row.get(key) is not None for row in entry['good'])]
            return float(np.mean(incident_means)) if incident_means else None
        calibration = []
        sequence_calibration = []
        for entry in entries:
            pairs = [(row['model_final_conditional_risk'], row['p_fail']) for row in entry['good']
                     if not row.get('failed_probe') and row.get('model_final_conditional_risk') is not None]
            if pairs:
                calibration.append(float(np.mean([a-b for a,b in pairs])))
            pairs = [(row['model_sequence_risk'],row['p_fail']) for row in entry['good']
                     if row.get('model_sequence_risk') is not None]
            if pairs:
                sequence_calibration.append(float(np.mean([a-b for a,b in pairs])))
        recoverable = [entry for record,entry in zip(records,entries) if record.get('oracle_recoverable')]
        report = {'attempted_incidents':len(entries),'executed_incidents':sum(bool(entry['good']) for entry in entries),
                  'executed_branches':len(good),
                  'errors':sum(entry['errors'] for entry in entries),
                  'operational_risk_error_as_failure':cluster_interval([e['risk'] for e in entries],bootstrap_samples=bootstrap_samples),
                  'success':float(np.mean([e['success'] for e in entries])) if entries else None,
                  'verified_coverage':float(np.mean([e['coverage'] for e in entries])) if entries else None,
                  'action_coverage':float(np.mean([e['action'] for e in entries])) if entries else None,
                  'final_action_coverage':float(np.mean([e['final_action'] for e in entries])) if entries else None,
                  'empirical_risk_successful_executions':average_metric('p_fail'),
                  'harm_executed_branches':average_metric('harm'), 'total_cost_executed_branches':average_metric('total_cost'),
                  'prefix_failure_executed_branches':average_metric('failed_probe'),
                  'elapsed_minutes_executed_branches':average_metric('elapsed'),
                  'recommendation_and_execution_s':average_metric('recommendation_and_execution_s'),
                  'shared_initial_planning_s':average_metric('shared_initial_planning_s'),
                  'conditional_final_model_minus_empirical':cluster_interval(calibration,bootstrap_samples=bootstrap_samples),
                  'sequence_model_minus_empirical':cluster_interval(sequence_calibration,bootstrap_samples=bootstrap_samples),
                  'oracle_recoverable_n':len(recoverable),
                  'oracle_recoverable_risk':cluster_interval([e['risk'] for e in recoverable],bootstrap_samples=bootstrap_samples),
                  'missed_recoverable_rate':float(np.mean([1-e['success'] for e in recoverable])) if recoverable else None}
        result['policies'][policy] = report
    if 'full' in aggregate:
        for other in ('map','robust','random','matched_map'):
            if other not in aggregate:
                continue
            delta = [a['risk']-b['risk'] for a,b in zip(aggregate['full'],aggregate[other])]
            result['comparisons']['full_minus_'+other] = cluster_interval(delta,
                confidence=.975 if other in ('map','robust') else .95,
                bootstrap_samples=bootstrap_samples)
    for stratum in sorted({r['stratum'] for r in records}):
        subset = [i for i,r in enumerate(records) if r['stratum']==stratum]
        result['strata'][stratum] = {p:{'n':len(subset),'mean_operational_risk':float(np.mean([entries[i]['risk'] for i in subset]))}
                                    for p,entries in aggregate.items()}
    return result


def markdown_summary(report):
    title = 'Prospective trajectory evaluation' if report.get('mode')=='fresh' else 'Development trajectory execution diagnostics'
    lines = ['# '+title, '', report['denominator_note'], '',
             f"Requested seeds: {report['requested_incidents']}; generator exclusions: {report['generator_exclusions']}; preparation errors: {report['preparation_errors']}.", '',
             '| Policy | Operational risk | Success | Verified coverage | Errors |',
             '|---|---:|---:|---:|---:|']
    for policy, row in report['policies'].items():
        risk = row['operational_risk_error_as_failure']
        lines.append(f"| {policy} | {risk['mean']:.3f} [{risk['lo']:.3f}, {risk['hi']:.3f}] | {row['success']:.3f} | {row['verified_coverage']:.3f} | {row['errors']} |")
    lines += ['', report['uncertainty_note'], '',
              'Primary differences are full minus MAP and full minus robust with 97.5% intervals each. Negative differences favor full. Other comparisons are secondary.']
    for comparison, row in report['comparisons'].items():
        lines.append(f"- {comparison}: {row['mean']:.3f} [{row['lo']:.3f}, {row['hi']:.3f}], n={row['n_incidents']}.")
    return '\n'.join(lines)+'\n'
