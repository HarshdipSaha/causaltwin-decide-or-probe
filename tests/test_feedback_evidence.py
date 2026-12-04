"""Audit prospective physical commands, comparison accounting and source freeze."""
import json
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parent.parent


def read_evidence():
    path=ROOT/'results/feedback_results.json'
    if not path.exists():pytest.skip('Prospective feedback evidence not complete yet.')
    return (json.loads(path.read_text(encoding='utf-8')),
            json.loads((ROOT/'results/feedback_summary.json').read_text(encoding='utf-8')),
            json.loads((ROOT/'results/feedback_freeze.json').read_text(encoding='utf-8')))


def test_complete_feedback_cohort_and_cluster_accounting_agree():
    raw,report,freeze=read_evidence()
    assert report['status']=='complete'
    assert len(raw)==report['requested_incidents']==freeze['count']
    assert [r['seed'] for r in raw]==list(range(freeze['start_seed'],freeze['start_seed']+freeze['count']))
    for policy,summary in report['policies'].items():
        incident_risks=[]
        for record in raw:
            rows=[r for r in record.get('rows',[]) if r['policy']==policy]
            expected=record['requested_branches']
            missing=max(0,expected-len(rows))
            incident_risks.append((sum(r.get('p_fail',1.) for r in rows)+missing)/expected)
        assert summary['operational_risk_error_as_failure']['mean']==pytest.approx(np.mean(incident_risks))


def test_actual_commands_remain_anchored_and_guarded_prefix_matches_incumbent():
    raw,_,_=read_evidence()
    for record in raw:
        good=[r for r in record.get('rows',[]) if 'error' not in r]
        for row in good:
            assert 0<row['elapsed']<=min(2,row['horizon'])
            for stage in ['initial','final']:
                fix=row[stage+'_fix'];command=row[stage+'_forced_absolute']
                if fix is None:assert command is None
                else:
                    assert command=={fix[0]:pytest.approx(row['original_base'][fix[0]]+fix[1])}
                    assert 0<fix[1]<=3.6+1e-12
            if row['failed_prefix']:
                assert row['p_fail']==1 and row['kind']=='FAILED_PREFIX'
            if row['policy']=='guarded':
                baseline=next(r for r in good if r['policy']=='robust_immediate' and r['branch']==row['branch'])
                assert row['transcript']==baseline['transcript']
                if not row['changed'] and not row['failed_prefix']:
                    assert row['final_forced_absolute']==row['initial_forced_absolute']


def test_frozen_feedback_source_and_method_remain_unchanged():
    from scripts.eval_feedback import source_hashes
    _,_,freeze=read_evidence()
    assert source_hashes()==freeze['source_sha256']
    assert freeze['feedback_config']['risk_bound']=='bernstein'
