"""Independent accounting checks for the prospective raw trajectory evidence."""
import json
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parent.parent


def evidence():
    if not (ROOT/'results/trajectory_results.json').exists():
        pytest.skip('Prospective study has not completed; no partial run is evidence.')
    return (json.loads((ROOT/'results/trajectory_results.json').read_text(encoding='utf-8')),
            json.loads((ROOT/'results/trajectory_summary.json').read_text(encoding='utf-8')),
            json.loads((ROOT/'results/trajectory_freeze.json').read_text(encoding='utf-8')))


def test_prospective_cohort_and_operational_risk_match_raw_incident_clusters():
    raw,report,freeze=evidence()
    assert report['status']=='complete'
    assert report['requested_incidents']==len(raw)==freeze['count']
    assert [r['seed'] for r in raw]==list(range(freeze['start_seed'],freeze['start_seed']+freeze['count']))
    assert report['generator_exclusions']==sum(bool(r.get('excluded')) for r in raw)
    for policy,s in report['policies'].items():
        risks=[]
        for incident in raw:
            rows=[r for r in incident.get('rows',[]) if r['policy']==policy]
            risks.append(np.mean([r.get('p_fail',1.) for r in rows]) if rows else 1.)
        assert s['operational_risk_error_as_failure']['mean']==pytest.approx(np.mean(risks))


def test_failed_prefix_absorbs_risk_and_matched_map_uses_exact_transcript():
    raw,_,freeze=evidence()
    for incident in raw:
        good=[r for r in incident.get('rows',[]) if 'error' not in r]
        for row in good:
            assert not any(k.startswith('_') for k in row)
            assert row['elapsed']==sum(t['duration'] for t in row['transcript'])
            assert row['elapsed']<row['horizon']
            if row['failed_probe']:
                assert row['p_fail']==1 and row['kind']=='FAILED_PREFIX'
            if row['policy']=='matched_map':
                source=next(r for r in good if r['policy']=='full' and r['branch']==row['branch'])
                assert row['transcript']==source['transcript']
                assert row['probe_cost']==source['probe_cost']
                assert row['failed_probe']==source['failed_probe']
                assert row['elapsed']==source['elapsed']


def test_source_blobs_still_match_frozen_protocol():
    from scripts.eval_reliability import hashes
    _,_,freeze=evidence()
    assert hashes()==freeze['source_sha256']
