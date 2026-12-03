import numpy as np
import pandas as pd
import pytest

from causaltwin.readiness import audit_plan, support_check, weighted_bands
from causaltwin.plant import NODES


def frame(n=900):
    return pd.DataFrame(np.random.default_rng(4).normal(size=(n,len(NODES))),columns=NODES)


def test_holdout_is_disjoint_and_does_not_consume_short_training_prefix():
    plan=audit_plan(frame())
    assert plan['train_end'] == 720
    assert plan['starts'] == list(range(720,900,30))
    assert audit_plan(frame(400))['available'] is False


def test_recent_maintenance_without_training_support_cannot_pass_audit():
    f=frame()
    f['ev_maint']=[0]*650+[1]*250
    assert not audit_plan(f)['available']


def test_mixture_quantiles_use_world_weights_instead_of_counting_worlds_equally():
    # world 0 has 99% weight; its two trajectories are near zero
    paths=np.array([[[0.,0.],[1.,1.]],[[100.,100.],[101.,101.]]])
    lo,hi=weighted_bands(paths,np.array([.99,.01]))
    assert np.all(lo == 0)
    assert np.all(hi == 1)


def test_support_flags_absolute_command_and_current_context():
    f=frame()
    latest=f.iloc[-1].copy()
    good=support_check(f,latest,('u_chw',0.0,0.0))
    assert good['within_observed_range']
    latest['load']=1000
    bad=support_check(f,latest,('u_chw',1000,0))
    assert not bad['within_observed_range']
    assert 'load' in bad['context_outside_range']
    assert not bad['command_within_range']
