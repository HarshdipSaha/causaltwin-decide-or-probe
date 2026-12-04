import numpy as np
import pytest

from causaltwin.engine import World
from causaltwin.plant import IDX, NODES
from causaltwin.nonlinear import fit_world, residual_state, rollout, audit_mechanisms


def example():
    rng = np.random.default_rng(921)
    a = rng.normal(size=(700, len(NODES)))
    a[:, IDX['u_chw']] *= 3
    a[1:, IDX['s_chw']] = 3*np.tanh(a[:-1, IDX['u_chw']]/3)
    parents = {n: [] for n in NODES}
    parents['s_chw'] = [('u_chw', 1)]
    world = World('example', 'ext', parents, list(NODES), 1.)
    return world, a


def test_nonlinear_world_uses_observed_mechanisms_and_joint_noise():
    graph, a = example()
    world = fit_world(graph, a, np.zeros(len(a)), np.arange(3, 500))
    assert world.models['s_chw'].report()['selected_family'] != 'linear'
    forced = {'u_chw': np.array([0., 9.])}
    paths = rollout(world, a[-4:], 4, forced=forced, M=64, n_cand=2)
    assert paths.shape == (2,64,4,len(NODES))
    np.testing.assert_allclose(paths[1,:,:,IDX['u_chw']], 9.)
    # Lag one: changing the command cannot affect the zone at the same step.
    np.testing.assert_allclose(paths[0,:,0,IDX['s_chw']], paths[1,:,0,IDX['s_chw']])
    assert paths[1,:,1:,IDX['s_chw']].mean() > paths[0,:,1:,IDX['s_chw']].mean()+1
    assert world.innovations.shape[1] == len(NODES)


def test_conditioning_requires_the_lagged_observation_not_wrapped_indexing():
    graph, a = example()
    world = fit_world(graph,a,np.zeros(len(a)),np.arange(3,500))
    with pytest.raises(ValueError, match='history'):
        residual_state(world,a[-1:])
    assert np.isfinite(residual_state(world,a[-4:])).all()


def test_forced_equation_is_replaced_and_context_carry_can_be_explicit():
    graph,a=example()
    world=fit_world(graph,a,np.zeros(len(a)),np.arange(3,500))
    initial=np.zeros((8,len(NODES)))
    tr,end=rollout(world,a[-4:],3,{'u_chw':np.array([10.])},M=8,
                   initial_residual=initial,return_residual=True)
    assert end.shape==(1,8,len(NODES))
    np.testing.assert_allclose(tr[0,:,:,IDX['u_chw']],10.)
    with pytest.raises(ValueError):
        rollout(world,a[-4:],3,M=8,initial_residual=np.zeros((2,9)))


def test_independent_audit_does_not_fit_reserved_rows():
    graph,a=example()
    args=(graph,a,np.zeros(len(a)),np.arange(3,500),np.arange(500,700))
    first=audit_mechanisms(*args,M=16)
    changed=a.copy();changed[500:,IDX['s_chw']]+=20
    second=audit_mechanisms(graph,changed,np.zeros(len(a)),np.arange(3,500),np.arange(500,700),M=16)
    assert first['mechanisms']==second['mechanisms']
    assert first['conditional_one_step']['nonlinear_mae'] < first['conditional_one_step']['linear_mae']
    assert second['conditional_one_step']['nonlinear_mae'] > 1
    assert first['ground_truth_available'] is False
