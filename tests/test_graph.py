import itertools

from causaltwin.graph import cpdag_from_dag, is_acyclic, valid_extensions, vstructures

N = ["a", "b", "c", "d"]
L = set()


def _ext(dag):
    d, u = cpdag_from_dag(N, L, dag)
    return d, u, valid_extensions(N, L, d, u)


def test_chain_has_three_equivalent_dags():
    d, u, ex = _ext({("a", "b"), ("b", "c")})
    assert len(u) == 2 and not d
    assert len(ex) == 3          # a->b->c, a<-b->c, a<-b<-c (a->b<-c is a new collider)
    for e in ex:
        assert is_acyclic(N, e)


def test_collider_is_fully_oriented():
    d, u, ex = _ext({("a", "c"), ("b", "c")})
    assert d == {(("a", 0), ("c", 0)), (("b", 0), ("c", 0))} and not u and len(ex) == 1


def test_lag_parent_orients_edge():
    lag = {(("a", 1), ("b", 0))}           # a_{t-1} -> b_t ; with b - c, R1 gives b -> c
    d, u = cpdag_from_dag(["a", "b", "c"], lag, {("b", "c")})
    assert (("b", 0), ("c", 0)) in d and not u


def test_extensions_preserve_vstructures():
    dag = {("a", "b"), ("b", "c"), ("c", "d"), ("a", "d")}
    d, u, ex = _ext(dag)
    base = vstructures(N, L, set(next(iter(ex))), set())
    assert all(vstructures(N, L, e, set()) == base for e in ex)
