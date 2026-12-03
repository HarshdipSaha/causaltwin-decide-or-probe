"""Equivalence-class logic for time-series graphs with unrolled lag nodes.

Nodes are (name, lag). Lagged parents are always oriented lag -> present. Same-step edges are between
(name, 0) nodes; they may be directed or undirected. A "world" orients every undirected same-step edge
so that the result is acyclic and creates no new v-structure (a Meek-consistent DAG extension).
"""
from __future__ import annotations

import itertools

import numpy as np


def _adjacent(a, b, lag_edges, directed, undirected):
    if (a, b) in directed or (b, a) in directed:
        return True
    if frozenset((a, b)) in undirected:
        return True
    # lag node <-> present node
    for x, y in ((a, b), (b, a)):
        if x[1] > 0 and y[1] == 0 and (x, y) in lag_edges:
            return True
    return False


def _parents(c, lag_edges, directed):
    ps = {x for (x, y) in lag_edges if y == c} | {x for (x, y) in directed if y == c}
    return ps


def vstructures(nodes0, lag_edges, directed, undirected):
    """Set of (a, c, b) with a<b non-adjacent parents of c."""
    out = set()
    for c in [(n, 0) for n in nodes0]:
        ps = sorted(_parents(c, lag_edges, directed))
        for a, b in itertools.combinations(ps, 2):
            if not _adjacent(a, b, lag_edges, directed, undirected):
                out.add((a, c, b))
    return out


def is_acyclic(nodes0, directed):
    names = list(nodes0)
    indeg = {n: 0 for n in names}
    out = {n: [] for n in names}
    for (a, b) in directed:
        out[a[0]].append(b[0]); indeg[b[0]] += 1
    q = [n for n in names if indeg[n] == 0]
    seen = 0
    while q:
        n = q.pop(); seen += 1
        for m in out[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
    return seen == len(names)


def topo_order(nodes0, directed):
    names = list(nodes0)
    indeg = {n: 0 for n in names}
    out = {n: [] for n in names}
    for (a, b) in sorted(directed):
        out[a[0]].append(b[0]); indeg[b[0]] += 1
    q = [n for n in names if indeg[n] == 0]
    order = []
    while q:
        n = q.pop(0); order.append(n)
        for m in out[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                q.append(m)
    return order


def cpdag_from_dag(nodes0, lag_edges, dag_edges):
    """CPDAG over same-step edges of a DAG (lag edges are background knowledge). Returns (directed, undirected)."""
    dag = {(( a, 0), (b, 0)) for (a, b) in dag_edges}
    und_all = {frozenset(e) for e in dag}
    compelled = set()
    for (a, c, b) in vstructures(nodes0, lag_edges, dag, set()):
        for x in (a, b):
            if x[1] == 0:
                compelled.add((x, c))
    directed = set(compelled)
    undirected = {frozenset(e) for e in dag if e not in compelled}
    directed, undirected = meek(nodes0, lag_edges, directed, undirected)
    return directed, undirected


def meek(nodes0, lag_edges, directed, undirected):
    directed, undirected = set(directed), set(undirected)
    present = [(n, 0) for n in nodes0]
    allnodes = present + sorted({x for (x, y) in lag_edges})
    changed = True
    while changed:
        changed = False
        for e in list(undirected):
            b, c = tuple(e)
            for (x, y) in ((b, c), (c, b)):
                # R1: a -> x, x - y, a !adj y  => x -> y
                for a in allnodes:
                    if ((a, x) in directed or (a[1] > 0 and (a, x) in lag_edges)) and not _adjacent(a, y, lag_edges, directed, undirected) and a != y:
                        directed.add((x, y)); undirected.discard(e); changed = True; break
                if e not in undirected:
                    break
                # R2: x -> m -> y and x - y => x -> y
                for m in present:
                    if (x, m) in directed and (m, y) in directed:
                        directed.add((x, y)); undirected.discard(e); changed = True; break
                if e not in undirected:
                    break
                # R3: x - m1, x - m2, m1 -> y, m2 -> y, m1 !adj m2, x - y => x -> y
                ms = [m for m in present if frozenset((x, m)) in undirected and (m, y) in directed]
                for m1, m2 in itertools.combinations(ms, 2):
                    if not _adjacent(m1, m2, lag_edges, directed, undirected):
                        directed.add((x, y)); undirected.discard(e); changed = True; break
                if e not in undirected:
                    break
    return directed, undirected


def valid_extensions(nodes0, lag_edges, directed, undirected, cap=32, rng=None):
    """All acyclic orientations of `undirected` with no new v-structures (Meek-consistent)."""
    und = [tuple(sorted(e)) for e in undirected]
    base_v = vstructures(nodes0, lag_edges, directed, undirected)
    results = []
    k = len(und)
    if k == 0:
        return [set(directed)]
    combos = itertools.product([0, 1], repeat=k) if k <= 12 else None
    if combos is None:
        rng = rng or np.random.default_rng(0)
        combos = (tuple(rng.integers(0, 2, k)) for _ in range(4096))
    seen = set()
    for bits in combos:
        d = set(directed)
        for (a, b), bit in zip(und, bits):
            d.add((a, b) if bit == 0 else (b, a))
        key = frozenset(d)
        if key in seen:
            continue
        seen.add(key)
        if not is_acyclic(nodes0, d):
            continue
        if vstructures(nodes0, lag_edges, d, set()) != base_v:
            continue
        results.append(d)
    if len(results) > cap:
        rng = rng or np.random.default_rng(0)
        idx = rng.choice(len(results), cap, replace=False)
        results = [results[i] for i in sorted(idx)]
    return results
