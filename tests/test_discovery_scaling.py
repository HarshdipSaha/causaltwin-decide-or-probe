"""Generic discovery contract and preregistered benchmark scoring."""
import importlib
import importlib.util

import numpy as np
import pandas as pd
import pytest


def discovery():
    assert importlib.util.find_spec("causaltwin.discovery") is not None, "generic discovery is missing"
    return importlib.import_module("causaltwin.discovery")


def benchmark():
    assert importlib.util.find_spec("scripts.benchmark_discovery") is not None, "scaling benchmark is missing"
    return importlib.import_module("scripts.benchmark_discovery")


def test_graph_parsing_preserves_lag_uncertainty_and_does_not_inject_edges():
    graph = np.full((3, 3, 2), "", dtype="<U3")
    graph[0, 1, 0] = "-->"
    graph[1, 0, 0] = "<--"
    graph[1, 2, 0] = graph[2, 1, 0] = "o-o"
    graph[0, 2, 1] = "-?>"
    graph[2, 1, 1] = "-->"
    directed, undirected, lag = discovery().parse_pcmci_graph(graph, ["a", "b", "c"])
    assert directed == {(("a", 0), ("b", 0))}
    assert undirected == {frozenset((("b", 0), ("c", 0)))}
    assert lag == {(("a", 1), ("c", 0)), (("c", 1), ("b", 0))}


@pytest.mark.parametrize("bad", [
    pd.DataFrame(np.ones((99, 3))),
    pd.DataFrame(np.ones((100, 1))),
    pd.DataFrame(np.ones((100, 101))),
    pd.DataFrame(np.random.default_rng(1).normal(size=(100, 2)), columns=["a", "a"]),
    pd.DataFrame({"a": np.arange(100), "b": ["1"] * 100}),
    pd.DataFrame({"a": np.arange(100), "b": np.ones(100)}),
    pd.DataFrame({"a": np.arange(100), "b": [np.nan] + list(range(99))}),
    pd.DataFrame({"a": np.arange(100), "b": [np.inf] + list(range(99))}),
    pd.DataFrame({"a": np.arange(100), "b": np.arange(100).astype(complex)}),
])
def test_invalid_signals_rejected_without_dropping_columns(bad):
    with pytest.raises(ValueError):
        discovery().discover_numeric(bad)


def test_actual_three_sensor_var_recovers_non_site_cross_links():
    rng = np.random.default_rng(11)
    values = np.zeros((1800, 3))
    for t in range(1, len(values)):
        values[t] = .5 * values[t - 1] + .3 * np.roll(values[t - 1], 1) + rng.normal(size=3)
    names = ["alpha", "beta", "gamma"]
    directed, undirected, lag = discovery().discover_numeric(pd.DataFrame(values[300:], columns=names))
    truth = {((names[(j - 1) % 3], 1), (names[j], 0)) for j in range(3)}
    assert truth <= lag
    assert all(a[0] in names and b[0] in names for a, b in lag | directed)
    assert isinstance(undirected, set)


def test_benchmark_scores_cross_sensor_links_separately_from_self_edges():
    bench = benchmark()
    df, truth = bench.generate_var(3, 11)
    assert df.shape == (1500, 3)
    assert len(truth) == 3
    self_edges = {((name, 1), (name, 0)) for name in df.columns}
    false_cross = ((df.columns[0], 1), (df.columns[2], 0))
    scores = bench.score_edges(df.columns, truth, set(), set(), self_edges | {false_cross})
    assert scores["cross_lag1"]["precision"] == 0.0
    assert scores["cross_lag1"]["recall"] == 0.0
    assert scores["cross_lag1"]["false_positive"] == 1
    assert scores["self_lag1"]["recall"] == 1.0
    empty = bench.score_edges(df.columns, truth, set(), set(), set())
    assert empty["cross_lag1"]["precision"] is None


def test_recorded_options_include_installed_defaults_and_frozen_explicit_options():
    options = benchmark().effective_pcmciplus_options()
    assert options["tau_min"] == 0
    assert options["tau_max"] == 1
    assert options["pc_alpha"] == .01
    assert options["fdr_method"] == "none"
    assert options["contemp_collider_rule"] == "majority"
    assert options["conflict_resolution"] is True
