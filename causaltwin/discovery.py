"""Numeric PCMCI+ discovery without equipment-specific background knowledge."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype


def parse_pcmci_graph(graph, names):
    """Preserve the engine's PCMCI+ edge-mark interpretation, without injections."""
    directed, undirected, lag = set(), set(), set()
    for i, source in enumerate(names):
        for j, target in enumerate(names):
            for tau in range(graph.shape[2]):
                mark = graph[i, j, tau]
                if tau > 0 and mark in ("-->", "-?>"):
                    lag.add(((source, tau), (target, 0)))
                elif tau == 0 and i != j:
                    if mark == "-->":
                        directed.add(((source, 0), (target, 0)))
                    elif mark in ("o-o", "x-x"):
                        undirected.add(frozenset(((source, 0), (target, 0))))
    return directed, undirected, lag


def discover_numeric(df: pd.DataFrame, alpha=0.01, tau_max=1):
    """Run analytic ParCorr PCMCI+ on every supplied numeric sensor column.

    Accept 2--100 unique, real, finite, varying signals and at least 100 rows.
    No columns are selected/dropped and no self, site, or truth edges are added.
    Defaults match the frozen scaling protocol; the site wrapper may pass its
    existing lag limit explicitly.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("discovery input must be a pandas DataFrame")
    if len(df) < 100 or not 2 <= len(df.columns) <= 100:
        raise ValueError("discovery requires at least 100 rows and 2--100 sensors")
    if not df.columns.is_unique:
        raise ValueError("sensor names must be unique")
    if any(not is_numeric_dtype(dtype) or is_complex_dtype(dtype) or is_bool_dtype(dtype)
           for dtype in df.dtypes):
        raise ValueError("all sensor columns must be real numeric signals")
    data = df.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(data).all():
        raise ValueError("all sensor observations must be finite")
    if np.any(np.ptp(data, axis=0) == 0):
        raise ValueError("each sensor signal must vary")
    if not isinstance(tau_max, (int, np.integer)) or isinstance(tau_max, bool) or not 0 <= tau_max < len(df) // 2:
        raise ValueError("tau_max must be a nonnegative integer smaller than half the row count")
    if not np.isscalar(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")

    import tigramite.data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI

    names = list(df.columns)
    pcmci = PCMCI(dataframe=pp.DataFrame(data, var_names=names),
                  cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    result = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=alpha)
    return parse_pcmci_graph(result["graph"], names)
