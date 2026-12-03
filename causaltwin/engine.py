"""Decide-or-Probe engine: discovery -> worlds -> fit -> rollouts -> reweight -> decide / probe."""
from __future__ import annotations

from dataclasses import dataclass, field

import itertools

import numpy as np

from .graph import cpdag_from_dag, is_acyclic, topo_order, valid_extensions
from .plant import FAIL_DEV, HORIZON, IDX, LEVERS, LEVER_COST, NODES, SENSOR, UMAX

TAU = 3
RANGE = 12.0                      # lever operating range in effort units
PCTS = np.arange(1, 31)           # fix step grid: 1..30 % of range
L_FAIL = 30.0                     # cost units per unit failure probability
LOGC = -0.5 * np.log(2 * np.pi)
CFG = {"max_w": 0.02, "max_worst": 0.05, "M": 64, "net": True, "temper": 0.05,
       "ar_lik": False, "probe_temper": 1.0, "min_evsi": 0.3, "margin": 0.25}   # margin chosen on dev seeds 1032-1099
MIN_WORLD_WEIGHT = 0.05
MODEL_VERSION = "cooling-positive-ordered-v2"


# ---------------------------------------------------------------------------------------- structure
def true_structure(p):
    """Ground-truth same-step DAG (logged variables only), lag edges and latent-induced adjacencies."""
    dag = {("load", "rk"), ("rk", "fn"), ("u_air", "fn")}
    lag = {((n, 1), (n, 0)) for n in NODES}
    for lv in LEVERS:
        sn = SENSOR[lv]
        dag.add(("load", sn)); lag.add(((lv, 1), (sn, 0))); lag.add(((sn, 1), ("rk", 0)))
        if p.src[lv] is not None:
            dag.add((sn, lv)); dag.add(("load", lv)); lag.add(((sn, 1), (lv, 0)))
    spurious = {frozenset((("s_chw", 0), ("rk", 0)))}
    if p.extra_conf:
        spurious.add(frozenset((("s_pump", 0), ("rk", 0))))
    return dag, lag, spurious


def oracle_graph(p):
    dag, lag, spurious = true_structure(p)
    d, u = cpdag_from_dag(NODES, lag, dag)
    d, u = with_background(d, set(u) | spurious)
    return d, u, lag | topology_lag_edges()


def discover(df, alpha=0.01, tau_max=TAU):
    """PCMCI+ (tigramite, ParCorr). Returns (directed, undirected, lag_edges) over logged variables."""
    import tigramite.data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI
    data = df[NODES].values.astype(float)
    pcmci = PCMCI(dataframe=pp.DataFrame(data, var_names=NODES), cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=alpha)
    g = res["graph"]
    directed, undirected, lag = set(), set(), set()
    n = len(NODES)
    for i in range(n):
        for j in range(n):
            for tau in range(tau_max + 1):
                s = g[i, j, tau]
                if tau > 0 and s in ("-->", "-?>"):
                    lag.add(((NODES[i], tau), (NODES[j], 0)))
                elif tau == 0 and i != j:
                    if s == "-->":
                        directed.add(((NODES[i], 0), (NODES[j], 0)))
                    elif s in ("o-o", "x-x"):
                        undirected.add(frozenset(((NODES[i], 0), (NODES[j], 0))))
    for nm in NODES:
        lag.add(((nm, 1), (nm, 0)))
    directed, undirected = with_background(directed, undirected)
    return directed, undirected, lag | topology_lag_edges()


EXOGENOUS_DRIVER = "load"          # site config: IT load is an external input, never caused by plant variables
LOAD_TARGETS = ["rk", "s_chw", "s_pump", "s_air", "fn"]


def topology_lag_edges():
    """Equipment topology from the site point list (P&ID): which zone sensor sits on which lever's cooling path and
    that zone temperatures feed the rack. Gives adjacency and time order only, not signs, sizes or same-step directions."""
    e = set()
    for lv in LEVERS:
        e.add(((lv, 1), (SENSOR[lv], 0)))
        e.add(((SENSOR[lv], 1), ("rk", 0)))
    return e


def with_background(directed, undirected):
    """Background knowledge from the site config: load -> temperatures/sensors (directed, exogenous)."""
    directed = set(directed); undirected = {e for e in undirected}
    for n in LOAD_TARGETS:
        e = frozenset(((EXOGENOUS_DRIVER, 0), (n, 0)))
        undirected.discard(e)
        directed.discard(((n, 0), (EXOGENOUS_DRIVER, 0)))
        directed.add(((EXOGENOUS_DRIVER, 0), (n, 0)))
    # sub-minute control loops: a lever and its own zone sensor are linked faster than the 1-min log interval,
    # so their same-step direction cannot be learned from the logs (site config: "fast loop")
    for lv in LEVERS:
        a, b = (lv, 0), (SENSOR[lv], 0)
        directed.discard((a, b)); directed.discard((b, a))
        undirected.add(frozenset((a, b)))
    return directed, undirected


# ------------------------------------------------------------------------------------------ fitting
def design(A, dep, node, parents, rows):
    cols = [A[rows - l, IDX[nm]] for (nm, l) in parents]
    if node == "load":
        cols.append(dep[rows])
    X = np.column_stack(cols) if cols else np.zeros((len(rows), 0))
    return X, A[rows, IDX[node]]


def fit_node(A, dep, node, parents, rows, scale=1.0):
    X, y = design(A, dep, node, parents, rows)
    mx, my = X.mean(0), y.mean()
    Xc, yc = X - mx, y - my
    lam = 1e-4 * len(rows)
    coef = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc) if X.shape[1] else np.zeros(0)
    b0 = my - mx @ coef
    res = y - (b0 + X @ coef)
    return b0, coef, float(max(res.std(), 1e-3)), res


@dataclass
class World:
    name: str
    kind: str                         # "ext" | "conf"
    parents: dict                     # node -> [(name, lag)] (lag 0 = same step)
    order: list
    weight: float = 1.0
    damp: dict = field(default_factory=dict)   # (node, parent_name) -> scale for latent-confounder variants
    pre: dict = field(default_factory=dict)
    post: dict = field(default_factory=dict)
    resid: np.ndarray | None = None
    phi: np.ndarray | None = None          # residual persistence per node (captures slow hidden drivers)
    bic: float = 0.0
    isig: np.ndarray | None = None

    def edges0(self):
        return {(p, n) for n, ps in self.parents.items() for (p, l) in ps if l == 0}


def build_parents(directed0, lag_edges):
    parents = {n: [] for n in NODES}
    for (a, b) in lag_edges:
        parents[b[0]].append((a[0], a[1]))
    for (a, b) in directed0:
        parents[b[0]].append((a[0], 0))
    for n in NODES:
        parents[n] = sorted(set(parents[n]), key=lambda x: (x[1], x[0]))
    return parents


def orientations(directed, undirected, cap=64, rng=None):
    """All acyclic orientations of the undirected same-step edges (capped)."""
    und = sorted(tuple(sorted(e)) for e in undirected)
    k = len(und)
    rng = rng or np.random.default_rng(0)
    combos = itertools.product([0, 1], repeat=k) if k <= 10 else (tuple(rng.integers(0, 2, k)) for _ in range(1500))
    out, seen = [], set()
    for bits in combos:
        d = set(directed)
        for (a, b), bit in zip(und, bits):
            d.add((a, b) if bit == 0 else (b, a))
        key = frozenset(d)
        if key in seen or not is_acyclic(NODES, d):
            continue
        seen.add(key); out.append(d)
    if not out:                                  # no acyclic orientation: fall back to node order
        order = {n: i for i, n in enumerate(NODES)}
        d = set(directed)
        for (a, b) in und:
            d.add((a, b) if order[a[0]] < order[b[0]] else (b, a))
        while not is_acyclic(NODES, d) and d:
            d.discard(sorted(d, key=lambda e: (e[0][0], e[1][0]))[-1])
        out = [d]
    if len(out) > cap:
        idx = rng.choice(len(out), cap, replace=False); out = [out[i] for i in sorted(idx)]
    return out


def build_worlds(directed, undirected, lag_edges, A, dep, pre_rows, post_rows, cap=16, n_conf=3, conf_mass=0.2,
                 temper=0.25, seed=0, with_conf=True):
    """Orientation worlds weighted by BIC likelihood (Markov-equivalent orientations tie exactly), plus
    latent-confounder variants of the most suspicious undirected edges (fixed prior mass)."""
    rng = np.random.default_rng(seed)
    cands = []
    for i, d in enumerate(orientations(directed, undirected, rng=rng)):
        d0 = {(a, b) for (a, b) in d if a[1] == 0}
        w = World(f"E{i}", "ext", build_parents(d0, lag_edges), topo_order(NODES, d0), 1.0)
        fit_world(w, A, dep, pre_rows, post_rows)
        w._d0 = d0
        cands.append(w)
    bics = np.array([w.bic for w in cands])
    wts = np.exp(-0.5 * temper * (bics - bics.min()))
    order = np.argsort(-wts, kind="stable")[:cap]
    ext = [cands[i] for i in order]
    wsel = wts[order] / wts[order].sum()
    mass = 1.0 - (conf_mass if with_conf and undirected else 0.0)
    for w, x in zip(ext, wsel):
        w.weight = float(mass * x)
    worlds = list(ext)
    if with_conf and undirected:
        base = ext[0]
        prio = sorted(undirected, key=lambda e: (-sum(1 for (n, _) in e if n in LEVERS or n == "rk" or n in SENSOR.values()), tuple(sorted(e))))
        variants = [(e, rho) for e in prio[:n_conf] for rho in (0.5, 1.0)]
        for k, (e, rho) in enumerate(variants):
            a, b = sorted(e)
            edge = (a, b) if (a, b) in base._d0 else (b, a)
            w = World(f"C{k}[{edge[0][0]}-{edge[1][0]},r={rho}]", "conf", build_parents(base._d0, lag_edges),
                      topo_order(NODES, base._d0), conf_mass / len(variants), damp={(edge[1][0], edge[0][0]): 1.0 - rho})
            fit_world(w, A, dep, pre_rows, post_rows)
            worlds.append(w)
    return worlds


def fit_world(w: World, A, dep, pre_rows, post_rows):
    w.pre, w.post = {}, {}
    res_post = np.zeros((len(post_rows), len(NODES)))
    bic, n = 0.0, len(post_rows)
    for nd in NODES:
        for tag, rows in (("pre", pre_rows), ("post", post_rows)):
            b0, coef, sig, res = fit_node(A, dep, nd, w.parents[nd], rows)
            # latent-confounder variant: shrink the damped same-step coefficient, refit the intercept
            for (child, par), sc_ in w.damp.items():
                if child == nd:
                    k = [i for i, (nm, l) in enumerate(w.parents[nd]) if nm == par and l == 0]
                    if k:
                        coef = coef.copy(); coef[k[0]] *= sc_
                        X, y = design(A, dep, nd, w.parents[nd], rows)
                        b0 = float((y - X @ coef).mean()); res = y - (b0 + X @ coef); sig = float(max(res.std(), 1e-3))
            (w.pre if tag == "pre" else w.post)[nd] = (b0, coef, sig)
            if tag == "post":
                res_post[:, IDX[nd]] = res
                bic += n * np.log(sig ** 2) + (len(coef) + 1) * np.log(n)
    phi = np.zeros(len(NODES))
    for nd in NODES:
        if nd == "load":
            continue
        r = res_post[:, IDX[nd]]
        if r[1:].std() > 1e-12 and r[:-1].std() > 1e-12:
            phi[IDX[nd]] = float(np.clip(np.corrcoef(r[1:], r[:-1])[0, 1], 0.0, 0.97))
    w.phi = phi
    w.resid = res_post[1:] - phi[None, :] * res_post[:-1]          # innovations
    w.isig = np.maximum(w.resid.std(0), 1e-3)
    w.bic = float(bic)
    return w


def last_residual(w: World, last_rows):
    """Residual of the most recent observed row under world w (seeds the persistent hidden-driver state)."""
    e0 = np.zeros(len(NODES))
    cur = last_rows[-1]
    for nd in NODES:
        if nd == "load":
            continue
        b0, coef, _ = w.post[nd]
        v = b0
        for c, (nm, l) in zip(coef, w.parents[nd]):
            v += c * last_rows[-1 - l, IDX[nm]]
        e0[IDX[nd]] = cur[IDX[nd]] - v
    return e0


# ---------------------------------------------------------------------------------------- likelihood
def loglik_rows(w: World, params: dict, A, dep, rows, skip=None, per_node=False):
    """One-step-ahead Gaussian log-lik of observed rows (conditioning on observed history)."""
    out = {}
    for n in NODES:
        if skip and n in skip:
            out[n] = 0.0
            continue
        b0, coef, sig = params[n]
        X, y = design(A, dep, n, w.parents[n], rows)
        r = y - (b0 + X @ coef)
        out[n] = float((LOGC - np.log(sig) - 0.5 * (r / sig) ** 2).sum())
    return out if per_node else sum(out.values())


def maintenance_scores(w: World, A, dep, t_maint, win=700):
    """ll[target] for target in NODES + 'none': pre-params everywhere except the target node (refit on first half)."""
    a_rows = np.arange(t_maint + 5, t_maint + win // 2)
    b_rows = np.arange(t_maint + win // 2, t_maint + win)
    ll_pre = loglik_rows(w, w.pre, A, dep, b_rows, per_node=True)
    out = {"none": sum(ll_pre.values())}
    for t in NODES:
        b0, coef, sig, _ = fit_node(A, dep, t, w.parents[t], a_rows)
        pr = dict(w.pre); pr[t] = (b0, coef, sig)
        ll_t = loglik_rows(w, pr, A, dep, b_rows, per_node=True)
        out[t] = sum(ll_pre[n] for n in NODES if n != t) + ll_t[t]
    return out


MAINT_KEYS = NODES + ["none"]


def maintenance_matrix(worlds, A, dep, t_maint):
    """S[w, t]: log-lik of the post-maintenance window in world w if only mechanism t changed (t = a node or 'none')."""
    return np.array([[maintenance_scores(w, A, dep, t_maint)[k] for k in MAINT_KEYS] for w in worlds])


def reweight_from_matrix(worlds, S, pi: dict, temper=None, floor=0.1):
    """L(w) = sum_t pi(t) * exp(temper * ll(w, t)); pi is over NODES + 'none'. A uniform floor keeps wrong notes
    from deciding anything alone."""
    temper = CFG["temper"] if temper is None else temper
    p = np.array([pi.get(k, 0.0) for k in MAINT_KEYS], float)
    p = p / p.sum() if p.sum() > 0 else np.full(len(MAINT_KEYS), 1 / len(MAINT_KEYS))
    p = (1 - floor) * p + floor / len(MAINT_KEYS)
    T = temper * S
    lik = (np.exp(T - T.max()) * p).sum(1)
    logw = np.log(np.array([w.weight for w in worlds]) + 1e-300) + np.log(lik + 1e-300)
    return normalise(logw)


def reweight_maintenance(worlds, A, dep, t_maint, pi: dict, temper=None, floor=0.1):
    return reweight_from_matrix(worlds, maintenance_matrix(worlds, A, dep, t_maint), pi, temper, floor)


def normalise(logw):
    logw = logw - logw.max()
    w = np.exp(logw)
    return w / w.sum()


def path_loglik(w: World, hist_rows, path, forced_nodes):
    """Log-lik of probe path rows (d,9) given prior rows hist_rows (3,9) under world w (forced lever eq skipped)."""
    full = np.vstack([hist_rows, path])
    rows = np.arange(hist_rows.shape[0], full.shape[0])
    return loglik_rows(w, w.post, full, np.zeros(full.shape[0]), rows, skip=set(forced_nodes))


def path_loglik_batch(w: World, hist_rows, paths, forced_nodes):
    """paths (P,d,9) -> (P,) log-lik, vectorised. With ar_lik the residual persistence is modelled (innovations), which
    stops short probes from producing overconfident posteriors; probe_temper further tempers the result."""
    P, d, _ = paths.shape
    k0 = hist_rows.shape[0]
    full = np.concatenate([np.repeat(hist_rows[None], P, 0), paths], axis=1)       # (P,k0+d,9)
    e_prev = last_residual(w, hist_rows)
    ll = np.zeros(P)
    for n in NODES:
        if n in forced_nodes:
            continue
        b0, coef, sig = w.post[n]
        pred = np.full((P, d), b0)
        for c, (nm, l) in zip(coef, w.parents[n]):
            pred += c * full[:, k0 - l: k0 - l + d, IDX[nm]]
        r = full[:, k0:, IDX[n]] - pred
        if CFG["ar_lik"] and n != "load":
            ph = w.phi[IDX[n]]
            rp = np.concatenate([np.full((P, 1), e_prev[IDX[n]]), r[:, :-1]], axis=1)
            r = r - ph * rp
            sg = w.isig[IDX[n]]
        else:
            sg = sig
        ll += (LOGC - np.log(sg) - 0.5 * (r / sg) ** 2).sum(1)
    return CFG["probe_temper"] * ll


# ------------------------------------------------------------------------------------------ rollouts
def rollout_world(w: World, last_rows, H, forced=None, M=48, seed=0, n_cand=1, until=None):
    """Batched rollout. forced: {node: array (n_cand,) of values or NaN}. Returns traj (n_cand, M, H, 9).
    Residuals follow a per-node AR(1) seeded from the last observed residual (slow hidden drivers persist);
    unforced levers obey the documented supervisor authority limit."""
    rng = np.random.default_rng(seed)
    nres = w.resid.shape[0]
    idx = rng.integers(0, nres, (M, H))
    B = n_cand * M
    arr = np.zeros((B, TAU + H, len(NODES)))
    arr[:, :TAU, :] = last_rows[None, -TAU:, :]
    fv = {}
    if forced:
        for nd, v in forced.items():
            fv[nd] = np.repeat(np.asarray(v, float), M)
    e = np.tile(last_residual(w, last_rows[-TAU:])[None, :], (B, 1))
    for t in range(H):
        cur = TAU + t
        e = w.phi[None, :] * e + w.resid[np.tile(idx[:, t], n_cand)]
        for n in w.order:
            b0, coef, _ = w.post[n]
            v = b0 + e[:, IDX[n]]
            for c, (nm, l) in zip(coef, w.parents[n]):
                v = v + c * arr[:, cur - l, IDX[nm]]
            if n in LEVERS:
                v = np.clip(v, -UMAX, UMAX)
            if n in fv and (until is None or t < until):
                m = ~np.isnan(fv[n])
                v = np.where(m, fv[n], v)
            arr[:, cur, IDX[n]] = v
    return arr[:, TAU:, :].reshape(n_cand, M, H, len(NODES))


def fail_prob(traj):
    if not np.isfinite(traj).all():
        raise ValueError("Forecast must be finite; no risk estimate is available for an unstable model.")
    return (traj[..., IDX["rk"]] > FAIL_DEV).any(axis=-1).mean(axis=-1)


# --------------------------------------------------------------------------------------- candidates
def fix_candidates(base_levels, sign_both=False):
    """Cooling-incident action grid: increase the site's documented cooling-effort controls.

    This operating rule is shared by all deployed policies; it is not a learned sign
    or a guarantee about total plant risk. sign_both=True reproduces the legacy grid.
    """
    out = []
    for lv in LEVERS:
        for pct in PCTS:
            for sgn in ((1, -1) if sign_both else (1,)):
                d = sgn * pct / 100.0 * RANGE
                out.append((lv, d, abs(d) / RANGE * 100 * LEVER_COST[lv] / 10.0))
    return out


def forced_for(cands, base_levels):
    f = {lv: np.full(len(cands) + 1, np.nan) for lv in LEVERS}
    for i, (lv, d, _) in enumerate(cands):
        f[lv][i + 1] = base_levels[lv] + d
    return f                                     # index 0 = do nothing


def pfail_matrix(worlds, last_rows, cands, H, M=None, seed=0):
    M = M or CFG["M"]
    base = {lv: float(last_rows[-1, IDX[lv]]) for lv in LEVERS}
    f = forced_for(cands, base)
    P = np.zeros((len(worlds), len(cands) + 1))
    for i, w in enumerate(worlds):
        P[i] = fail_prob(rollout_world(w, last_rows, H, f, M, seed, n_cand=len(cands) + 1))
    return P


@dataclass
class Decision:
    kind: str                  # "DECIDE" | "UNVERIFIED" | "ABSTAIN"
    fix: tuple | None
    p_weighted: float
    p_worst: float
    k_ok: int
    n_worlds: int
    cost: float
    robust_curve: list


def decide(worlds, weights, P, cands, max_weighted=None, max_worst=None, min_w=MIN_WORLD_WEIGHT, no_harm=0.05):
    """Validate weighted risk across all worlds and worst risk/no-harm for weights >= min_w.

    If none meets the weight cutoff, check all worlds. A margin upgrade is optional:
    keep the original validated action if the larger action fails any check.
    UNVERIFIED is an expected-utility best guess, not a verified recommendation.
    """
    max_weighted = CFG["max_w"] if max_weighted is None else max_weighted
    max_worst = CFG["max_worst"] if max_worst is None else max_worst
    W = np.asarray(weights)
    P = np.asarray(P)
    if (P.shape != (len(worlds),len(cands)+1) or not np.isfinite(P).all()
            or (P < 0).any() or (P > 1).any()):
        raise ValueError("Risk matrix must contain finite probabilities for every world and action.")
    if W.shape != (len(worlds),) or not np.isfinite(W).all() or (W < 0).any() or not np.isclose(W.sum(),1):
        raise ValueError("World weights must be finite, nonnegative and sum to one.")
    big = W >= min_w
    if not big.any():
        big = np.ones(len(W), dtype=bool)
    def assess(j):
        pw = float(W @ P[:, j + 1])
        worst = float(P[big, j + 1].max())
        harm = bool((P[big, j + 1] > P[big, 0] + no_harm).any())
        return pw, worst, pw <= max_weighted and worst <= max_worst and not harm
    costs = np.array([c[2] for c in cands])
    best, best_u = None, -1e9
    feas = []
    for j in range(len(cands)):
        pw, worst, ok = assess(j)
        u = -costs[j] - L_FAIL * pw
        if u > best_u:
            best_u, best = u, j
        if ok:
            feas.append((costs[j], j, pw, worst))
    n_ok = lambda j: int((P[:, j + 1] <= 0.15).sum())
    curve = []
    if feas:
        feas.sort()
        _, j, pw, worst = feas[0]
        if CFG["margin"] > 0:                       # safety margin: step up to the next grid size >= (1+margin) x chosen
            lv, d0, _ = cands[j]
            bigger = [i for i, c in enumerate(cands) if c[0] == lv and np.sign(c[1]) == np.sign(d0) and abs(c[1]) >= abs(d0) * (1 + CFG["margin"]) - 1e-9]
            if bigger:
                upgraded = min(bigger, key=lambda i: abs(cands[i][1]))
                pw_up, worst_up, ok = assess(upgraded)
                if ok:
                    j, pw, worst = upgraded, pw_up, worst_up
        return Decision("DECIDE", cands[j], pw, worst, n_ok(j), len(worlds), cands[j][2], curve)
    u0 = -L_FAIL * float((W * P[:, 0]).sum())
    if best is not None and best_u > u0:
        pw = float((W * P[:, best + 1]).sum()); worst = float(P[big, best + 1].max()) if big.any() else 1.0
        return Decision("UNVERIFIED", cands[best], pw, worst, n_ok(best), len(worlds), cands[best][2], curve)
    return Decision("ABSTAIN", None, float((W * P[:, 0]).sum()), float(P[big, 0].max()), 0, len(worlds), 0.0, curve)


# ------------------------------------------------------------------------------------------- probes
PROBE_STEPS = (1.5, 3.0)           # effort units (positive = more cooling, always safe direction)
PROBE_DURS = (2, 4, 6)


def probe_candidates():
    return [(lv, s, d) for lv in LEVERS for s in PROBE_STEPS for d in PROBE_DURS]


def best_utility_given(weights, U):
    return float(np.max(weights @ U))


def evsi_scores(worlds, weights, last_rows, cands, P, H, S=4, M=24, seed=0, safe_p=0.02, min_w=0.01):
    """Expected value of sample information per probe candidate (decision regret, not graph uncertainty)."""
    W = np.asarray(weights)
    costs = np.array([c[2] for c in cands])
    U = np.zeros((len(worlds), len(cands) + 1))
    U[:, 0] = -L_FAIL * P[:, 0]
    U[:, 1:] = -costs[None, :] - L_FAIL * P[:, 1:]
    base_u = best_utility_given(W, U)
    base = {lv: float(last_rows[-1, IDX[lv]]) for lv in LEVERS}
    out = []
    for (lv, step, dur) in probe_candidates():
        f = {lv: np.array([base[lv] + step])}
        paths, unsafe = [], False
        for i, w in enumerate(worlds):
            tr = rollout_world(w, last_rows, dur, f, M, seed + 31 * i, n_cand=1)[0]      # (M,dur,9)
            tr0 = rollout_world(w, last_rows, dur, None, M, seed + 31 * i, n_cand=1)[0]   # same noise, no probe
            fp = (tr[..., IDX["rk"]] > FAIL_DEV).any(axis=1).mean()
            f0 = (tr0[..., IDX["rk"]] > FAIL_DEV).any(axis=1).mean()
            if W[i] > min_w and fp > f0 + safe_p:          # safe = no worse than doing nothing in any plausible world
                unsafe = True
            paths.append(tr[:S])
        paths = np.stack(paths)                                                          # (W,S,dur,9)
        flat = paths.reshape(-1, dur, len(NODES))
        LL = np.stack([path_loglik_batch(w, last_rows[-TAU:], flat, {lv}) for w in worlds])   # (W', W*S)
        logpost = np.log(W + 1e-300)[:, None] + LL
        post = np.exp(logpost - logpost.max(0)); post /= post.sum(0)
        val_after = (post.T @ U).max(1)                                                 # best action under posterior
        true_w = np.repeat(np.arange(len(worlds)), S)
        realised = np.array([U[true_w[k]][np.argmax(post[:, k] @ U)] for k in range(flat.shape[0])])
        evsi = float((np.repeat(W, S) / S * realised).sum() - base_u)
        pcost = 0.04 * dur + 0.02 * abs(step) * LEVER_COST[lv] * dur
        out.append({"probe": (lv, step, dur), "evsi": evsi, "cost": pcost,
                    "score": (evsi - pcost) if CFG["net"] else evsi / pcost, "unsafe": unsafe})
    return out


def apply_posterior(worlds, weights, last_rows, path, forced_node):
    ll = np.array([path_loglik_batch(w, last_rows[-TAU:], path[None], {forced_node})[0] for w in worlds])
    return normalise(np.log(np.asarray(weights) + 1e-300) + ll)
