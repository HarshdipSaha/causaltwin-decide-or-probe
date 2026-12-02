"""Hidden data-centre cooling plant (ground truth). The engine never reads this module's parameters.

Units: temperatures in deg C relative to a nominal rack inlet of 26 C. Failure = rack inlet > 32 C (dev > 6)
within 30 min. Levers are "cooling effort" setpoints: +1 = more cooling (lower CHW setpoint / higher pump dP /
lower supply-air setpoint).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NODES = ["load", "u_chw", "u_pump", "u_air", "s_chw", "s_pump", "s_air", "fn", "rk"]
IDX = {n: i for i, n in enumerate(NODES)}
LEVERS = ["u_chw", "u_pump", "u_air"]
SENSOR = {"u_chw": "s_chw", "u_pump": "s_pump", "u_air": "s_air"}
LEVER_COST = {"u_chw": 1.0, "u_pump": 0.6, "u_air": 0.8}
NOMINAL_RACK, ALARM_DEV, FAIL_DEV, HORIZON = 26.0, 3.0, 6.0, 30
UMAX = 3.0                      # max supervisory effort; operators may command up to +/-12
MAINT_TARGETS = ["chiller", "pump", "fan", "heat_exchange"]
TARGET_NODE = {"chiller": "s_chw", "pump": "s_pump", "fan": "s_air", "heat_exchange": "rk"}


def psi(x):
    return 7.0 * np.tanh(x / 7.0)


@dataclass
class PlantParams:
    seed: int
    ambiguity: int                       # number of state-responsive levers (0..3)
    src: dict                            # lever -> None | "rk" | "rt"
    g: dict                              # supervisor gains
    c: np.ndarray                        # sensor -> rack gain a_i
    lag: np.ndarray                      # lever -> sensor gain b_i
    rho: float = 0.75
    h: float = 0.45                      # load -> rack heat
    sw_cw: float = 0.3                   # wet -> chilled-water zone sensor
    sw_rk: float = 0.5                   # wet -> rack (hidden confounder)
    fr: float = 0.5                      # fan reads rack (fast PI)
    sigma: float = 0.35
    extra_conf: bool = False             # out-of-family confounder pm <-> rk
    maint: dict = field(default_factory=dict)   # {"target":..., "scale":..., "t":...}


def make_params(seed: int, ambiguity: int | None = None, extra_conf: bool | None = None) -> PlantParams:
    r = np.random.default_rng(10_000 + seed)
    amb = int(r.integers(0, 4)) if ambiguity is None else ambiguity
    chosen = set(r.permutation(3)[:amb].tolist())
    src, g = {}, {}
    for i, lv in enumerate(LEVERS):
        if i in chosen:
            src[lv] = "rk"
            g[lv] = float(r.uniform(1.4, 2.2))
        else:
            src[lv], g[lv] = None, 0.0
    c = r.uniform(0.08, 0.16, 3)             # sensor -> rack
    lag = r.uniform(1.0, 2.4, 3)             # lever -> sensor
    c[int(r.integers(0, 3))] *= 0.15         # one decoy lever with a weak true effect
    p = PlantParams(seed=seed, ambiguity=amb, src=src, g=g, c=c, lag=lag,
                    rho=float(r.uniform(0.9, 0.96)), h=float(r.uniform(0.10, 0.18)),
                    sw_rk=float(r.uniform(0.02, 0.05)), fr=float(r.uniform(0.3, 0.7)),
                    extra_conf=bool(r.random() < 0.2) if extra_conf is None else extra_conf)
    return p


class Plant:
    """Vectorised simulator. State rows: [load,u_chw,u_pump,u_air,cw,pm,fn,rt,rk,wet]."""
    NV = 10

    def __init__(self, params: PlantParams):
        self.p = params
        self.maint_scale = {t: 1.0 for t in MAINT_TARGETS}

    # one step for a batch of K parallel trajectories ---------------------------------------------
    def step(self, hist, rng, impulse=0.0, forced=None):
        """hist: (K, L, 10) previous rows (L>=3). Returns new row (K,10). forced: {lever: array(K)|float}."""
        p = self.p
        K = hist.shape[0]
        e = lambda s=1.0: rng.laplace(0, s * p.sigma / np.sqrt(2), K)
        prev = hist[:, -1, :]
        row = np.zeros((K, self.NV))
        ms = self.maint_scale
        mscale = {"u_chw": ms["chiller"], "u_pump": ms["pump"], "u_air": ms["fan"]}
        row[:, 9] = 0.97 * prev[:, 9] + 0.35 * rng.normal(0, 1, K) * np.sqrt(1 - 0.97 ** 2) * 3
        row[:, 0] = 0.97 * prev[:, 0] + impulse + e(0.8)
        lat2 = rng.normal(0, 0.5, K) if p.extra_conf else 0.0
        # zone sensors: respond to last minute's lever effort (saturating), IT load now, outside weather
        for j, lv in enumerate(LEVERS):
            sn = SENSOR[lv]
            wet = p.sw_cw * row[:, 9] if lv == "u_chw" else 0.0
            ex = lat2 if (p.extra_conf and lv == "u_pump") else 0.0
            row[:, IDX[sn]] = (0.5 * prev[:, IDX[sn]] - p.lag[j] * mscale[lv] * psi(prev[:, IDX[lv]])
                               + 0.15 * row[:, 0] + wet + ex + e(0.6))
        # rack: heat from load now, zone temperatures a minute ago, weather
        h = p.h * ms["heat_exchange"] if ms["heat_exchange"] >= 1 else p.h * (1 + (1 - ms["heat_exchange"]))
        rk = p.rho * prev[:, 8] + h * row[:, 0] + p.sw_rk * row[:, 9] + (lat2 if p.extra_conf else 0) + e()
        for j, lv in enumerate(LEVERS):
            rk = rk + p.c[j] * prev[:, IDX[SENSOR[lv]]]
        row[:, 8] = rk
        # supervisor: reads its zone sensor now, a minute ago, and IT load (feed-forward); a forced lever ignores it
        for lv in LEVERS:
            i = IDX[lv]
            if forced is not None and lv in forced:
                row[:, i] = np.broadcast_to(np.asarray(forced[lv], float), (K,))
                continue
            base = 0.8 * prev[:, i] + 0.12 * e(1.6)
            if p.src[lv] is not None:
                sn = IDX[SENSOR[lv]]
                base = base + p.g[lv] * (0.5 * row[:, sn] + 0.3 * prev[:, sn] + 0.3 * row[:, 0]) / 2.0
            row[:, i] = np.clip(base, -UMAX, UMAX)      # supervisor authority limit (documented site rule)
        row[:, 7] = 0.4 * prev[:, 7] + 0.6 * row[:, IDX["u_air"]] + p.fr * (rk / 2.0) + e(0.6)
        return row

    # history -----------------------------------------------------------------------------------
    def burn_and_history(self, T=1900, t_maint=1000, rng=None, n_deploys=6):
        rng = rng or np.random.default_rng(self.p.seed)
        hist = np.zeros((1, 3, self.NV))
        rows, dep = [], np.zeros(T)
        for t in rng.choice(np.arange(80, T - 120), n_deploys, replace=False):
            dep[t] = rng.uniform(0.01, 0.05)
        # maintenance event
        target = MAINT_TARGETS[int(rng.integers(0, 4))]
        scale = float(rng.uniform(0.45, 0.65)) if target != "heat_exchange" else float(rng.uniform(0.4, 0.6))
        self.p.maint = {"target": target, "scale": scale, "t": t_maint}
        for t in range(T):
            if t == t_maint:
                self.maint_scale[target] = scale
            row = self.step(hist, rng, impulse=dep[t])
            rows.append(row[0])
            hist = np.concatenate([hist, row[:, None, :]], axis=1)[:, -6:, :]
        arr = np.array(rows)
        self._events = {"deploy": dep, "t_maint": t_maint}
        return arr, dep, hist

    # rollouts -----------------------------------------------------------------------------------
    def rollout(self, hist, H, K, rng, forced=None, forced_from=0, impulse=None):
        """Continue H steps from hist (1,L,10) with K parallel noise draws. forced applies from step forced_from."""
        h = np.repeat(hist, K, axis=0)
        traj = np.zeros((K, H, self.NV))
        for t in range(H):
            f = forced if (forced is not None and t >= forced_from) else None
            row = self.step(h, rng, impulse=(0.0 if impulse is None else impulse), forced=f)
            traj[:, t, :] = row
            h = np.concatenate([h, row[:, None, :]], axis=1)[:, -6:, :]
        return traj, h

    def p_fail(self, hist, H, K, seed, forced=None, forced_from=0):
        traj, _ = self.rollout(hist, H, K, np.random.default_rng(seed), forced, forced_from)
        return float((traj[:, :, 8] > FAIL_DEV).any(axis=1).mean())


def to_frame(arr: np.ndarray, dep: np.ndarray, t_maint: int) -> pd.DataFrame:
    df = pd.DataFrame(arr[:, :9], columns=NODES)
    df["ev_deploy"] = dep[: len(df)]
    df["ev_maint"] = (np.arange(len(df)) >= t_maint).astype(float)
    return df


@dataclass
class Scenario:
    params: PlantParams
    plant: Plant
    df: pd.DataFrame            # logged data up to decision time t0 (inclusive)
    hist: np.ndarray            # (1,6,10) full state incl. latent at t0
    t0: int
    sigma_u: dict
    p_fail_nothing: float
    ok: bool
    note: dict


def make_scenario(seed: int, ambiguity: int | None = None, extra_conf: bool | None = None, K=96) -> Scenario:
    """History + designed incident calibrated so that doing nothing fails with probability ~0.8."""
    params = make_params(seed, ambiguity, extra_conf)
    plant = Plant(params)
    rng = np.random.default_rng(seed)
    arr, dep, hist0 = plant.burn_and_history(T=1900, rng=rng)
    sig = {lv: float(arr[:, IDX[lv]].std()) for lv in LEVERS}

    def attempt(m):
        """A job ramps up (impulse m per minute) until the rack alarm trips; t0 = alarm minute."""
        r = np.random.default_rng(seed + 777)
        h = hist0.copy()
        rows, imps = [], []
        for t in range(80):
            row = plant.step(h, r, impulse=m)
            rows.append(row[0]); imps.append(m)
            h = np.concatenate([h, row[:, None, :]], axis=1)[:, -6:, :]
            if row[0, 8] > ALARM_DEV:
                break
        else:
            return None
        if rows[-1][8] > FAIL_DEV:
            return None
        pf = plant.p_fail(h, HORIZON, K, seed + 9)
        return np.array(rows), np.array(imps), h, pf

    best = None
    for m in np.geomspace(0.01, 4.0, 22):
        out = attempt(m)
        if out is None:
            continue
        if best is None or abs(out[3] - 0.8) < abs(best[1][3] - 0.8):
            best = (m, out)
    mag = best[0] if best else 0.0
    if best is None:
        return Scenario(params, plant, pd.DataFrame(), hist0, 0, sig, 0.0, False, {})
    mag, (rows, imps, h, pf) = best
    full = np.vstack([arr, rows])
    dep_full = np.concatenate([dep, imps])
    df = to_frame(full, dep_full, params.maint["t"])
    return Scenario(params, plant, df, h, len(df) - 1, sig, pf, 0.6 <= pf <= 0.97, {"incident_load": mag})
