"""Real-data check on the UCI Hydraulic Systems rig (Helwig et al.; real test-rig measurements, 2205 cycles).
Component conditions (cooler, valve, pump, accumulator) were set by the experimenters, so the labels are real
interventions with known targets. Question: after fitting each sensor's equation on healthy cycles, does the pattern of
BROKEN equations (a mechanism fingerprint) identify which component was degraded, for severities never seen in training?

Run: python scripts/real_hydraulic.py   -> results/real_hydraulic.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "real" / "hydraulic"
SENSORS = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE"]
COMP = {"cooler": 0, "valve": 1, "pump": 2, "accumulator": 3}


def load():
    X = pd.DataFrame({s: np.loadtxt(D / f"{s}.txt").mean(axis=1) for s in SENSORS})     # one mean per cycle
    P = pd.read_csv(D / "profile.txt", sep="\t", header=None, names=["cooler", "valve", "pump", "accumulator", "stable"])
    return X, P


def main():
    X, P = load()
    opt = {"cooler": 100, "valve": 100, "pump": 0, "accumulator": 130}
    healthy = np.all([P[c] == v for c, v in opt.items()], axis=0)
    rows, label, group = [], [], []
    for comp in COMP:
        others = [c for c in opt if c != comp]
        m = np.all([P[c] == opt[c] for c in others], axis=0) & (P[comp] != opt[comp])
        idx = np.where(m)[0]
        rows += list(idx); label += [COMP[comp]] * len(idx); group += [f"{comp}={v}" for v in P.loc[idx, comp]]
    rows, label, group = np.array(rows), np.array(label), np.array(group)
    H = X[healthy].values
    mu, sd = H.mean(0), H.std(0) + 1e-9
    Z = (X.values - mu) / sd                                   # sensors standardised on healthy cycles only
    Zh = Z[healthy]

    # sensor equations fitted on healthy cycles (each sensor from all the others, strong ridge); LOO residual scale
    n = len(Zh)
    sig = np.zeros(len(SENSORS)); models = []
    for j in range(len(SENSORS)):
        cols = [k for k in range(len(SENSORS)) if k != j]
        res = []
        for i in range(n):
            tr = np.arange(n) != i
            m = Ridge(alpha=1.0).fit(Zh[tr][:, cols], Zh[tr, j]); res.append(Zh[i, j] - m.predict(Zh[i:i + 1, cols])[0])
        sig[j] = np.std(res) + 1e-6
        models.append((cols, Ridge(alpha=1.0).fit(Zh[:, cols], Zh[:, j])))

    def fingerprint(Zc):
        out = np.zeros_like(Zc)
        for j, (cols, m) in enumerate(models):
            out[:, j] = (Zc[:, j] - m.predict(Zc[:, cols])) / sig[j]
        return out

    F = fingerprint(Z[rows])
    R = Z[rows]
    res = {"n_healthy": int(healthy.sum()), "n_fault_cycles": int(len(rows)),
           "counts": {k: int((label == v).sum()) for k, v in COMP.items()}}

    # which equations break most under each real component fault (unsupervised, no labels used)
    res["top_broken_equations"] = {}
    for comp, v in COMP.items():
        score = np.abs(F[label == v]).mean(0)
        top = np.argsort(-score)[:4]
        res["top_broken_equations"][comp] = [(SENSORS[t], round(float(score[t]), 1)) for t in top]

    # supervised check: identify the degraded component, holding out whole severity levels
    def loso(features):
        pred = np.zeros_like(label)
        for g in np.unique(group):
            te = group == g
            clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(features[~te], label[~te])
            pred[te] = clf.predict(features[te])
        return float(balanced_accuracy_score(label, pred)), pred
    acc_f, pred_f = loso(np.clip(F, -50, 50) / 10)
    acc_r, pred_r = loso(np.clip(R, -50, 50))
    res["leave_one_severity_out_balanced_accuracy"] = {"mechanism_fingerprint": round(acc_f, 3), "raw_sensor_shifts": round(acc_r, 3),
                                                       "chance": 0.25}
    per = {}
    for comp, v in COMP.items():
        per[comp] = {"fingerprint_recall": round(float((pred_f[label == v] == v).mean()), 3),
                     "raw_recall": round(float((pred_r[label == v] == v).mean()), 3)}
    res["per_component_recall"] = per
    Path(ROOT / "results" / "real_hydraulic.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
