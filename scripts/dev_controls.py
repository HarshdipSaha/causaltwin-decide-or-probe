"""Development-only audit: signed controls and optional physical coefficient bounds.

Uses seeds 1000–1031, never the published evaluation seeds. No production defaults change.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from causaltwin import engine as E
from causaltwin.pipeline import eval_fix, oracle_fix, prepare_cached
from causaltwin.plant import HORIZON, SENSOR
CANDS = E.fix_candidates(None, sign_both=True)


def bounded_fit(A, dep, node, parents, rows, scale=1.0):
    X, y = E.design(A, dep, node, parents, rows)
    mx, my = X.mean(0), y.mean()
    xc, yc = X - mx, y - my
    lo, hi = np.full(X.shape[1], -np.inf), np.full(X.shape[1], np.inf)
    for i, (par, lag) in enumerate(parents):
        if node in SENSOR.values() and SENSOR.get(par) == node and lag > 0:
            hi[i] = 0.0
        if node == 'rk' and par in SENSOR.values() and lag > 0:
            lo[i] = 0.0
    if X.shape[1]:
        xa = np.vstack([xc, np.sqrt(1e-4 * len(rows)) * np.eye(X.shape[1])])
        ya = np.concatenate([yc, np.zeros(X.shape[1])])
        coef = lsq_linear(xa, ya, bounds=(lo, hi)).x
    else:
        coef = np.zeros(0)
    b0 = my - mx @ coef
    res = y - (b0 + X @ coef)
    return b0, coef, max(float(res.std()), 1e-3), res


def run(seed):
    prep = prepare_cached(seed)
    if prep is None or oracle_fix(prep.sc, seed) is None:
        return {'seed': seed, 'excluded': True}
    weights = np.array([w.weight for w in prep.worlds])
    wi = max((i for i,w in enumerate(prep.worlds) if w.kind == 'ext'), key=lambda i: weights[i])
    rows = []
    for bounded in (False, True):
        worlds = copy.deepcopy(prep.worlds)
        if bounded:
            original = E.fit_node
            E.fit_node = bounded_fit
            try:
                for w in worlds:
                    E.fit_world(w, prep.A, prep.dep, np.arange(150, prep.t_maint),
                                np.arange(prep.t_maint + 60, len(prep.A)))
            finally:
                E.fit_node = original
        P = E.pfail_matrix(worlds, prep.A[-E.TAU:], CANDS, HORIZON, seed=seed)
        pf0 = eval_fix(prep.sc, prep.sc.hist, None, HORIZON, seed)
        for positive in (False, True):
            ix = [i for i,c in enumerate(CANDS) if not positive or c[1]>0]
            candidates = [CANDS[i] for i in ix]
            for name in ('map','robust'):
                ps = P[:, [0]+[i+1 for i in ix]]
                ws, weights_ = worlds, weights
                if name == 'map':
                    ws, weights_, ps = [worlds[wi]], np.array([1.0]), ps[wi:wi+1]
                d = E.decide(ws, weights_, ps, candidates)
                pf = eval_fix(prep.sc, prep.sc.hist, d.fix, HORIZON, seed)
                rows.append({'variant': f'{name}_bounds{int(bounded)}_positive{int(positive)}',
                             'success': pf <= .15, 'harm': pf > pf0 + .05, 'risk': pf,
                             'cost': d.cost, 'kind': d.kind, 'model': d.p_weighted,
                             'fix': d.fix})
    return {'seed':seed, 'rows':rows}


if __name__ == '__main__':
    import argparse
    from causaltwin.bench import parse_seeds
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', default='1000-1031')
    parser.add_argument('--out', default='results/dev_signed_controls.json')
    args = parser.parse_args()
    results = Parallel(n_jobs=6, verbose=5)(delayed(run)(s) for s in parse_seeds(args.seeds))
    (ROOT/args.out).write_text(json.dumps(results), encoding='utf-8')
    variants = sorted({r['variant'] for x in results for r in x.get('rows',[])})
    for v in variants:
        rows=[r for x in results for r in x.get('rows',[]) if r['variant']==v]
        print(v, len(rows), {k:round(float(np.mean([r[k] for r in rows])),4)
                            for k in ['success','harm','risk','cost']}, flush=True)
