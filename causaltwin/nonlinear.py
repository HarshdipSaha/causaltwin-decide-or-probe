"""Observation-fitted mechanism comparison; never a causal safety certificate.

This module deliberately leaves historical linear policies unchanged. Graph
uncertainty and confounder sensitivity assumptions are inherited, not discovered
by selecting a nonlinear regression. Joint residual rows preserve empirical
cross-node dependence; they do not identify a missing latent mechanism.
"""
from dataclasses import dataclass

import numpy as np

from .engine import design
from .mechanisms import fit_mechanism
from .plant import IDX, LEVERS, NODES, UMAX

VERSION = 'observed-mechanism-family-v1'
FAMILIES = ('linear', 'quadratic', 'tanh2', 'tanh4')


@dataclass
class DampedMechanism:
    model: object
    mean: np.ndarray
    damp: dict
    offset: float = 0.

    def predict(self, X):
        result = self.model.predict(X)
        # Additive bases: remove the declared fraction of each parent's fitted
        # contribution while retaining a fitted intercept. This is sensitivity
        # analysis, not an identified adjustment for hidden confounding.
        for j, factor in self.damp.items():
            at_mean = X.copy(); at_mean[:,j] = self.mean[j]
            result = result - (1-factor)*(self.model.predict(X)-self.model.predict(at_mean))
        return result + self.offset

    def report(self):
        return dict(self.model.report(), confounder_sensitivity={str(k):v for k,v in self.damp.items()})


@dataclass
class MechanismWorld:
    name: str
    parents: dict
    order: list
    weight: float
    models: dict
    phi: np.ndarray
    innovations: np.ndarray
    max_lag: int


def fit_world(graph, A, dep, rows, families=FAMILIES):
    """Fit using supplied rows only, including inner chronological selection."""
    A,dep,rows=np.asarray(A,float),np.asarray(dep,float),np.asarray(rows,int)
    if len(rows)<120 or np.any(np.diff(rows)!=1):
        raise ValueError('At least 120 contiguous mechanism-training rows are required.')
    models={};residuals=np.zeros((len(rows),len(NODES)))
    for node in NODES:
        X,y=design(A,dep,node,graph.parents[node],rows)
        model=fit_mechanism(X,y,families=families)
        damp={j:graph.damp[(node,p)] for j,(p,lag) in enumerate(graph.parents[node])
              if lag==0 and (node,p) in graph.damp}
        if damp:
            model=DampedMechanism(model,X.mean(0),damp)
            model.offset=float((y-model.predict(X)).mean())
        models[node]=model
        residuals[:,IDX[node]]=y-model.predict(X)
    phi=np.zeros(len(NODES))
    for node in NODES:
        r=residuals[:,IDX[node]]
        if node!='load' and min(r[1:].std(),r[:-1].std())>1e-12:
            phi[IDX[node]]=np.clip(np.corrcoef(r[1:],r[:-1])[0,1],0.,.97)
    innovations=residuals[1:]-phi*residuals[:-1]
    lag=max([lag for ps in graph.parents.values() for _,lag in ps]+[0])
    return MechanismWorld(graph.name,graph.parents,graph.order,graph.weight,models,phi,innovations,max(1,lag))


def residual_state(world, history):
    history=np.asarray(history,float)
    if history.ndim!=2 or history.shape[1]!=len(NODES) or len(history)<=world.max_lag or not np.isfinite(history).all():
        raise ValueError('Finite history must include the current row and all parent lags.')
    e=np.zeros(len(NODES))
    for node in NODES:
        if node=='load': continue
        X=np.array([[history[-1-lag,IDX[p]] for p,lag in world.parents[node]]])
        e[IDX[node]]=history[-1,IDX[node]]-world.models[node].predict(X)[0]
    return e


def rollout(world,history,H,forced=None,M=64,seed=0,n_cand=1,
            initial_residual=None,return_residual=False):
    """Hard interventions replace equations. Input history has lag+1 rows.

    Callers continuing after a hard intervention must carry the explicit latent
    residual returned by this simulator (or marginalize it), not infer the forced
    variable's displacement as natural noise. Default conditioning is for a
    naturally observed endpoint only.
    """
    history=np.asarray(history,float)
    if min(H,M,n_cand)<1: raise ValueError('Positive horizon and sample counts required.')
    if initial_residual is None:
        e=np.tile(residual_state(world,history),(n_cand*M,1))
    else:
        initial=np.asarray(initial_residual,float)
        if initial.shape==(len(NODES),): initial=np.tile(initial,(M,1))
        if initial.shape!=(M,len(NODES)) or not np.isfinite(initial).all():
            raise ValueError('Initial residual must have finite shape (9,) or (M,9).')
        # Validate context even if explicit residuals bypass natural inversion.
        if history.ndim!=2 or history.shape[1]!=len(NODES) or len(history)<=world.max_lag or not np.isfinite(history).all():
            raise ValueError('Insufficient finite history for mechanism parent lags.')
        e=np.tile(initial,(n_cand,1))
    lag=world.max_lag; B=n_cand*M
    values=np.zeros((B,lag+H,len(NODES)));values[:,:lag]=history[-lag:]
    interventions={}
    for node,commands in (forced or {}).items():
        commands=np.asarray(commands,float)
        if node not in NODES or commands.shape!=(n_cand,) or np.isinf(commands).any():
            raise ValueError('Intervention requires known node and one finite value or NaN per candidate.')
        interventions[node]=np.repeat(commands,M)
    rng=np.random.default_rng(seed)
    draws=rng.integers(len(world.innovations),size=(M,H))
    for t in range(H):
        cur=lag+t
        e=world.phi*e+world.innovations[np.tile(draws[:,t],n_cand)]
        for node in world.order:
            cols=[values[:,cur-l,IDX[p]] for p,l in world.parents[node]]
            if node=='load':cols.append(np.zeros(B))
            X=np.column_stack(cols) if cols else np.empty((B,0))
            value=world.models[node].predict(X)+e[:,IDX[node]]
            if node in LEVERS:value=np.clip(value,-UMAX,UMAX)
            if node in interventions:value=np.where(np.isnan(interventions[node]),value,interventions[node])
            values[:,cur,IDX[node]]=value
    paths=values[:,lag:].reshape(n_cand,M,H,len(NODES))
    if not np.isfinite(paths).all():raise ValueError('Unstable mechanism forecast; risk is unavailable.')
    return (paths,e.reshape(n_cand,M,len(NODES))) if return_residual else paths


def audit_mechanisms(graph,A,dep,fit_rows,test_rows,M=32):
    """Nested selection, independent suffix scoring, conditional and recursive.

    Conditions on observed parents for one-step error. Recursive rack forecasts
    use only the history before each reserved 30-row block. Neither is an
    intervention-risk calibration study.
    """
    fit_rows,test_rows=np.asarray(fit_rows,int),np.asarray(test_rows,int)
    if not len(test_rows) or test_rows.min()<=fit_rows.max():
        raise ValueError('Audit rows must follow all fit/selection rows.')
    linear=fit_world(graph,A,dep,fit_rows,families=('linear',))
    nonlinear=fit_world(graph,A,dep,fit_rows)
    errors={};predictions={}
    for label,w in [('linear',linear),('nonlinear',nonlinear)]:
        by_node={}
        for node in NODES:
            X,y=design(A,dep,node,w.parents[node],test_rows)
            by_node[node]=float(np.abs(y-w.models[node].predict(X)).mean())
        errors[label]=by_node
        yh=[];truth=[]
        for start in test_rows[::30]:
            H=min(30,int(test_rows[-1])-int(start)+1)
            path=rollout(w,A[start-w.max_lag-1:start],H,M=M,seed=int(start))
            yh.extend(path[0,:,:,IDX['rk']].mean(0).tolist())
            truth.extend(A[start:start+H,IDX['rk']].tolist())
        predictions[label]=float(np.abs(np.asarray(yh)-truth).mean())
    return {'version':VERSION,'available':True,'graph':graph.name,'graph_count':1,
            'training_rows':len(fit_rows),'independent_test_rows':len(test_rows),
            'mechanisms':{n:nonlinear.models[n].report() for n in NODES},
            'conditional_one_step':{'linear_mae':float(np.mean(list(errors['linear'].values()))),
                                    'nonlinear_mae':float(np.mean(list(errors['nonlinear'].values()))),
                                    'per_node_mae':errors},
            'recursive_rack_mae':predictions,'ground_truth_available':False,
            'limitation':'Single reference graph; observational suffix prediction only. Mechanism selection and empirical residuals do not validate intervention risk, missing confounders or parameter uncertainty.'}
