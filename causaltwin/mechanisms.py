"""Generic additive regressions with chronological family selection.

The suffix is a tuning set, not an independent test of the refitted mechanism.
Input/basis scaling during selection uses the chronological prefix only. After
selection the chosen family is refitted on every supplied row. No causal effect,
model-family coverage, or intervention safety follows from prediction accuracy.
"""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

VERSION='additive-mechanism-v1'
FAMILIES=('linear','quadratic','tanh2','tanh4')
RIDGE=1e-4


def _matrix(X,n_features=None):
    try:
        if np.iscomplexobj(X):
            raise ValueError('Complex predictors are unsupported.')
        values=np.asarray(X,dtype=float)
    except (TypeError,ValueError,OverflowError) as error:
        raise ValueError('Predictors must be a finite numeric matrix.') from error
    if values.ndim!=2 or (n_features is not None and values.shape[1]!=n_features) or not np.isfinite(values).all():
        raise ValueError('Predictors must be a finite matrix with the fitted feature count.')
    return values


def _response(y,n_rows):
    try:
        if np.iscomplexobj(y):
            raise ValueError('Complex responses are unsupported.')
        values=np.asarray(y,dtype=float)
    except (TypeError,ValueError,OverflowError) as error:
        raise ValueError('Response must be a finite numeric vector.') from error
    if values.ndim!=1 or len(values)!=n_rows or not np.isfinite(values).all():
        raise ValueError('Response must be a finite vector matching predictor rows.')
    return values


def _statistics(values):
    if values.shape[1]==0:
        return np.empty(0),np.empty(0),np.empty(0,dtype=bool)
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        mean=values.mean(axis=0)
        scale=values.std(axis=0)
    flat=scale==0
    scale=np.where(flat,1.,scale)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError('Nonfinite predictor statistics.')
    return mean,scale,flat


def _basis(X,family,mean,scale):
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        z=(X-mean)/scale
        if family=='quadratic':
            basis=np.column_stack((z,z*z))
        elif family=='tanh2':
            basis=np.tanh(z/2.)
        elif family=='tanh4':
            basis=np.tanh(z/4.)
        else:
            basis=z
    if not np.isfinite(basis).all():
        raise ValueError('Nonfinite transformed predictors.')
    return basis


@dataclass
class AdditiveMechanism:
    family: str
    input_mean: np.ndarray
    input_scale: np.ndarray
    basis_mean: np.ndarray
    basis_scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    support_min: np.ndarray
    support_max: np.ndarray
    _metadata: dict

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError('Unknown mechanism family.')
        for name in ('input_mean','input_scale','basis_mean','basis_scale','coefficients','support_min','support_max'):
            value=np.asarray(getattr(self,name),float)
            if value.ndim!=1 or not np.isfinite(value).all():
                raise ValueError('Finite one-dimensional mechanism parameters required.')
            setattr(self,name,value.copy())
        n=len(self.input_mean)
        width=2*n if self.family=='quadratic' else n
        if (len(self.input_scale)!=n or len(self.support_min)!=n or len(self.support_max)!=n
                or any(len(getattr(self,name))!=width for name in ('basis_mean','basis_scale','coefficients'))
                or (self.input_scale<=0).any() or (self.basis_scale<=0).any()
                or (self.support_min>self.support_max).any() or not np.isfinite(self.intercept)):
            raise ValueError('Inconsistent or nonfinite mechanism parameters.')
        self.intercept=float(self.intercept)
        self._metadata=deepcopy(self._metadata)

    @property
    def selected_family(self):
        return self.family

    def predict(self,X):
        X=_matrix(X,len(self.input_mean))
        try:
            with np.errstate(over='raise',invalid='raise',divide='raise'):
                basis=_basis(X,self.family,self.input_mean,self.input_scale)
                normalized=(basis-self.basis_mean)/self.basis_scale
                prediction=self.intercept+normalized@self.coefficients
        except (FloatingPointError,np.linalg.LinAlgError) as error:
            raise ValueError('Nonfinite or overflowing mechanism forecast.') from error
        if not np.isfinite(prediction).all():
            raise ValueError('Nonfinite mechanism forecast.')
        return prediction

    def infer_noise(self,X,y):
        prediction=self.predict(X)
        response=_response(y,len(prediction))
        try:
            with np.errstate(over='raise',invalid='raise'):
                noise=response-prediction
        except FloatingPointError as error:
            raise ValueError('Nonfinite mechanism noise inversion.') from error
        if not np.isfinite(noise).all():
            raise ValueError('Nonfinite mechanism noise inversion.')
        return noise

    def support(self,X):
        X=_matrix(X,len(self.input_mean))
        outside=(X<self.support_min)|(X>self.support_max)
        mask=outside.any(axis=1)
        return {'fraction':float(mask.mean()) if len(mask) else 0.,'mask':mask.tolist(),
                'feature_mask':outside.tolist(),
                'scope':'Marginal ranges of final supplied training rows only; no joint-support or causal-validity guarantee.'}

    def report(self):
        result=deepcopy(self._metadata)
        result.update(version=VERSION,selected_family=self.family,chosen_family=self.family,
                      n_features=len(self.input_mean),ridge=RIDGE,
                      parameters={'input_mean':self.input_mean.tolist(),'input_scale':self.input_scale.tolist(),
                                  'basis_mean':self.basis_mean.tolist(),'basis_scale':self.basis_scale.tolist(),
                                  'coefficients':self.coefficients.tolist(),'intercept':self.intercept},
                      support={'min':self.support_min.tolist(),'max':self.support_max.tolist(),
                               'scope':'Marginal ranges of all supplied rows after refitting; not joint support.'})
        return result

    @classmethod
    def from_report(cls,report):
        if report.get('version')!=VERSION:
            raise ValueError('Unsupported mechanism report version.')
        p=report['parameters']
        metadata={k:deepcopy(v) for k,v in report.items() if k not in
                  ('parameters','support','version','selected_family','chosen_family','n_features','ridge')}
        return cls(report['selected_family'],p['input_mean'],p['input_scale'],p['basis_mean'],
                   p['basis_scale'],p['coefficients'],p['intercept'],report['support']['min'],
                   report['support']['max'],metadata)


def _fit(X,y,family):
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            mean,scale,flat=_statistics(X)
            raw=_basis(X,family,mean,scale)
            basis_mean,basis_scale,_=_statistics(raw)
            basis=(raw-basis_mean)/basis_scale
            intercept=float(y.mean())
            if basis.shape[1]:
                gram=basis.T@basis+RIDGE*len(X)*np.eye(basis.shape[1])
                coef=np.linalg.solve(gram,basis.T@(y-intercept))
            else:
                coef=np.empty(0)
    except (FloatingPointError,np.linalg.LinAlgError) as error:
        raise ValueError('Nonfinite or numerically invalid mechanism fit.') from error
    model=AdditiveMechanism(family,mean,scale,basis_mean,basis_scale,coef,intercept,
                            X.min(axis=0),X.max(axis=0),{'flat_features':np.flatnonzero(flat).tolist()})
    return model


def fit_mechanism(X,y,families=FAMILIES,min_gain=.02):
    """Fit an additive mechanism, retaining linear unless tuning gain is sufficient.

    The chronological split targets 70/30; near the minimum it reserves at least
    40 suffix rows and 80 prefix rows. Fewer than 120 supplied rows fail explicitly.
    Candidate standardization and ridge normalization consume prefix rows only.
    The selected candidate is then refitted on ALL supplied rows; suffix errors
    remain model-selection diagnostics and are not an independent test score.
    """
    X=_matrix(X)
    y=_response(y,len(X))
    if len(X)<120:
        raise ValueError('At least 120 rows required for 80 training and 40 selection observations.')
    if isinstance(families,str):
        raise ValueError('Families must be an iterable of supported names including linear.')
    try:
        families=tuple(dict.fromkeys(families))
    except (TypeError,ValueError) as error:
        raise ValueError('Supported mechanism family names required.') from error
    if not families or 'linear' not in families or any(f not in FAMILIES for f in families):
        raise ValueError('Supported families including the linear baseline required.')
    if isinstance(min_gain,bool):
        raise ValueError('Relative selection gain must lie between zero and one.')
    try:
        min_gain=float(min_gain)
    except (TypeError,ValueError,OverflowError) as error:
        raise ValueError('Relative selection gain must lie between zero and one.') from error
    if not np.isfinite(min_gain) or not 0<=min_gain<=1:
        raise ValueError('Relative selection gain must lie between zero and one.')
    n_train=min((7*len(X))//10,len(X)-40)
    if n_train<80:
        raise ValueError('At least 80 chronological training rows required.')
    train_X,validation_X=X[:n_train],X[n_train:]
    train_y,validation_y=y[:n_train],y[n_train:]
    losses={}
    candidate_statistics={}
    for family in families:
        candidate=_fit(train_X,train_y,family)
        residual=candidate.infer_noise(validation_X,validation_y)
        try:
            with np.errstate(over='raise',invalid='raise'):
                loss=float(np.mean(residual*residual))
        except FloatingPointError as error:
            raise ValueError('Nonfinite mechanism selection loss.') from error
        if not np.isfinite(loss):
            raise ValueError('Nonfinite mechanism selection loss.')
        losses[family]=loss
        candidate_statistics[family]={'basis_mean':candidate.basis_mean.tolist(),
                                      'basis_scale':candidate.basis_scale.tolist()}
    best=min(families,key=lambda family:(losses[family],family!='linear'))
    relative_gain=(losses['linear']-losses[best])/losses['linear'] if losses['linear']>0 else 0.
    chosen=best if best!='linear' and relative_gain>=min_gain else 'linear'
    model=_fit(X,y,chosen)
    prefix_mean,prefix_scale,_=_statistics(train_X)
    model._metadata.update(candidate_losses=losses,families_requested=list(families),
        min_gain=float(min_gain),relative_selection_gain=float((losses['linear']-losses[chosen])/losses['linear']) if losses['linear'] else 0.,
        selection_train_count=n_train,selection_count=len(X)-n_train,fit_count=len(X),
        selection_scope='Chronological suffix used for family tuning; not independent test evidence. Winner refitted on all supplied rows.',
        selection_statistics={'input_mean':prefix_mean.tolist(),'input_scale':prefix_scale.tolist(),
                              'candidate_basis':candidate_statistics},
        transform={'linear':'standardized inputs','quadratic':'standardized inputs plus their squares; no interactions',
                   'tanh2':'tanh((x-training_mean)/(2*training_std))',
                   'tanh4':'tanh((x-training_mean)/(4*training_std))'}[chosen])
    return model
