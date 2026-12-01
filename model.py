"""Only the final ProBio-FusePU ensemble; no competing baseline models.

Provenance: v12 'KmerQuartet_Cost115__SG', five fitted estimators,
with separate full-genome and k-mer-only fold-fitted preprocessors.
"""
import inspect
from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from configuration import (SEED, BERT_DIM, FEATURE_DIM, KMER_DIM, ENSEMBLE,
                           WEIGHT_FLOOR, WEIGHT_POWER, POSITIVE_COST)


def make_estimator(component, jobs=4, seed=SEED, quick=False):
    """Exact v12 base learner parameters; 'quick' is ONLY for unit tests."""
    n = 16 if quick else 400
    if component.startswith('RandomForest'):
        return RandomForestClassifier(n_estimators=n,n_jobs=jobs,random_state=seed)
    if component.startswith('ExtraTrees'):
        return ExtraTreesClassifier(n_estimators=n,n_jobs=jobs,random_state=seed)
    if component.startswith('GradientBoosting'):
        return GradientBoostingClassifier(n_estimators=(12 if quick else 200),
                                          max_features='sqrt',random_state=seed)
    if component.startswith('HistGradientBoosting'):
        return HistGradientBoostingClassifier(max_iter=(12 if quick else 250),random_state=seed)
    raise KeyError(f'Unexpected model component: {component}')


def preprocess(feature_view):
    """Same 4 blocks and dimension-normalized scaling as original BlockRankView."""
    d=BERT_DIM//3
    whole=ColumnTransformer(
        [('mean',StandardScaler(),slice(0,d)),
         ('max',StandardScaler(),slice(d,2*d)),
         ('std',StandardScaler(),slice(2*d,3*d)),
         ('kmer',StandardScaler(),slice(BERT_DIM,FEATURE_DIM))],
        transformer_weights={'mean':1/np.sqrt(d),'max':1/np.sqrt(d),
                             'std':1/np.sqrt(d),'kmer':1/np.sqrt(KMER_DIM)},
        remainder='drop',sparse_threshold=0)
    if feature_view not in ('full','kmer'):
        raise ValueError(f'Unknown feature view: {feature_view}')
    return whole


def fold_parts(y, groups, folds, seed):
    use_groups=np.unique(groups).size<len(groups)
    if use_groups:
        cv=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=seed)
        result=list(cv.split(np.zeros((len(y),1)),y,groups))
    else:
        cv=StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed)
        result=list(cv.split(np.zeros((len(y),1)),y))
    for tr,val in result:
        if np.unique(y[tr]).size<2 or np.unique(y[val]).size<2:
            raise ValueError('A cross-validation fold contains only one class')
        if use_groups and set(groups[tr])&set(groups[val]):
            raise AssertionError('Group leakage in CV')
    return result


def crossfit_teacher(X,y,groups,seed):
    """Train-only propensity heuristic; NOT a true biological class probability."""
    folds=min(3,int(np.bincount(y).min()))
    if folds<2:raise ValueError('Insufficient labeled samples for PU teacher')
    splits=None
    for nfold in range(folds,1,-1):
        try:
            splits=fold_parts(y,groups,nfold,seed)
            break
        except ValueError:
            continue
    if splits is None:raise ValueError('Cannot create leakage-safe teacher folds')
    predictions=np.empty(len(y),dtype=float)
    for fit,val in splits:
        model=LogisticRegression(C=.3,solver='liblinear',max_iter=1500,
                                 class_weight='balanced',random_state=seed)
        model.fit(X[fit],y[fit])
        predictions[val]=model.predict_proba(X[val])[:,1]
    return np.clip(predictions,.0001,.9999)


def confidence_weights(y,teacher_score):
    weights=np.ones(len(y),np.float64)
    u=y==0
    weights[u]=WEIGHT_FLOOR+(1-WEIGHT_FLOOR)*np.power(1-teacher_score[u],WEIGHT_POWER)
    return weights


def fit_one(estimator,X,y,sample_weight,seed):
    fitted=clone(estimator)
    # Historical supervised estimators keep fixed SEED=42; only PU fits
    # receive fold-specific random_state.
    if sample_weight is None:
        return fitted.fit(X,y)
    if 'random_state' in fitted.get_params(deep=False):
        fitted.set_params(random_state=seed)
    # All 5 chosen estimators support sample_weight; fail rather than silently change learning.
    if 'sample_weight' not in inspect.signature(fitted.fit).parameters:
        raise TypeError(f'{type(fitted).__name__} lacks sample_weight')
    return fitted.fit(X,y,sample_weight=sample_weight)


def fit_ensemble(X,y,groups,seed=SEED,jobs=4,quick=False,
                 original_oof=False,kmer_seed=None):
    """Fit five components using only this provided training portion.

    Full / kmer teacher estimators are cross-fitted inside that portion.
    Two independent genomic views are standardized using only this portion.
    """
    X=np.asarray(X,np.float32)
    y=np.asarray(y,dtype=np.int8)
    if X.ndim!=2 or X.shape[1]!=FEATURE_DIM or len(y)!=len(X):
        raise ValueError(f'Expected N x {FEATURE_DIM} features aligned to labels')
    if np.unique(y).size!=2:raise ValueError('Both evidence classes required')
    if kmer_seed is None:
        kmer_seed=seed
    preprocessors={}
    transforms={}
    for view in ('full','kmer'):
        trans=preprocess(view)
        Z=np.asarray(trans.fit_transform(X),np.float32)
        if view=='kmer':Z=Z[:,BERT_DIM:]
        preprocessors[view]=trans
        transforms[view]=Z
    models={}
    for view in ('full','kmer'):
        selected=[name for name in ENSEMBLE if name.endswith('_'+view)]
        teacher_needed=any('_cwPU_' in name for name in selected)
        weights=None
        working_seed=kmer_seed if view=='kmer' else seed
        # In the original v12 OOF, full-feature model scores inherited the
        # v3 supervised/cwPU fold seeds, whereas the kmer cost expert was new.
        teacher_seed=(working_seed if original_oof and view=='full'
                      else working_seed+17)
        if teacher_needed:
            teacher=crossfit_teacher(transforms[view],y,groups,teacher_seed)
            weights=confidence_weights(y,teacher)
        for component in selected:
            model=make_estimator(component,jobs,SEED,quick)
            w=None
            if '_cwPU_' in component:
                w=weights.copy()
                if 'pos115' in component:
                    w[y==1]*=POSITIVE_COST
            fit_seed=(working_seed if original_oof and view=='full'
                      else working_seed+31)
            models[component]=fit_one(model,transforms[view],y,w,fit_seed)
    return {'Preprocessors':preprocessors,'Models':models,'Weights':dict(ENSEMBLE),
            'FeatureDim':FEATURE_DIM,'TrainingSeed':seed}


def raw_predict(bundle,X):
    """Uncalibrated mixture of the five positive-class predictions."""
    X=np.asarray(X,np.float32)
    if X.ndim!=2 or X.shape[1]!=bundle['FeatureDim']:
        raise ValueError(f'Expected N x {bundle["FeatureDim"]} features')
    transformed={}
    for view,scaler in bundle['Preprocessors'].items():
        Z=np.asarray(scaler.transform(X),np.float32)
        transformed[view]=Z[:,BERT_DIM:] if view=='kmer' else Z
    scores=np.zeros(len(X),float)
    for name,weight in bundle['Weights'].items():
        view=name.rsplit('_',1)[-1]
        scores+=weight*bundle['Models'][name].predict_proba(transformed[view])[:,1]
    return scores
