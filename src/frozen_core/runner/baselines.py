"""Single-Sub fair comparators. Xout contains ordered Val then evaluation features."""
import json, hashlib, time, pickle
from pathlib import Path
import numpy as np
from sklearn.ensemble import AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from imblearn.ensemble import RUSBoostClassifier
from imblearn.over_sampling import SMOTE, SMOTENC, SMOTEN
import core as F

CLASSIC = ['LR','RF','XGBoost','BalancedRF','EasyEnsemble']
KD = ['KD','Yang-ATD-adapted','BKD','CBD','CalibKD','CCKD','SRW-KD','UMKD-UDD-adapted','CB-DistillGrad']
NEW = ['AdaBoost','RUSBoost','Soft Voting','Stacking','SMOTE + LR']
# Class-weighted LR already exists as LR. No additional run.
class Unsupported(ValueError):
    pass

def smote_lr(X,y,out,seed):
    """Numeric variables standardized on Sub. For categorical / ordinal
    variables use observed categories, never fractional one-hot interpolation."""
    import pandas as pd
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler, OrdinalEncoder
    if np.bincount(y,minlength=2).min() < 6:
        raise Unsupported('SMOTE k=5 requires 6 examples of each class')
    cats = set(X.select_dtypes(exclude='number').columns)
    cats.update(set(X.columns)&{'sex','cp','fbs','restecg','exang','slope','ca','thal',
                                'bi_rads','shape','margin','density'})
    if list(X.columns)==['f%d'%i for i in range(1,10)]: # BCWO ordinal ratings
        cats.update(X.columns)
    if list(X.columns)==['f%d'%i for i in range(19)]: # Hepatitis
        cats.update('f%d'%i for i in list(range(1,13))+[18])
    a,b=[],[]
    for c in X.columns:
        if X[c].isna().all():
            continue
        pipe = (make_pipeline(SimpleImputer(strategy='most_frequent'),
                              OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))
                if c in cats else make_pipeline(SimpleImputer(strategy='median'),StandardScaler()))
        a.append(pipe.fit_transform(X[[c]]))
        b.append(pipe.transform(out[[c]]))
    mask=[c in cats for c in X.columns if X[c].notna().any()]
    sampler=(SMOTEN(random_state=seed) if all(mask) else
             SMOTENC(categorical_features=mask,random_state=seed) if any(mask) else SMOTE(random_state=seed))
    xx,yy=sampler.fit_resample(np.hstack(a),y)
    def frame(z):
        x=pd.DataFrame(z)
        for j,cat in enumerate(mask):
            if cat: x[j]=x[j].astype(str)
        return x
    train=frame(xx)
    lr=make_pipeline(F.PreprocessorFactory.build(train),LogisticRegression(max_iter=3000,random_state=seed))
    return lr.fit(train,yy).predict_proba(frame(np.hstack(b)))[:,1],type(sampler).__name__,len(yy)

def predict(method,cfg,X,y,Xout,groups,ids,teacher=None):
    start=time.perf_counter()
    y,groups,ids=np.asarray(y,dtype=int),np.asarray(groups),np.asarray(ids)
    if not (len(X)==len(groups)==len(y)==len(set(ids))==len(ids)):
        raise ValueError('Sub identity mismatch')
    seed=cfg.random_state
    audit=dict(method=method,fit_ids=ids.tolist(),groups=groups.tolist(),seed=seed,searches=0,
               fits=1,preprocess='Sub median/scale + modal/OHE',validation='paired RAW/Platt MCC search on Val')
    def fit(model,tr,out):
        pipe=make_pipeline(F.PreprocessorFactory.build(X.iloc[tr]),model)
        pipe.fit(X.iloc[tr],y[tr])
        return pipe.predict_proba(out)[:,1]
    whole=np.arange(len(y))
    if method in KD:
        if teacher is None: raise ValueError('Require matched OOF teacher')
        stack=np.asarray(teacher['stack'])
        if stack.shape!=(len(y),3) or len(teacher['train'])!=len(y):
            raise ValueError('Expected Sub OOF LR, RF, XGB')
        p=F.MethodRunner(cfg).predict_method_prepared(method,X,y,Xout,
             ensemble_teacher_prob=teacher['train'],single_teacher_prob=stack[:,1],
             ensemble_teacher_stack_train=stack.T)
        audit.update(teacher='RF OOF' if method in ('Yang-ATD-adapted','CalibKD') else 'OOF expert stack' if method=='UMKD-UDD-adapted' else 'matched ensemble OOF',
                     teacher_hash=hashlib.sha256(stack.tobytes()+np.asarray(teacher['train']).tobytes()).hexdigest())
    elif method in CLASSIC:
        p=F.MethodRunner(cfg).predict_method_prepared(method,X,y,Xout)
    elif method in ['AdaBoost','RUSBoost']:
        clf=AdaBoostClassifier if method=='AdaBoost' else RUSBoostClassifier
        p=fit(clf(n_estimators=50,learning_rate=1.,algorithm='SAMME.R',random_state=seed),whole,Xout)
    elif method=='SMOTE + LR':
        p,sampler,total=smote_lr(X,y,Xout,seed)
        audit.update(sampler=sampler,train_after_sampling=total,preprocess='Sub median/scale + modal/ordinal, resample, OHE/scale')
    elif method in ['Soft Voting','Stacking']:
        def stack(tr,out):
            models=F.TeacherFactory.build_teachers(cfg)
            return np.column_stack([fit(models[k],tr,out) for k in ('LR','RF','XGB')])
        scores=stack(whole,Xout)
        audit['fits']=3
        if method=='Soft Voting':
            p=scores.mean(axis=1)
        else:
            if np.bincount(y,minlength=2).min()<5:
                raise Unsupported('Stacking requires five folds with class support')
            cv=StratifiedGroupKFold if len(set(groups))<len(groups) else StratifiedKFold
            oof=np.full((len(X),3),np.nan)
            audit['stacking']=[]
            for tr,va in cv(5,shuffle=True,random_state=seed).split(X,y,groups):
                if set(groups[tr])&set(groups[va]): raise ValueError('group overlap')
                oof[va]=stack(tr,X.iloc[va])
                audit['stacking'].append(dict(fit=ids[tr].tolist(),predict=ids[va].tolist()))
            if not np.isfinite(oof).all(): raise ValueError('invalid OOF')
            p=LogisticRegression(max_iter=3000,random_state=seed).fit(oof,y).predict_proba(scores)[:,1]
            audit['fits']=19
    else:
        raise KeyError(method)
    if len(p)!=len(Xout) or not np.isfinite(p).all() or min(p)<0 or max(p)>1:
        raise ValueError('invalid prediction')
    audit.update(seconds=time.perf_counter()-start,prediction_hash=hashlib.sha256(np.asarray(p).tobytes()).hexdigest())
    return p,audit

def run(method,cfg,X,y,groups,ids,sub,val,test,teacher=None):
    for a,b in [(sub,val),(sub,test),(val,test)]:
        if set(groups[a])&set(groups[b]): raise ValueError('group leakage')
    if method in KD:
        if teacher is None or not np.array_equal(teacher['ids'],sub):
            raise ValueError('Mismatched OOF Sub positions')
        teacher=dict(train=teacher['train'],stack=np.asarray(teacher['cal']).T)
    p,a=predict(method,cfg,X.iloc[sub],y[sub],X.iloc[np.r_[val,test]],groups[sub],ids[sub],teacher)
    z=object.__new__(F.ExperimentRunner)
    z.cfg=cfg
    choice=z._evaluate_rcf_candidate(y[val],method,p[:len(val)],np.zeros(len(val)))
    cal=choice['calibrator']
    raw=p[len(val):]
    prob=cal.transform(raw) if cal is not None else F.sanitize_probabilities(raw)
    a.update(val_ids=ids[val].tolist(),predict_ids=ids[test].tolist(),raw=raw.tolist(),
             calibration=choice['calibration_mode'],threshold=choice['threshold'],prob=prob.tolist(),
             prediction=(prob>=choice['threshold']).astype(int).tolist(),val_raw=p[:len(val)].tolist())
    return a


