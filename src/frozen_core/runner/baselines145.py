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

def smote_lr(X,y,out,seed,live):
    """Numeric variables standardized on Sub. For categorical / ordinal
    variables use observed categories, never fractional one-hot interpolation."""
    start=time.perf_counter()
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
    live["columns"]=[]
    for c in X.columns:
        if X[c].isna().all():
            continue
        pipe = (make_pipeline(SimpleImputer(strategy='most_frequent'),
                              OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1))
                if c in cats else make_pipeline(SimpleImputer(strategy='median'),StandardScaler()))
        a.append(pipe.fit_transform(X[[c]]))
        live["columns"].append((c,pipe,c in cats))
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
    lr.fit(train,yy)
    live["pipes"].append(lr)
    live["train_s"]+=time.perf_counter()-start
    return lr.predict_proba(frame(np.hstack(b)))[:,1],type(sampler).__name__,len(yy)

def predict(method,cfg,X,y,Xout,groups,ids,teacher=None,live=None):
    start=time.perf_counter()
    if live is None: live={}
    live.update(pipes=[],train_s=0.)
    runner=F.MethodRunner(cfg)
    y,groups,ids=np.asarray(y,dtype=int),np.asarray(groups),np.asarray(ids)
    if not (len(X)==len(groups)==len(y)==len(set(ids))==len(ids)):
        raise ValueError('Sub identity mismatch')
    seed=cfg.random_state
    audit=dict(method=method,fit_ids=ids.tolist(),groups=groups.tolist(),seed=seed,searches=0,
               fits=1,preprocess='Sub median/scale + modal/OHE',validation='paired RAW/Platt MCC search on Val')
    def fit(model,tr,out):
        tic=time.perf_counter()
        pipe=make_pipeline(F.PreprocessorFactory.build(X.iloc[tr]),model)
        pipe.fit(X.iloc[tr],y[tr])
        live["train_s"]+=time.perf_counter()-tic
        if len(tr)==len(y):live["pipes"].append(pipe)
        return pipe.predict_proba(out)[:,1]
    whole=np.arange(len(y))
    if method in KD:
        if teacher is None: raise ValueError('Require matched OOF teacher')
        stack=np.asarray(teacher['stack'])
        if stack.shape!=(len(y),3) or len(teacher['train'])!=len(y):
            raise ValueError('Expected Sub OOF LR, RF, XGB')
        p=runner.predict_method_prepared(method,X,y,Xout,
             ensemble_teacher_prob=teacher['train'],single_teacher_prob=stack[:,1],
             ensemble_teacher_stack_train=stack.T)
        audit.update(teacher='RF OOF' if method in ('Yang-ATD-adapted','CalibKD') else 'OOF expert stack' if method=='UMKD-UDD-adapted' else 'matched ensemble OOF',
                     teacher_hash=hashlib.sha256(stack.tobytes()+np.asarray(teacher['train']).tobytes()).hexdigest())
    elif method in CLASSIC:
        p=runner.predict_method_prepared(method,X,y,Xout)
    elif method in ['AdaBoost','RUSBoost']:
        clf=AdaBoostClassifier if method=='AdaBoost' else RUSBoostClassifier
        p=fit(clf(n_estimators=50,learning_rate=1.,algorithm='SAMME.R',random_state=seed),whole,Xout)
    elif method=='SMOTE + LR':
        p,sampler,total=smote_lr(X,y,Xout,seed,live)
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
            tic=time.perf_counter()
            meta=LogisticRegression(max_iter=3000,random_state=seed).fit(oof,y)
            live.update(meta=meta,train_s=live['train_s']+time.perf_counter()-tic)
            audit.update(stack_oof=oof.tolist(),stack_test_and_val=scores.tolist())
            p=meta.predict_proba(scores)[:,1]
            audit['fits']=19
    else:
        raise KeyError(method)
    if method in CLASSIC+KD:
        live["pipes"].append(runner.baseline_model)
        live["train_s"]=runner.baseline_fit_end-start
    if len(p)!=len(Xout) or not np.isfinite(p).all() or min(p)<0 or max(p)>1:
        raise ValueError('invalid prediction')
    audit.update(seconds=time.perf_counter()-start,prediction_hash=hashlib.sha256(np.asarray(p).tobytes()).hexdigest())
    return p,audit

def run(method,cfg,X,y,groups,ids,sub,val,test,teacher=None):
    for a,b in [(sub,val),(sub,test),(val,test)]:
        if set(groups[a])&set(groups[b]): raise ValueError('group leakage')
    live={}
    shared=teacher.get("seconds") if method in KD and teacher else 0.
    if method in KD:
        if teacher is None or not np.array_equal(teacher['ids'],sub):
            raise ValueError('Mismatched OOF Sub positions')
        teacher=dict(train=teacher['train'],stack=np.asarray(teacher['cal']).T)
    p,a=predict(method,cfg,X.iloc[sub],y[sub],X.iloc[np.r_[val,test]],groups[sub],ids[sub],teacher,live)
    z=object.__new__(F.ExperimentRunner)
    z.cfg=cfg
    z.baseline_variants=[]
    start=time.perf_counter()
    choice=z._evaluate_rcf_candidate(y[val],method,p[:len(val)],np.zeros(len(val)))
    post_s=time.perf_counter()-start
    cal=choice['calibrator']
    raw=p[len(val):]
    prob=cal.transform(raw) if cal is not None else F.sanitize_probabilities(raw)
    a.update(val_ids=ids[val].tolist(),predict_ids=ids[test].tolist(),raw=raw.tolist(),
             calibration=choice['calibration_mode'],threshold=choice['threshold'],prob=prob.tolist(),
             prediction=(prob>=choice['threshold']).astype(int).tolist(),val_raw=p[:len(val)].tolist())
    import protocol
    a['variants']=[]
    for item,vp in z.baseline_variants:
        obj=item.pop('calibrator')
        if obj is not None:
            if obj.failed or obj.model is None:
                raise ValueError('Platt fit unsuccessful')
            item.update(slope=float(obj.model.coef_[0,0]),intercept=float(obj.model.intercept_[0]),
                        eps=obj.eps)
        item['val_prob']=vp.tolist()
        a['variants'].append(item)
        if item['calibration_mode']==a['calibration']: a['val_prob']=vp.tolist()
    assert 'val_prob' in a
    a['calibrator_fits']=sum('slope' in item for item in a['variants'])
    train_s=live.pop('train_s')
    live.update(method=method,threshold=a['threshold'],cal=cal)
    manifest=dict(classifiers=[],calibration=a['calibration'],threshold=a['threshold'],
                  student=method in KD,teacher=False,teacher_training=method in KD)
    for pipe in live['pipes']:
        if method in KD:
            tp,temp,lam=pipe.fit_targets
            lam=np.where(np.isfinite(lam),lam,pipe.fixed_lambda if pipe.fixed_lambda is not None else pipe.lambda_kd)
            ws,wk=pipe.training_weights
            a['student_train']=dict(teacher=tp,T=temp,lam=np.clip(lam,0,.99),ws=ws,wk=wk,epochs=len(pipe.loss_log))
            manifest['classifiers'].append(dict(model=type(pipe.student).__name__,
                parameters=sum(w.numel() for w in pipe.student.parameters())))
            live['student']=(pipe.preprocessor,pipe.student)
        else:
            model=pipe[-1]
            info=dict(model=type(model).__name__,random_state=getattr(model,'random_state',None),
                      n_features=int(model.n_features_in_))
            if hasattr(model,'estimators_'): info['trees_or_members']=len(model.estimators_)
            elif hasattr(model,'n_estimators'): info['trees_or_members']=model.n_estimators
            if hasattr(model,'coef_'): info.update(coef=model.coef_,intercept=model.intercept_)
            manifest['classifiers'].append(info)
    if method in KD: live.pop('pipes')
    if method=='Soft Voting': manifest['weights']=[1/3]*3
    if 'meta' in live:
        manifest.update(meta='LR',weights=live['meta'].coef_,intercept=live['meta'].intercept_)
    blob=pickle.dumps(live,protocol=5)
    cost=dict(bytes_pickle=len(blob),sha256=hashlib.sha256(blob).hexdigest(),
              train_s=train_s,post_s=post_s,teacher_shared_s=shared,
              full_train_s=train_s+post_s+shared if shared is not None else None,
              fits=a['fits'],calibrator_fits=a['calibrator_fits'])
    for label,batch in [('single',X.iloc[test[:1]]),('batch',X.iloc[test])]:
        warm,pred=deploy(live,batch)
        if label=='batch':
            # The pipeline and the serialized deployment payload are the same
            # fitted model evaluated through two numeric backends.  Require
            # float32-level agreement without changing p, threshold, or labels.
            np.testing.assert_allclose(warm,prob,rtol=0,atol=1e-6)
            np.testing.assert_array_equal(pred,a['prediction'])
        start=time.perf_counter()
        for _ in range(5):deploy(live,batch)
        cost[label+'_seconds']=(time.perf_counter()-start)/5
        cost[label+'_n']=len(batch)
    cost['peak_bytes']=protocol.peak()
    a.update(cost=cost,deployment=manifest)
    return json.loads(json.dumps(a,allow_nan=False,default=lambda v:v.tolist()))

def deploy(bundle,X):
    """Inference from the exact deployment payload. Calibration precedes thresholding."""
    import pandas as pd
    import torch
    if 'student' in bundle:
        pre,net=bundle['student']
        features=pre.transform(X)
        if hasattr(features,'toarray'): features=features.toarray()
        with torch.no_grad():
            raw=F.sanitize_probabilities(torch.sigmoid(net(torch.tensor(features,dtype=torch.float32))).numpy())
    else:
        if 'columns' in bundle:
            x=pd.DataFrame(np.hstack([pipe.transform(X[[c]]) for c,pipe,_ in bundle['columns']]))
            for j,(_,_,cat) in enumerate(bundle['columns']):
                if cat:x[j]=x[j].astype(str)
            X=x
        values=np.column_stack([pipe.predict_proba(X)[:,1] for pipe in bundle['pipes']])
        if 'meta' in bundle: raw=bundle['meta'].predict_proba(values)[:,1]
        else: raw=values.mean(axis=1)
        if bundle['method'] in CLASSIC:raw=F.sanitize_probabilities(raw)
    cal=bundle['cal']
    p=cal.transform(raw) if cal is not None else F.sanitize_probabilities(raw)
    return p,(p>=bundle['threshold']).astype(int)
