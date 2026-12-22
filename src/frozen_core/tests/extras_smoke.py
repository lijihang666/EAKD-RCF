"""From standalone root: python -B tests/extras_smoke.py DATA_DIR [WDBC_OUTER_JSON_GZ]"""
from pathlib import Path
import sys, json, gzip
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import baselines as b
import diagnostics_extra as e
import splits
import learning as L

def write(path,obj):
    path.write_text(json.dumps(obj,default=lambda a:a.tolist(),allow_nan=False),encoding='utf8')

def main(data,record=None):
    out=ROOT/'diagnostics'
    out.mkdir(exist_ok=True)
    (ROOT/'reports').mkdir(exist_ok=True)
    d='WDBC'
    X,y,ids,g=splits.load(d,data)
    ix=splits.split(d,y,g,0,0)
    s,v,u=ix['sub'],ix['val'],ix['test']
    c=L.config(0)
    meta=dict(dataset=d,repeat=0,fold=0,status='P2_SMOKE_ONLY')
    log=[]
    for method in ['LR']+b.NEW:
        a=b.run(method,c,X,y,g,ids,s,v,u)
        a.update(meta,cfg_hash=L.digest(vars(c)))
        write(out/(method.replace(' ','_')+'.json'),a)
        assert np.isfinite(a['prob']).all() and set(a['fit_ids']).isdisjoint(a['predict_ids'])
        log.append({k:v for k,v in a.items() if not isinstance(v,list)})
    pd.DataFrame(log).to_csv(ROOT/'reports'/'baseline_smoke.csv',index=False)
    try:
        pos=np.r_[np.where(y[s]==0)[0][:8],np.where(y[s]==1)[0][:3]]
        b.smote_lr(X.iloc[s[pos]],y[s[pos]],X.iloc[v],42)
        raise AssertionError('k=5 support check')
    except b.Unsupported: pass
    alt,va=e.redivide(ix['train'],y,g,43)
    assert set(alt)!=set(s)
    intervention=dict(alt_sub=ids[alt],alt_val=ids[va],status='scope checks only',ir=[],flips=[])
    for r in [5,10,20,50,100]:
        try:
            take,a=e.resample_sub(y[s],g[s],ids[s],r,42)
            intervention['ir'].append(a)
        except b.Unsupported as err:
            intervention['ir'].append(dict(target=r,NA=str(err)))
    strat=[e.stratify(dataset,splits.load(dataset,data)[1]) for dataset in splits.CORE]
    pd.DataFrame(strat).to_csv(out/'natural_strata.csv',index=False)
    if record is None: return
    with gzip.open(record,'rt',encoding='utf8') as stream: old=json.load(stream)
    import protocol
    ctx=old["context"]
    assert ctx["dataset"]==d and ctx["repeat"]==ctx["fold"]==0
    assert ctx["nested"] and ctx["protocol"]=="M12-S" and ctx["endpoint"]=="outer"
    assert ctx["code"]==protocol.fingerprint()
    assert ctx["roles"]==L.digest([ids,g,ix])
    ym=y.copy()
    ym[u]=-1
    assert ctx["input_sha"]==L.sha(pd.util.hash_pandas_object(X).values.tobytes()+ym.tobytes())
    mark=L.read(Path(record).with_name("outer.done.json"))
    assert mark["sha"]==L.sha(Path(record).read_bytes()) and mark["id"]==old["id"]==L.digest(ctx)
    t=old["teacher"]
    for k in ['ids','train','predict_ids','cal','stack','weights']: t[k]=np.asarray(t[k])
    assert np.array_equal(t['ids'],s) and np.array_equal(t['predict_ids'],np.r_[v,u])
    assert np.array_equal(old['sample_ids'],ids)
    for rate in (0,.05,.10,.20):
        for name,src in [('teacher_degradation',t['train']),('label_noise',y[s])]:
            _,rec=e.intervene(ids[s],src,rate,42,name)
            intervention['flips'].append(rec)
    write(out/'interventions.json',intervention)
    costs=[]
    capture=e.GradientLog()
    predictions={}
    for key,arch in [('A','64-32'),('REL_FIXED','64-32'),('A','32')]:
        model,info=L.student(e.architecture(c,arch),X,y,t,key,observer=capture if not costs else None)
        if not costs:
            assert capture.rows
            pd.DataFrame(capture.rows).to_csv(out/'gradient_smoke.csv',index=False)
            del model.observe_batch
        cost=e.cost('pure_student',model,model.predict_proba,X.iloc[u])
        cost.update(key=key,arch=arch,epochs=info['epochs'],train_s=info['seconds'],sha=info['model_sha'])
        costs.append(cost)
        predictions[key+'_'+arch]=model.predict_proba(X.iloc[u])
    write(out/'student_only.json',dict(meta,**predictions,ids=ids[u],fit_ids=ids[s],teacher=e.h(t['train']),cost=costs))
    a=e.analyze(y[s],t['train'],t['cal'].T,'Sub_OOF',meta)
    q=t['stack'][:,len(v):].T
    z=e.analyze(y[u],q@t['weights'],q,'Test_after_lock',meta,predictions['A_64-32'],predictions['REL_FIXED_64-32'])
    for name,df,h in zip(['01_entropy_interval_analysis','02_teacher_disagreement_analysis','03_class_conditional_reliability'],a,z):
        pd.concat([df,h],ignore_index=True).to_csv(out/(name+'.csv'),index=False)
    metrics=[]
    for name,p in predictions.items():
        score,tab=e.calibration(y[u],p,y[s].mean(),out/(name+'.png'))
        metrics.append(dict(meta,student=name,**score))
        tab.to_csv(out/(name+'_bins.csv'),index=False)
    pd.DataFrame(metrics).to_csv(out/'student_quality.csv',index=False)

if __name__=='__main__':
    main(*sys.argv[1:])

