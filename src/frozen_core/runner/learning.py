"""Independent, scoped teacher/student fitting. All indices refer to source positions."""
import hashlib, time, json, pickle
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
import core as F
from selection import names,inputs
F.torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(o):return sha(json.dumps(o,sort_keys=True,default=lambda a:a.tolist(),allow_nan=False).encode())
def config(i):
    params=read(ROOT/'configs/formal_main_experiment.json')
    assert params['random_state']==42 and params['blend_teacher_weight']==.25
    params['random_state']+=i
    return F.ExperimentConfig(**params)
def folds(y,g,c,k=5,cal=False):
    if min(np.bincount(y,minlength=2))<k:raise ValueError('Insufficient fold support')
    if len(np.unique(g))<len(g):
        cv=StratifiedGroupKFold(k,shuffle=True,random_state=c.random_state)
    else:cv=StratifiedKFold(k,shuffle=not cal,random_state=None if cal else c.random_state)
    pairs=list(cv.split(np.zeros(len(y)),y,g))
    for a,b in pairs:
        assert not set(g[a])&set(g[b]) and len(set(y[a]))==2 and len(set(y[b]))==2
    assert sorted(np.concatenate([b for a,b in pairs]))==list(range(len(y)))
    return pairs

class Teachers:
    def __init__(self,X,y,groups,c,historical=False):
        self.X,self.y,self.g,self.cfg,self.historical=X,y,groups,c,historical
        self.logs=[]
    def fit(self,a,b):
        y=self.y[a]; c=self.cfg
        assert not set(self.g[a])&set(self.g[b]) and set(y)=={0,1}
        models=F.TeacherFactory.build_teachers(c)
        assert list(models)==names
        x=self.X.iloc[a].reset_index(drop=True);z=self.X.iloc[b].reset_index(drop=True)
        cv=folds(y,self.g[a],c,c.calibration_cv,True)
        pre=F.PreprocessorFactory.build(x)
        xp=pre.fit_transform(x);zp=pre.transform(z)
        raw=[];cal=[];betas={};hashes={};pred_s=0.
        for name,m in models.items():
            if name=='XGB':
                clf=m.fit(xp,y)
                start=time.perf_counter()
                p=q=F.sanitize_probabilities(clf.predict_proba(zp)[:,1])
            else:
                estimator=m if self.historical else make_pipeline(F.PreprocessorFactory.build(x),m)
                inp,out=(xp,zp) if self.historical else (x,z)
                clf=F.make_calibrated_classifier(estimator,method='sigmoid',cv=cv).fit(inp,y)
                start=time.perf_counter()
                q=F.sanitize_probabilities(clf.predict_proba(out)[:,1])
                members=clf.calibrated_classifiers_
                p=F.sanitize_probabilities(np.mean([F.sanitize_probabilities(t.estimator.predict_proba(out)[:,1]) for t in members],axis=0))
                betas[name]=[[t.calibrators[0].a_,t.calibrators[0].b_] for t in members]
            pred_s+=time.perf_counter()-start
            if not hasattr(self,'live'): self.live={}
            self.live[name]=(pre if name=='XGB' else None,clf)
            hashes[name]=sha(pickle.dumps((pre,clf),protocol=5))
            raw.append(p);cal.append(q)
        self.logs.append(dict(fit_ids=a,predict_ids=b,calibration=[(a[i],a[j]) for i,j in cv],
            sigmoid_ab=betas,model_sha=hashes,raw=raw,cal=cal,pred_s=pred_s))
        return np.stack(raw),np.stack(cal)
    def oof(self,u,nested):
        y=self.y[u];raw=np.zeros((3,len(u)));cal=raw.copy();soft=np.zeros(len(u));children=[]
        for a,b in folds(y,self.g[u],self.cfg):
            raw[:,b],cal[:,b]=self.fit(u[a],u[b])
            if nested:
                d=self.oof(u[a],False)
                d['target']=u[b];children.append(d)
                soft[b]=np.average(cal[:,b],axis=0,weights=d['weights'])
        rb=np.mean((raw-y)**2,axis=1)
        quality=(1/(rb+1e-6))**self.cfg.teacher_weight_power
        w=quality/quality.sum()
        if not nested:soft=F.sanitize_probabilities(np.average(cal,axis=0,weights=w))
        return dict(ids=u,raw=raw,cal=cal,raw_brier=rb,weights=w,train=soft,children=children)
    def run(self,u,b,nested):
        start=time.perf_counter()
        d=self.oof(u,nested)
        p,q=self.fit(u,b)
        d.update(predict_ids=b,raw_out=p,stack=q,logs=self.logs,seconds=time.perf_counter()-start)
        return d

def tensors(y,p,temp,rel):
    p=F.sanitize_probabilities(p)
    H=F.KDDistillationUtils.norm_entropy_np(p)
    n=np.bincount(y,minlength=2)
    if min(n)==0:raise ValueError('Missing class')
    half=np.where(((p>=.5)==n.argmin())&(n[0]!=n[1]),.5,1.)
    inc=1+H**2
    T={'T_INC':inc,'T_FIXED':np.full(len(y),2.),'T_DOWN':2-H**2,
       'T_SAT':1-np.expm1(-2*H)/(-np.expm1(-2.)),
       'T_CLASS_ENTROPY':1+half*H**2,'T_MEAN_FIXED':np.full(len(y),inc.mean())}[temp]
    ell=.05+.45*np.clip((y*p+(1-y)*(1-p)-.5)/.5,0,1)
    mu=np.array([ell[y==k].mean() for k in range(2)])
    value={'REL_GLOBAL':ell.mean(),'REL_BALANCED':mu.mean(),'REL_FIXED':.275,
           'REL_CONDITIONAL':mu[y],'strong':.7}[rel]
    lam=np.broadcast_to(value,y.shape)
    assert T.min()>=1 and T.max()<=2
    return dict(H=H,T=T.astype('float32'),lam=lam.astype('float32'),support=n,ell=ell,mu=mu)

variants=read(ROOT/'method_selection_rule.json')['variants']
def spec(key,base='A'):
    t,r=variants[base]
    if key in variants:return variants[key]
    if key.startswith('T_'):t=key
    if key.startswith('REL_'):r=key
    if key in ['K0','K1','K2','K3','K4','K5','M13']:t,r=variants['A']
    if key in ['K1','K2','KD']:t='T_FIXED'
    if key in ['K2','K3','KD']:r='strong'
    if len(key)==3 and set(key)<=set('01'):
        if key[0]=='0':t='T_FIXED'
        if key[1]=='0':r='REL_FIXED'
    return t,r

def student(c,X,y,d,key,base='A',observer=None):
    start=time.perf_counter()
    u=d['ids'];p=d['train'];yy=y[u]
    t,r=spec(key,base)
    info=tensors(yy,p,t,r)
    if key.startswith("grid"):
        gamma,tau=map(float,key.split("_")[1:])
        r=yy*p+(1-yy)*(1-p)
        info["T"]=(1+info["H"]**gamma).astype("float32")
        info["ell"]=.05+.45*np.clip((r-tau)/(1-tau),0,1)
        info["lam"][:]=info["ell"].mean()
    if key=="minority" and len(set(info["support"]))>1:info["lam"][:]=info["mu"][np.argmin(info["support"])]
    if key=="balerror":
        bs_bal=sum(np.mean((p[yy==j]-j)**2) for j in range(2))/2.
        info["lam"][:]=.05+.45*np.clip(1-2*bs_bal,0,1)
    sup=key=='supervised';kd=key=='KD'
    model=F.TabularStudentKD(c,use_kd=not sup,use_focal=False,
        use_class_balanced=key not in ['K5','KD'],use_brier_loss=key not in ['K4','KD','noBrier'],
        use_adaptive_lambda=False,fixed_lambda=.7 if kd else 0. if sup else None,
        use_global_reliability_scale=False)
    if observer is not None:model.observe_batch=observer
    model.fit(X.iloc[u].reset_index(drop=True),yy,teacher_prob_raw=None if sup else p,
              sample_temperature=None if sup else info['T'],sample_lambda=None if kd or sup else info['lam'])
    ws,wk=model.training_weights
    exp=model._effective_num_weight(yy,.999) if model.use_class_balanced else model._inverse_freq_weight(yy)
    for v in (ws,wk):np.testing.assert_array_equal(v,exp)
    if sup:info=dict(T=None,H=None,lam=None)
    info.update(ids=u,p=None if sup else p,y=yy,ws=ws,wk=wk,epochs=len(model.loss_log),
        model_sha=sha(b''.join(a.cpu().numpy().tobytes() for a in model.student.state_dict().values())),
        seconds=time.perf_counter()-start)
    return model,info


