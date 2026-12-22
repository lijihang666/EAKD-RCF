"""Prediction only. Source positions are mapped to unique sample IDs in each result."""
import gzip, ctypes, os, traceback
import pandas as pd
from learning import *
import splits
from selection import post,role,raw

def peak():
    if os.name!='nt':
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    class Stats(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*9)]
    s=Stats();s.cb=ctypes.sizeof(s)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(s),s.cb)
    return s.peak
def save(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    b=json.dumps(o,default=lambda a:a.tolist(),allow_nan=False).encode()
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(b,1,mtime=0) if p.suffix=='.gz' else b)
    tmp.replace(p)
def unpack(p):return json.loads(gzip.decompress(Path(p).read_bytes()))
def data(d,path,i,j):
    X,y,ids,g=splits.load(d,path)
    q=splits.split(d,y,g,i,j)
    if d in splits.CORE:
        ref=read(ROOT/'configs/split_manifest.json')[d]
        assert ref['sample_ids']==ids.tolist() and ref['groups']==g.tolist()
        assert ref['splits'][i*5+j]['positions']=={k:v.tolist() for k,v in q.items()}
    return X,y,ids,g,q
def runner(c):
    r=object.__new__(F.ExperimentRunner);r.cfg=c
    return r
def stage(X,m,teacher,ii):
    pos={v:i for i,v in enumerate(teacher['predict_ids'])}
    stack=teacher['stack'][:,[pos[v] for v in ii]]
    t=F.sanitize_probabilities(np.average(stack,axis=0,weights=teacher['weights']))
    s=m.predict_proba(X.iloc[ii].reset_index(drop=True)) if m else np.full(len(ii),np.nan)
    return np.column_stack([s,t,stack.T])
def predict_post(c,y,z,test,allow,pool='full',mode='original'):
    s=time.perf_counter()
    p,t,log,(head,objs)=post(runner(c),y,z,test,allow,mode=mode,pool=pool)
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    if head is not None:
        a,b=test[:,:2].T;r=runner(c)
        log['alpha']=r._predict_rcf_blend(head,r._rcf_features(a,b,test[:,2:].T),a,b)[1]
        assert min(log['alpha'])>=c.rcf_min_alpha-1e-9 and max(log['alpha'])<=c.rcf_max_alpha+1e-9
        log['coefficients']=head[-1].coef_
    log['fallback']=[reason for state,reason in [(not allow,'teacher support <=40'),(len(y)<60,'head n<60')] if state]
    return dict(p=p,t=t,log=log,labels=(p>=t).astype(int),hash=digest([p,t,log['winner']]),post_seconds=time.perf_counter()-s)

def historical(d,path):
    X,y,ids,g,q=data(d,path,0,0)
    assert d in ('WDBC','WPBC')
    tr,te,u,v=[q[n] for n in ('train','test','sub','val')]
    y[te]=-1;c=config(0)
    teachers={};details={};stages={};predictions={}
    for name,a,b in [('Sub',u,np.r_[v,te]),('Full',tr,te)]:
        print(d,name,flush=True)
        t=Teachers(X,y,g,c,True).run(a,b,True)
        teachers[name]=t
        for key in ['K0','T_SAT','REL_BALANCED','KD','M13']:
            tt=dict(t)
            if key!='M13':tt['train']=F.sanitize_probabilities(np.average(t['cal'],axis=0,weights=t['weights']))
            m,det=student(c,X,y,tt,key)
            details.setdefault(key,[]).append(det)
            z=stages.setdefault(key,{})
            z['subtest' if name=='Sub' else 'test']=stage(X,m,t,te)
            if name=='Sub':z['val']=stage(X,m,t,v)
    allow=min(np.bincount(y[u]))>40
    for key,z in stages.items():predictions[key]=predict_post(c,y[v],z['val'],z['test'],allow)
    z=stages['K0'];predictions['M12-S']=predict_post(c,y[v],z['val'],z['subtest'],allow)
    return dict(split=q,teachers=teachers,details=details,stages=stages,predictions=predictions)

def fingerprint():
    return digest({p.name:sha(p.read_bytes()) for p in [ROOT/k for k in
        ('core.py','learning.py','selection.py','protocol.py','splits.py','method_selection_rule.json','configs/formal_main_experiment.json','configs/split_manifest.json')]})
def task(d,path,i,j,endpoint,phase,keys=('A','B','C','D'),flip=False,base='A',protocol='M12-S',nested=True,mode='original'):
    start=time.perf_counter();c=config(i)
    X,y,ids,g,q=data(d,path,i,j)
    u,v,b=[q[n] for n in (('inner_sub','inner_val','I') if endpoint=='internal' else ('sub','val','test'))]
    assert not set(g[u])&set(g[v]) and not set(g[np.r_[u,v]])&set(g[b])
    hidden=np.unique(np.r_[b,q['test']])
    if flip:y[hidden]=1-y[hidden]
    y[hidden]=-1
    context=dict(dataset=d,repeat=i,fold=j,seed=c.random_state,phase=phase,endpoint=endpoint,
        keys=keys,base=base,protocol=protocol,nested=nested,calibration=mode,code=fingerprint(),
        input_sha=sha(pd.util.hash_pandas_object(X).values.tobytes()+y.tobytes()),roles=digest([ids,g,q]))
    taskid=digest(context)
    folder=ROOT/'results'/phase/d/f'{i}_{j}';folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(endpoint+'.json.gz');done=folder/(endpoint+'.done.json')
    if done.exists():
        mark=read(done)
        assert mark['id']==taskid and mark['sha']==sha(dest.read_bytes()),'Refuse incompatible checkpoint'
        return dest
    print('START',phase,d,i,j,endpoint,flush=True)
    try:
        dct=dict(context=context,id=taskid,split=q,sample_ids=ids,groups=g,details={},predictions={},stages={},evaluation_ids=b)
        allow=min(np.bincount(y[u]))>40
        if protocol=='M12-F':
            u=q['train'];v=u
            allow=min(np.bincount(y[u]))>40
        assert protocol in ['M12-S','M12-O','M11-CF','M12-F']
        assert protocol not in ['M12-O','M12-F'] or endpoint=='outer'
        t=Teachers(X,y,g,c).run(u,b if protocol=='M12-F' else np.r_[v,b],nested)
        dct['teacher']=t
        if protocol=='M12-O':
            dct['full']=Teachers(X,y,g,c).run(q['train'],b,nested)
        cache={}
        for method in keys:
            key={'noKD_RCF':'supervised','KD_RCF':'KD','student':base,'fixed':base,'POOL_D':base}.get(method,method)
            pool=method if method in ['student','fixed','ensemble','teacher_only','POOL_D'] else 'student' if method in ['KD','supervised'] else 'C0' if len(method)==3 and set(method)<=set('01') and method.endswith('0') else 'full'
            teacher_only=pool in ['teacher_only','ensemble']
            if teacher_only:m=None
            else:
                sk=(tuple(spec(key,base)),key if key in ['K4','KD','K5','supervised','noBrier'] else 'standard')
                if sk not in cache:cache[sk]=student(c,X,y,t,key,base)
                m,detail=cache[sk];dct['details'][method]=detail
            if protocol=='M12-O':
                fm,fd=student(c,X,y,dct['full'],key,base)
                dct['details'][method+'_full']=fd
            ptime=time.perf_counter()
            test=stage(X,fm,dct['full'],b) if protocol=='M12-O' else stage(X,m,t,b)
            predict_time=time.perf_counter()-ptime
            if protocol=='M12-F':
                z=np.zeros((len(u),5));aux=[]
                for a,h in folds(y[u],g[u],c):
                    child=Teachers(X,y,g,c).run(u[a],u[h],nested)
                    cm,cd=student(c,X,y,child,key,base)
                    z[h]=stage(X,cm,child,u[h]);aux.append([child,cd])
                dct['oof_models']=aux
            else:z=stage(X,m,t,v)
            if protocol in ['M12-S','M12-O']:
                result=predict_post(c,y[v],z,test,allow,pool,mode)
            else:
                chains=[];p=np.zeros(len(b));th=p.copy()
                routing=np.array([int(sha(f'{d}|{i}|{j}|{x}'.encode()),16)%5 for x in b]) if protocol=='M11-CF' else np.zeros(len(b),int)
                for k in range(5 if protocol=='M11-CF' else 1):
                    _,(_,pr,t0),lg,_=role(runner(c),y[v],z,test,v,k,allow,folds(y[v],g[v],c),pool=='POOL_D')
                    ix=routing==k;p[ix]=pr[ix];th[ix]=t0;lg['test_ids']=b[ix];chains.append(lg)
                assert th.min()>0
                result=dict(p=p,t=th,log=chains,labels=(p>=th).astype(int),hash=digest([p,th]))
            result.update(inference_s=predict_time,configuration_hash=digest([context,method]))
            dct['predictions'][method]=result
            dct['stages'][method]={'val':z[:,1:] if teacher_only else z,'test':test[:,1:] if teacher_only else test}
        dct.update(elapsed=time.perf_counter()-start,students=len(cache),peak=peak())
        save(dest,dct)
        save(done,dict(id=taskid,sha=sha(dest.read_bytes()),elapsed=dct['elapsed'],peak=dct['peak']))
        print('DONE',phase,d,i,j,endpoint,dct['elapsed'],flush=True)
        return dest
    except Exception:
        save(folder/(endpoint+'.error.json'),dict(context=context,trace=traceback.format_exc()))
        raise

