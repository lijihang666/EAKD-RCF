"""Authorized local benchmark only. No raw data redistribution."""
from run_final_all import *
from sklearn.model_selection import StratifiedKFold,train_test_split
D='Abalone19_KEEL'
SUPPORT=ROOT/'reports'/f'{D}_support.csv'
CSV_HASH='1c7a35a1afbfbd97f310b87c63e85b23d2c79f9fde47d073b4a9916716519442'
METHODS=list(dict.fromkeys(main[3]+main[2]))
def approval():
    parent=seal()
    assert read(ROOT/'FORMAL_RUN_APPROVAL.json')==parent
    return dict(dataset=D,methods=METHODS,scope='local benchmark, no redistribution; 25 outer folds',
        sources=['https://sci2s.ugr.es/keel/datasets.php','https://archive.ics.uci.edu/dataset/1/abalone'],
        license='KEEL research benchmark invitation; underlying UCI CC BY 4.0. Cite Alcala-Fdez et al. 2011 and Nash et al. 1994',
        data_hash=CSV_HASH,support=sha(SUPPORT.read_bytes()),source=sha(Path(__file__).read_bytes()),parent=parent['manifest'])
def extdata(d,path,i,j):
    assert d==D and sha((Path(path)/splits.EXTERNAL[d]).read_bytes())==CSV_HASH
    X,y,ids,g=splits.load(d,path)
    ref=pd.read_csv(SUPPORT)
    assert len(ref)==3125 and ref.groupby(['repeat','fold']).size().eq(125).all()
    assert ref[['fit_0','fit_1','target_0','target_1']].min().min()>0
    tr,te=list(StratifiedKFold(5,shuffle=True,random_state=42+i).split(X,y))[j]
    a,b=train_test_split(tr,test_size=.2,stratify=y[tr],random_state=42+i)
    for role,u,v in [('outer',tr,te),('internal',a,b)]:
        r=ref[(ref.repeat==i)&(ref.fold==j)&(ref.role==role)].iloc[0]
        for ix,key in [(u,'fit_hash'),(v,'target_hash')]:
            assert sha(json.dumps(ix.tolist(),separators=(',',':')).encode())==r[key]
    return X,y,ids,g,dict(train=tr,test=te,sub=a,val=b)
def external(job):
    i,j,path,version=job
    X,y,ids,g,q=extdata(D,path,i,j)
    u,v,b=q['sub'],q['val'],q['test']
    y[b]=-1
    c=config(i)
    payload=[D,i,j,q,ids,g]
    token=digest([version]+payload)
    history=[read(ROOT/'EXTERNAL_APPROVAL.initial.json')]
    if (ROOT/'EXTERNAL_APPROVAL.pre_scale.json').exists():
        history.append(read(ROOT/'EXTERNAL_APPROVAL.pre_scale.json'))
    tokens={digest([v]+payload) for v in [version]+[digest(h) for h in history]}
    out=ROOT/'external'/D/f'{i}_{j}'
    out.mkdir(parents=True,exist_ok=True)
    def done(k):
        f=out/(k+'.done')
        if not f.exists():return False
        saved=read(f)
        assert saved[0] in tokens and saved[1]==sha((out/(k+'.gz')).read_bytes())
        return True
    def complete(k):save(out/(k+'.done'),[token,sha((out/(k+'.gz')).read_bytes())])
    if all(done(k) for k in ['teacher']+METHODS):return
    print('START',i,j,flush=True)
    save(out/'roles.json',dict(q=q,ids=ids,groups=g,token=token))
    if done('teacher'):
        t=pickle.loads(gzip.decompress((out/'teacher.gz').read_bytes()));live=t.pop('live')
    else:
        tr=Teachers(X,y,g,c);t=tr.run(u,np.r_[v,b],True);live=tr.live
        tmp=out/'teacher.tmp'
        tmp.write_bytes(gzip.compress(pickle.dumps(dict(t,live=live),protocol=5),1))
        tmp.replace(out/'teacher.gz');complete('teacher')
    cache={}
    for k in METHODS:
        if done(k):continue
        try:
            start=time.perf_counter()
            if k in bn:
                res=bl.run(k,c,X,y,g,ids,u,v,b,t)
            else:
                key={'noKD_RCF':'supervised','KD_RCF':'KD','student':'A','fixed':'A'}.get(k,k)
                pool=k if k in ('student','fixed','ensemble','teacher_only') else 'student' if k in ('KD','supervised') else 'full'
                m=info=None
                if pool not in ('ensemble','teacher_only'):
                    if key not in cache:cache[key]=student(c,X,y,t,key)
                    m,info=cache[key]
                z=stage(X,m,t,v);test=stage(X,m,t,b)
                p,th,lg,obj=post(runner(c),y[v],z,test,min(np.bincount(y[u]))>40,pool=pool)
                cost=deploy(c,t,live,m,obj,lg,X.iloc[b],p)
                res=dict(prob=p,threshold=th,prediction=(p>=th).astype(int),log=lg,detail=info,grad=None,cost=cost,
                         stage=test if m else test[:,1:],val=z if m else z[:,1:],objects=sha(pickle.dumps(obj,protocol=5)))
            res.update(seconds_total=time.perf_counter()-start,peak=peak())
            save(out/(k+'.gz'),res);complete(k)
            stale=out/(k+'.error')
            if stale.exists():stale.unlink()
        except Exception:
            save(out/(k+'.error'),traceback.format_exc());print('FAIL',i,j,k,traceback.format_exc(),flush=True)
    print('DONE',i,j,flush=True)
    return [k for k in METHODS if not done(k)]
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--data',required=True);args=a.parse_args()
    lock=approval();f=ROOT/'EXTERNAL_APPROVAL.json'
    if read(f)!=lock:
        assert read(f)==read(ROOT/'EXTERNAL_APPROVAL.initial.json')
        save(f,lock)
    assert read(f)==lock
    jobs=[(i,j,args.data,digest(lock)) for i in range(5) for j in range(5)]
    assert not external(jobs[0])
    with concurrent.futures.ProcessPoolExecutor(4) as executor:
        for f in concurrent.futures.as_completed([executor.submit(external,j) for j in jobs[1:]]):
            try:f.result()
            except Exception:traceback.print_exc()
    print('END')

