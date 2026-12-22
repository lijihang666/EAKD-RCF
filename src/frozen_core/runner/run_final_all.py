import os
for n in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','LOKY_MAX_CPU_COUNT']:os.environ[n]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from formal_plan import *
import diagnostics_extra as diag,baselines145 as bl,argparse,concurrent.futures
from selection import names
panel=['WDBC','WPBC','Hepatitis','Sick']
main,alias=registry('A')
bn=CLASSIC+KD[1:]+NEW
keys=['A']+sorted(set(alias.values())-set(bn+['A']))
def seal():
 f=read('FINAL_REVISED_CONFIG.json');h=f.pop('configuration_hash')
 assert digest(f)==h=='6558b7e1e61fe9d8b484ea6aaadc4f035133e04f17fd0b3be5f9ee6cd9f4585a'
 for files in [f['hashes'],read('../reports/P2_gate.json')['files']]:
    for p,v in files.items():assert sha((ROOT.parent/p).read_bytes())==v,p
 code={p.name:sha(p.read_bytes()) for p in [*[ROOT/k for k in 'core.py splits.py protocol.py learning.py selection.py formal_plan.py baselines.py baselines145.py supplement.py diagnostics_extra.py run_final_all.py'.split()],*ROOT.glob('configs/*'),ROOT/'authorization.txt',ROOT/'method_selection_rule.json']}
 return dict(parent=h,source=code,manifest=digest([main,alias,code]),methods=keys+bn,scope='Final-A EXP02-18 per authorization.txt',approved=True)
def manifest_versions():
 vals=[seal()['manifest']]
 p=ROOT/'FORMAL_RUN_APPROVAL.initial.json'
 if p.exists():
    old=read(p)['manifest']
    if old not in vals: vals.append(old)
 return vals
def deploy(c,t,live,m,obj,lg,X,p):
 win=lg['winner'];head,choices=obj;cal,th=choices[win]
 useS=win in ['rcf','fixed','student'];useT=win!='student'
 ns=[win.split(':')[1]] if ':' in win else names if useT else []
 def predict(x):
    if useS:s=m.predict_proba(x)
    if useT:
        z=np.stack([F.sanitize_probabilities(cl.predict_proba(pr.transform(x) if pr else x)[:,1]) for pr,cl in [live[n] for n in ns]])
        a=F.sanitize_probabilities(np.average(z,axis=0,weights=t['weights'])) if len(ns)>1 else z[0]
    if win=='rcf':
        r=runner(c);v=r._predict_rcf_blend(head,r._rcf_features(s,a,z),s,a)[0]
    elif win=='fixed':v=.75*s+.25*a
    elif win=='student':v=s
    else:v=a
    return cal.transform(v) if cal else v
 np.testing.assert_allclose(p,predict(X),rtol=0,atol=1e-7)
 return diag.cost(win,([live[n] for n in ns],t['weights'] if useT else None,m if useS else None,head if win=='rcf' else None,cal,th),lambda x:predict(x)>=th,X)
def one(args):
 d,i,j,path,version=args
 out=ROOT/'formal'/d/f'{i}_{j}';out.mkdir(parents=True,exist_ok=True)
 X,y,ids,g,q=data(d,path,i,j);u,v,b=[q[n] for n in ('sub','val','test')];y[b]=-1;c=config(i)
 payload=[d,i,j,q,ids,g,sha(pd.util.hash_pandas_object(X).values.tobytes()+y.tobytes())]
 token=digest([version]+payload)
 tokens={digest([v]+payload) for v in manifest_versions()}
 def done(k):
    f=out/(k+'.done')
    if not f.exists():return False
    mark=read(f)
    assert mark[0] in tokens and mark[1]==sha((out/(k+'.gz')).read_bytes())
    return True
 def put(k,z):
    f=out/(k+'.gz');save(f,z);save(out/(k+'.done'),[token,sha(f.read_bytes())])
    stale=out/(k+'.error')
    if stale.exists():stale.unlink()
 if all(done(k) for k in keys+bn+['teacher']):return
 print('START',d,i,j,flush=True)
 if done('teacher'):
    t=pickle.loads(gzip.decompress((out/'teacher.gz').read_bytes()));live=t.pop('live')
 else:
    tr=Teachers(X,y,g,c);t=tr.run(u,np.r_[v,b],True);live=tr.live
    f=out/'teacher.gz';tmp=out/'tmp';tmp.write_bytes(gzip.compress(pickle.dumps(dict(t,live=live),protocol=5),1));tmp.replace(f);save(out/'teacher.done',[token,sha(f.read_bytes())])
 if not (out/'roles.json').exists():save(out/'roles.json',dict(q=q,ids=ids,groups=g,token=token))
 cache={}
 for k in keys+bn:
    if done(k):continue
    try:
        start=time.perf_counter()
        if k in bn:
            res=bl.run(k,c,X,y,g,ids,u,v,b,t)
        else:
            key={'noKD_RCF':'supervised','KD_RCF':'KD','student':'A','fixed':'A'}.get(k,k)
            pool=k if k in ['student','fixed','ensemble','teacher_only'] else 'student' if k in ['KD','supervised'] else 'C0' if k.isdigit() and k.endswith('0') else 'full'
            m=info=None;grad=None
            if pool not in ['ensemble','teacher_only']:
                sk=(tuple(spec(key)),key if key in ['KD','supervised','noBrier'] else 'std')
                if sk not in cache:
                    grad=diag.GradientLog() if k=='A' and d in panel else None
                    cache[sk]=student(c,X,y,t,key,observer=grad)
                    if grad:del cache[sk][0].observe_batch
                m,info=cache[sk]
            z=stage(X,m,t,v);test=stage(X,m,t,b)
            p,th,lg,obj=post(runner(c),y[v],z,test,min(np.bincount(y[u]))>40,pool=pool)
            cost=deploy(c,t,live,m,obj,lg,X.iloc[b],p) if k in main[3] else None
            res=dict(prob=p,threshold=th,prediction=(p>=th).astype(int),log=lg,detail=info,grad=grad.rows if grad else None,cost=cost,
                stage=test if m else test[:,1:],val=z if m else z[:,1:],objects=sha(pickle.dumps(obj,protocol=5)))
        res.update(seconds_total=time.perf_counter()-start,peak=peak())
        put(k,res)
    except Exception:
        save(out/(k+'.error'),traceback.format_exc());print('FAIL',d,i,j,k,traceback.format_exc(),flush=True)
 print('DONE',d,i,j,flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--data');a.add_argument('--approval');args=a.parse_args()
 lock=seal();existing=read(args.approval)
 if existing!=lock:
    assert existing['manifest']==read(ROOT/'FORMAL_RUN_APPROVAL.initial.json')['manifest']
    save(args.approval,lock)
 for r in pd.read_csv('configs/input_hashes.csv').itertuples():assert sha((Path(args.data)/r.file).read_bytes()).upper()==r.sha
 jobs=[(d,i,j,args.data,lock['manifest']) for i in range(5) for j in range(5) for d in panel+[k for k in splits.CORE if k not in panel]]
 one(jobs[0])
 assert all((ROOT/'formal/WDBC/0_0'/(k+'.done')).exists() for k in keys)
 with concurrent.futures.ProcessPoolExecutor(4) as pool:
    for f in concurrent.futures.as_completed([pool.submit(one,j) for j in jobs[1:]]):
        try:f.result()
        except Exception:traceback.print_exc()
 print('END')
 import supplement
 jobs=[(d,i,j,args.data) for i in range(2) for j in range(5) for d in panel+['Mammographic']]
 with concurrent.futures.ProcessPoolExecutor(4) as pool:list(pool.map(supplement.execute,jobs))


