from run_final_all import *
def execute(args):
 d,i,j,path=args
 folder=ROOT/'formal'/d/f'{i}_{j}'
 X,y,ids,g,q=data(d,path,i,j);u,v,b,tr=[q[n] for n in ('sub','val','test','train')];y[b]=-1;c=config(i)
 t=pickle.loads(gzip.decompress((folder/'teacher.gz').read_bytes()));t.pop('live')
 z0=unpack(folder/'A.gz');val=np.array(z0['val']);test=np.array(z0['stage'])
 active=d in panel
 root=ROOT/'supplement'/d/f'{i}_{j}'
 def run(label,fn):
    f=root/(label+'.gz');mark=root/(label+'.done')
    if mark.exists():
        saved=read(mark)
        assert saved[0] in valid_tokens and saved[1]==sha(f.read_bytes())
        if label=='balerror' and saved[0]==legacy_token:
            raise RuntimeError('invalid pre-fix balanced-Brier checkpoint')
        return
    try:
        start=time.perf_counter();z=fn();z.update(elapsed=time.perf_counter()-start,peak=peak())
        save(f,z);save(mark,[token,sha(f.read_bytes())])
        stale=root/(label+'.error')
        if stale.exists():stale.unlink()
    except Exception:save(root/(label+'.error'),traceback.format_exc());print('FAIL',d,i,j,label,flush=True)
 token=digest([sha(Path(__file__).read_bytes()),read(folder/'A.done'),read(folder/'teacher.done')])
 legacy_src=read(ROOT/'FORMAL_RUN_APPROVAL.initial.json')['source']['supplement.py']
 legacy_token=digest([legacy_src,read(folder/'A.done'),read(folder/'teacher.done')])
 valid_tokens={token,legacy_token}
 def model(k,tt=t,Y=y,V=v,cc=c,pool='full'):
    m,det=student(cc,X,Y,tt,k)
    z=stage(X,m,tt,V);zz=stage(X,m,tt,b)
    ans=predict_post(cc,Y[V],z,zz,min(det['support'])>40,pool)
    return dict(ans,detail=det,val=z,test=zz)
 def changed(a,V,Y,ks,kind):
    tt=Teachers(X,Y,g,c).run(a,np.r_[V,b],True)
    pred={}
    for key in ks:
        if key in ['CBD','SRW-KD']:
            pred[key]=bl.run(key,c,X,Y,g,ids,a,V,b,tt)
        elif key=='ensemble':
            zz=stage(X,None,tt,np.r_[V,b]);pred[key]=predict_post(c,Y[V],zz[:len(V)],zz[len(V):],True,'ensemble')
        else:pred[key]=model('KD' if key=='KD_RCF' else key,tt,Y,V,pool='student' if key=='KD' else 'full')
    return dict(pred=pred,teacher=tt,val_ids=V,scope=kind)
 def split2():
    a,V=diag.redivide(tr,y,g,43+i);assert set(a)!=set(u)
    return changed(a,V,y,['A'],'redivide')
 if active or d=='Mammographic':run('redivide',split2)
 if not active:return
 allow=min(np.bincount(y[u]))>40
 for k in ['minority','balerror','K2','K3','K5']+['grid_'+str(a)+'_'+str(h) for a in (.5,2) for h in (.4,.6,.7)]:
    run(k,lambda:model(k))
 run('MLP32',lambda:model('A',cc=diag.architecture(c,'32')))
 for a in [.1,.3,.5]:
    for h in [.7,.9,.95]:
        if (a,h)!=(.5,.95):run('alpha_'+str(a)+'_'+str(h),lambda:predict_post(F.dataclass_replace(c,rcf_min_alpha=a,rcf_max_alpha=h),y[v],val,test,allow))
 for mode in ['Identity','Guarded']:run(mode,lambda:predict_post(c,y[v],val,test,allow,mode=mode))
 run('POOL_D',lambda:predict_post(c,y[v],val,test,allow,'POOL_D'))
 run('GLOBAL',lambda:model('A',dict(t,train=F.sanitize_probabilities(np.average(t['cal'],axis=0,weights=t['weights'])))))
 def routed(z,zz,V,klist,ok):
    p=np.zeros(len(b));th=p.copy();logs=[]
    route=np.array([int(sha(f'{d}|{i}|{j}|{x}'.encode()),16)%len(klist) for x in b])
    for k in klist:
        _,(_,pr,t0),lg,_=role(runner(c),y[V],z,zz,V,k,ok,folds(y[V],g[V],c))
        mask=route==k;p[mask]=pr[mask];th[mask]=t0;lg['test_ids']=b[mask];logs.append(lg)
    return dict(p=p,t=th,log=logs)
 run('M11-CF',lambda:routed(val,test,v,range(5),allow))
 def transfer():
    tt=Teachers(X,y,g,c).run(tr,b,True)
    m,det=student(c,X,y,tt,'A');zz=stage(X,m,tt,b)
    o=predict_post(c,y[v],val,zz,allow)
    z=np.zeros((len(tr),5));aux=[]
    for a,h in folds(y[tr],g[tr],c):
        child=Teachers(X,y,g,c).run(tr[a],tr[h],True)
        mm,dd=student(c,X,y,child,'A');z[h]=stage(X,mm,child,tr[h]);aux.append((child,dd))
    return dict(pred={'M12-O':o,'M12-F':routed(z,zz,tr,[0],min(np.bincount(y[tr]))>40)},teacher=tt,detail=det,test=zz,oof=z,aux=aux)
 run('transfer',transfer)
 if d not in ['WDBC','Sick']:return
 seed=100000+100*i+j
 for rate in [.05,.1,.2]:
    def noise():
        Y=y.copy();Y[u],record=diag.intervene(ids[u],y[u],rate,seed,'label_noise')
        return changed(u,v,Y,['A','REL_FIXED','KD_RCF'],record)
    def degrade():
        soft,record=diag.intervene(ids[u],t['train'],rate,seed,'teacher_degradation')
        return dict(scope=record,pred={k:model(k,dict(t,train=soft)) for k in ['A','REL_FIXED','KD_RCF']})
    run('noise'+str(rate),noise);run('degrade'+str(rate),degrade)
 for ratio in [5,10,20,50,100]:
    def ir():
        n=sum(y[u]==0)//ratio
        if n<10 or n>sum(y[u]==1):return dict(NA='insufficient positives or floor below 10',requested=int(n))
        pos=np.random.default_rng(seed).choice(u[y[u]==1],n,replace=False)
        a=u[(y[u]==0)|np.isin(u,pos)]
        return changed(a,v,y,['A','KD','CBD','SRW-KD','ensemble'],dict(seed=seed,ratio=sum(y[a]==0)/n))
    run('IR'+str(ratio),ir)
 print('DONE',d,i,j,flush=True)
if __name__=='__main__':
 jobs=[(d,i,j,sys.argv[1]) for i in range(2) for j in range(5) for d in panel+['Mammographic']]
 with concurrent.futures.ProcessPoolExecutor(8) as pool:list(pool.map(execute,jobs))

