"""Post-lock diagnostics and explicit training-scope interventions; no default tuning."""
import hashlib, pickle, time, json
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold,train_test_split
from dataclasses import replace

def h(x):
    return hashlib.sha256(json.dumps(np.asarray(x).tolist(),allow_nan=False).encode()).hexdigest()

class GradientLog:
    """Attach to a representative EAKD student's observe_batch attribute before fit."""
    def __init__(self):
        self.rows=[]
        self.n=0

    def __call__(self,b):
        z=b['logits']
        parts={'bce': b['sup_wb']*b['supervised_part'], 'kd': b['kd_wb']*b['kd_part'],
               'brier': b['self'].mu_brier*b['brier_weight']*b['brier_each']}
        if not torch.allclose(sum(parts.values()), b['loss_each']):
            raise ValueError('Unexpected loss terms')
        grads={k:torch.autograd.grad(v.mean(),z,retain_graph=True)[0] for k,v in parts.items()}
        for cls in [0,1]:
            mask=b['yb']==cls
            if not mask.any(): continue
            row=dict(epoch=b['epoch'],batch=self.n,cls=cls,n=int(mask.sum()),size=len(z))
            for name,vec in dict(**parts,T=b['tb_safe'],lam=b['lambda_i'],ws=b['sup_wb'],wk=b['kd_wb']).items():
                row[name]=float(vec[mask].detach().mean())
            for k,v in grads.items(): row[k+'_abs_grad']=float(v[mask].abs().mean())
            self.rows.append(row)
        self.n+=1

def calibration(y,p,train_rate,plot=None):
    import core
    y=np.asarray(y)
    p=core.sanitize_probabilities(p)
    ind=np.clip(np.digitize(p,np.linspace(0,1,11))-1,0,9)
    bins=[]
    for i in range(10):
        take=ind==i
        bins.append([i,int(take.sum()),p[take].mean() if take.any() else None,y[take].mean() if take.any() else None])
    tab=pd.DataFrame(bins,columns=['bin','n','pred','observed'])
    if plot:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(1,2,figsize=(8,4))
        ax[0].plot([0,1],[0,1],'k--')
        ax[0].scatter(tab.pred,tab.observed,s=10+tab.n)
        ax[0].set(xlabel='Mean score',ylabel='Event rate',xlim=(0,1),ylim=(0,1))
        ax[1].hist(p,bins=np.linspace(0,1,11))
        ax[1].set(xlabel='Score',ylabel='Count')
        fig.tight_layout()
        fig.savefig(plot)
        plt.close(fig)
    b=(p-y)**2
    ref=((train_rate-y)**2).mean()
    r=dict(Brier=b.mean(),ECE=core.MetricUtils.ece_score(y,p),BSS=1-b.mean()/ref if ref>0 else None,
           NLL=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)),ref=ref,training_prevalence=train_rate,
           Brier0=b[y==0].mean() if (y==0).any() else None,Brier1=b[y==1].mean() if (y==1).any() else None,
           balanced=None,AP=None,slope=None,intercept=None,reason='')
    if len(np.unique(y))==2:
        r.update(AP=average_precision_score(y,p),balanced=(r['Brier0']+r['Brier1'])/2)
        if np.ptp(p)>0 and min(p[y==1])<max(p[y==0]) and min(p[y==0])<max(p[y==1]):
            lr=LogisticRegression(penalty=None,max_iter=2000).fit(logit(p)[:,None],y)
            if lr.n_iter_[0]<2000: r.update(slope=lr.coef_[0,0],intercept=lr.intercept_[0])
            else: r['reason']='nonconvergence'
        else: r['reason']='constant scores or separation'
    else: r['reason']='missing class'
    if ref==0: r['reason']+=' zero BSS denominator'
    return r,tab

def analyze(y,p,stack,role,meta,on=None,off=None):
    """OOF profiles use Sub labels. Pure-student comparisons use evaluation data after lock."""
    import core
    p=np.clip(np.asarray(p),1e-6,1-1e-6)
    stack=np.asarray(stack)
    entropy=-(p*np.log(p)+(1-p)*np.log1p(-p))/np.log(2)
    v=(stack>=.5).astype(int)
    by=pd.DataFrame(dict(y=y,correct=(p>=.5)==y,entropy_bin=np.minimum((5*entropy).astype(int),4),
                         var=stack.var(axis=1),disagree=v.ptp(axis=1),r=np.where(y,p,1-p),prob=p))
    sets=[]
    for keys in [['entropy_bin','y','correct'],['disagree','y','correct'],['y']]:
        rows=[]
        for _,x in by.groupby(keys):
            idx=x.index
            row=dict(meta,role=role,n=len(x),teacher_error=1-x.correct.mean(),teacher_var=x['var'].mean(),
                     reliability=x.r.mean(),teacher_ECE=core.MetricUtils.ece_score(x.y,x.prob),
                     teacher_Brier=((x.prob-x.y)**2).mean())
            row.update({k:x[k].iloc[0] for k in keys})
            for name,prob in [('rel_on',on),('rel_fixed',off)]:
                if prob is not None:
                    z=np.asarray(prob)[idx]
                    row[name+'_error']=np.mean((z>=.5)!=x.y)
                    row[name+'_Brier']=np.mean((z-x.y)**2)
                    row[name+'_ECE']=core.MetricUtils.ece_score(x.y,z)
            rows.append(row)
        sets.append(pd.DataFrame(rows))
    return sets

def stratify(dataset,y):
    ir=max(np.bincount(y))/min(np.bincount(y))
    return dict(dataset=dataset,n=len(y),ir=ir,ir_group='<3' if ir<3 else '3-<10' if ir<10 else '>=10',
                size_group='<300' if len(y)<300 else '300-<1000' if len(y)<1000 else '>=1000',
                keep_without_Sick=dataset!='Sick')

def resample_sub(y,groups,ids,ratio,seed):
    """Inputs contain Sub only. Never split non-singleton groups."""
    from baselines import Unsupported
    if ratio not in (5,10,20,50,100): raise ValueError(ratio)
    if len(set(groups))!=len(y): raise Unsupported('Group IR sampler pending approval')
    if np.bincount(y,minlength=2)[0]<=np.bincount(y,minlength=2)[1]: raise Unsupported('requires class 1 minority')
    n0=(y==0).sum()
    k=n0//ratio
    if k<10 or k>(y==1).sum(): raise Unsupported('NA: need >=10 positive Sub rows and attainable IR')
    pos=np.random.default_rng(seed).choice(np.where(y==1)[0],size=k,replace=False)
    keep=np.sort(np.r_[np.where(y==0)[0],pos])
    return keep,dict(target=ratio,seed=seed,actual=n0/k,ids=ids[keep].tolist(),fit_hash=h(ids[keep]))

def intervene(sub_ids,v,rate,seed,kind):
    if kind not in ('label_noise','teacher_degradation') or rate not in (0,.05,.10,.20):
        raise ValueError('unregistered intervention')
    out=np.array(v,copy=True)
    change=np.sort(np.random.default_rng(seed).choice(len(out),int(rate*len(out)),replace=False))
    out[change]=1-out[change]
    return out,dict(kind=kind,seed=seed,rate=rate,affected=np.asarray(sub_ids)[change].tolist(),
                    input_hash=h(v),output_hash=h(out),scope=h(sub_ids))

def redivide(train,y,g,seed):
    if len(set(g[train]))==len(train):
        return train_test_split(train,test_size=.2,stratify=y[train],random_state=seed)
    a,b=next(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(train,y[train],g[train]))
    return train[a],train[b]

def architecture(cfg,name):
    a,b={'32':(32,0),'64-32':(64,32)}[name]
    return replace(cfg,mlp_hidden1=a,mlp_hidden2=b)

def cost(name,objects,predict,X):
    """Standalone deployment measurement. Use the same fitted objects for both timings."""
    report=dict(branch=name,bytes_pickle=len(pickle.dumps(objects,protocol=5)))
    for k,x in [('single',X.iloc[:1]),('batch',X)]:
        predict(x)
        t=time.perf_counter()
        for i in range(5): predict(x)
        report[k+'_seconds']=(time.perf_counter()-t)/5
        report[k+'_n']=len(x)
    return report
 
def parameter_probe(cfg,X,y,Xout,teacher,gamma,tau):
    """Nonselective original T_INC-family gamma/tau grid only."""
    import core
    if gamma not in (.5,2.) or tau not in (.4,.6,.7):
        raise ValueError('not in submission sensitivity registry')
    c=replace(cfg,gamma=gamma,reliability_tau=tau)
    return core.MethodRunner(c).run_estd_kd_v2(X,y,Xout,teacher,variant='full')

def stability(rows):
    # Long table, one row per candidate per actual validation partition.
    frame=pd.DataFrame(rows)
    cols=['dataset','repeat','fold','method']
    if (frame.groupby(cols).val_hash.nunique()<2).any():
        raise ValueError('need independent partition changes for every fold')
    if frame.duplicated(cols+['candidate','val_hash']).any():
        raise ValueError('repeated same validation split')
    return frame.groupby(cols+['candidate']).agg(
        available_rate=('available','mean'),selection_rate=('selected','mean'),
        threshold_sd=('threshold','std'),weight_sd=('weight','std'),
        fallback_rate=('fallback','mean'),min_support=('support','min'),
        partitions=('val_hash','nunique')).reset_index()

def strata_summary(per_dataset,metadata,metrics):
    if per_dataset.duplicated(['dataset','method']).any():
        raise ValueError('aggregate to dataset level first')
    joined=per_dataset.merge(metadata,on='dataset',how='left',validate='many_to_one')
    if joined.ir_group.isna().any(): raise ValueError('missing metadata')
    tables=[]
    for scope,df in [('all',joined),('without_Sick',joined[joined.keep_without_Sick])]:
        for strata in ['ir_group','size_group']:
            g=df.groupby(['method',strata])
            tab=g[metrics].mean()
            tab['datasets']=g.size()
            tables.append(tab.reset_index().rename(columns={strata:'band'}).assign(scope=scope,factor=strata))
    return pd.concat(tables,ignore_index=True)
