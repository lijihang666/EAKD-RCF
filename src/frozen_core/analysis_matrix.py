"""Internal decision precedes outer evaluation. No access to old outputs."""
from protocol import *
from scipy.stats import friedmanchisquare,wilcoxon,t as student_t
from sklearn.metrics import log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
R=ROOT/'reports'
rules=read(ROOT/'method_selection_rule.json')
higher='MCC F1 GMean PRAUC AUC Sensitivity Specificity Precision BSS'.split()
metrics=higher+'ECE Brier NLL Brier0 Brier1 BalancedBrier'.split()
def measure(y,result,base):
    p=np.asarray(result['p']);pred=np.asarray(result['labels'])
    assert np.array_equal(pred,p>=result['t']) and np.isfinite(p).all() and set(y)=={0,1}
    m=F.MetricUtils.summarize(y,p,result['t']);m.pop('threshold')
    m.update(Sensitivity=pred[y==1].mean(),Specificity=1-pred[y==0].mean(),
             Precision=y[pred==1].mean() if pred.any() else np.nan,
             BSS=1-m['Brier']/np.mean((y-base)**2),NLL=log_loss(y,p,labels=[0,1]),
             Brier0=np.mean(p[y==0]**2),Brier1=np.mean((1-p[y==1])**2))
    m['BalancedBrier']=(m['Brier0']+m['Brier1'])/2
    return m
def aggregate(df,ep):
    means=df.groupby(['dataset','repeat','key'])[metrics].mean().groupby(['dataset','key']).mean()
    for name in metrics:
        if df[name].isna().any():means[name]=np.nan
    means.to_csv(R/(ep+'_dataset_means.csv'))
    stats=[];rank=[];effects=[]
    for name in metrics:
        w=means[name].unstack()
        if w.isna().to_numpy().any():
            if name!='Precision':raise ValueError(name)
            stats.append(dict(endpoint=ep,metric=name,status='NA no positive predictions on at least one fold'));continue
        assert w.shape==(9,4)
        a,b,c,d=[w[x] for x in 'ABCD']
        Z={'B-A':b-a,'C-A':c-a,'D-A':d-a,'D-B':d-b,'D-C':d-c,
           'T':((b-a)+(d-c))/2,'R':((c-a)+(d-b))/2,'TR':d-b-c+a}
        for ds in w.index:
            effects.append(dict(endpoint=ep,dataset=ds,metric=name,**{k:v[ds] for k,v in Z.items()}))
        fr=friedmanchisquare(a,b,c,d)
        ranks=w.rank(axis=1,ascending=name not in higher).mean()
        for k in w:
            half=student_t.ppf(.975,8)*w[k].sem()
            rank.append(dict(endpoint=ep,key=k,metric=name,mean=w[k].mean(),std=w[k].std(),low=w[k].mean()-half,high=w[k].mean()+half,avg_rank=ranks[k],friedman=fr.statistic,p=fr.pvalue))
        for fam in rules['families_per_metric']:
            rows=[]
            for comp in fam:
                x=Z[comp].copy();x[abs(x)<=1e-12]=0
                half=student_t.ppf(.975,8)*x.sem()
                m=x.mean();adj=x if name in higher else -x
                rows.append(dict(endpoint=ep,metric=name,comparison=comp,mean=m,low=m-half,high=m+half,std=x.std(),dz=m/x.std() if x.std() else np.nan,
                       wins=sum(adj>0),losses=sum(adj<0),ties=sum(x==0),p=wilcoxon(x).pvalue if x.abs().sum() else 1))
            mx=0
            for i,row in enumerate(sorted(rows,key=lambda s:s['p'])):
                mx=max(mx,min(1,row['p']*(len(fam)-i)));row['holm']=mx
            stats.extend(rows)
    return means,pd.DataFrame(stats),pd.DataFrame(rank),pd.DataFrame(effects)
def lock(means,st):
    w=means.groupby('key').mean()
    assert np.isfinite(w.drop(columns='Precision')).all().all()
    candidates=[];evidence={}
    for k in 'BCD':
        row=st[(st.metric=='MCC')&(st.comparison==k+'-A')].iloc[0]
        delta=w.loc[k]-w.loc['A']
        secondary=pd.concat([delta[['GMean','PRAUC','Sensitivity']],-delta[['ECE','Brier','Brier0','Brier1']]])
        ok=bool(row.low>0 and row.holm<.05 and secondary.min()>=0)
        evidence[k]=dict(eligible=ok,low=row.low,holm=row.holm,oriented=secondary.to_dict())
        if ok:candidates.append((-int((secondary>1e-12).sum()),1+(k=='D'),'CBD'.index(k),k))
    winner=min(candidates)[-1] if candidates else 'A'
    decision=dict(default=winner,checks=evidence,rule=sha((ROOT/'method_selection_rule.json').read_bytes()),evidence=sha((R/'14_final_internal_selection_results.csv').read_bytes()))
    p=R/'decision.json'
    if p.exists():assert read(p)==decision
    else:save(p,decision)
    print('INTERNAL LOCK',winner,flush=True)
def analyze(path,phase='development'):
    rows=[];assets=[];stats=[];ranks=[];effects=[]
    for ep in ['internal','outer']:
        sample=[]
        for ds in rules['datasets']:
            X,y,ids,g=splits.load(ds,path)
            for i in rules['repeat']:
                for j in range(5):
                    folder=ROOT/'results'/phase/ds/f'{i}_{j}'
                    src=folder/(ep+'.json.gz');mark=read(folder/(ep+'.done.json'))
                    assert mark['sha']==sha(src.read_bytes())
                    z=unpack(src);ctx=z['context']
                    assert ctx['code']==fingerprint() and mark['id']==digest(ctx)==z['id']
                    q=splits.split(ds,y,g,i,j);assert ctx['roles']==digest([ids,g,q])
                    idx=q['I' if ep=='internal' else 'test'];fit=q['inner_sub' if ep=='internal' else 'sub']
                    assert z['evaluation_ids']==idx.tolist() and not set(g[fit])&set(g[idx])
                    assert len(z['teacher']['logs'])==31 and z['students']==4
                    sample.extend(dict(dataset=ds,repeat=i,fold=j,position=int(n),sample_id=ids[n],group_id=g[n],y_true=y[n]) for n in idx)
                    assets.append(dict(dataset=ds,repeat=i,fold=j,endpoint=ep,id=z['id'],sha=mark['sha'],file=src.relative_to(ROOT),elapsed=z['elapsed'],peak=z['peak'],fit=len(fit),eval=len(idx),base=217,platt=186,student=4,head=sum(p['log']['head'] for p in z['predictions'].values()),candidate_calibrations=sum(len(p['log']['choices']) for p in z['predictions'].values())))
                    for k in 'ABCD':
                        p=z['predictions'][k]
                        rows.append(dict(dataset=ds,repeat=i,fold=j,key=k,endpoint=ep,config=p['configuration_hash'],winner=p['log']['winner'],threshold=p['t'],**measure(y[idx],p,y[fit].mean())))
        frame=pd.DataFrame(rows);frame=frame[frame.endpoint==ep]
        assert len(frame)==360
        frame.to_csv(R/('14_final_internal_selection_results.csv' if ep=='internal' else '13_final_four_variant_results.csv'),index=False)
        pd.DataFrame(sample).to_csv(ROOT/'results'/(ep+'_labels_after_lock.csv'),index=False)
        means,st,rank,eff=aggregate(frame,ep)
        if ep=='internal':lock(means,st)
        stats.append(st);ranks.append(rank);effects.append(eff)
    pd.concat(stats).to_csv(R/'15_final_paired_statistics.csv',index=False)
    pd.concat(effects).to_csv(R/'16_temperature_reliability_interaction.csv',index=False)
    r=pd.concat(ranks);r.to_csv(R/'ranks_and_means.csv',index=False)
    pd.DataFrame(assets).to_csv(R/'08_data_dependency_audit.csv',index=False)
    fig,ax=plt.subplots(figsize=(6,3.5))
    r[r.metric=='MCC'].pivot(index='key',columns='endpoint',values='avg_rank').plot.bar(ax=ax,rot=0,color=['#236263','#cd7e36'])
    ax.set(ylabel='Mean MCC rank (1 = best)',xlabel='Development candidate',ylim=(0,4.1))
    fig.tight_layout();fig.savefig(R/'average_rank.png',dpi=180)
if __name__=='__main__':analyze(sys.argv[1])

