import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from protocol import *
d,path=sys.argv[1:]
def invariant(z):
    drop={'seconds','post_seconds','inference_s','elapsed','peak','pred_s','model_sha','configuration_hash','id','phase'}
    def clean(v):
        if isinstance(v,dict):return {k:clean(a) for k,a in v.items() if k not in drop}
        if isinstance(v,list):return [clean(a) for a in v]
        return v
    return digest(clean(z))
rows=[]
for ep in (['outer','internal'] if d=='WDBC' else ['outer']):
    keys=('A','B','C','D','110','ensemble','teacher_only') if d=='WDBC' else ('A','B','C','D')
    a,b=[unpack(task(d,path,0,0,ep,'flip' if flip else 'smoke',keys,flip)) for flip in (False,True)]
    assert invariant(a)==invariant(b)
    assert all(a['details'][k]['model_sha']==b['details'][k]['model_sha'] for k in a['details'])
    q=a['split'];u,v=[q[k] for k in (('sub','val') if ep=='outer' else ('inner_sub','inner_val'))]
    t=a['teacher'];g=np.array(a['groups']);hidden=set(g[a['evaluation_ids']])|set(g[q['test']])
    assert not hidden & set(g[u+v]) and len(t['logs'])==31
    for h in t['logs']:
        assert set(h['fit_ids'])<=set(u) and not set(g[h['fit_ids']])&set(g[h['predict_ids']])
        for tr,ca in h['calibration']:
            assert set(tr+ca)==set(h['fit_ids']) and not set(g[tr])&set(g[ca])
        np.testing.assert_array_equal(h['raw'][2],h['cal'][2])
    for ix,child in enumerate(t['children']):
        assert set(child['ids'])==set(u)-set(child['target'])
        for h in t['logs'][ix*6+1:ix*6+6]:
            assert set(h['fit_ids']+h['predict_ids'])==set(child['ids'])
        pos=[u.index(j) for j in child['target']]
        np.testing.assert_allclose(np.array(t['train'])[pos],np.average(np.array(t['cal'])[:,pos],axis=0,weights=child['weights']),rtol=0,atol=1e-12)
    det=a['details']
    for x,y,field,equal in [('A','B','T',False),('A','B','lam',True),('A','C','T',True),('A','C','lam',False),('B','D','T',True),('C','D','lam',True)]:
        assert (det[x][field]==det[y][field])==equal
    for k,p in a['predictions'].items():
        lg=p['log'];st=a['stages'][k]['test']
        if k in variants:
            assert lg['head']==(len(v)>=60)
            np.testing.assert_allclose(lg['choices']['fixed']['raw'],np.array(st)[:,:2]@[.75,.25],atol=1e-12,rtol=0)
        assert p['p']==lg['choices'][lg['winner']]['p']
        rows.append(dict(dataset=d,endpoint=ep,key=k,head=lg['head'],winner=lg['winner'],test_label_flip='PASS',nested='PASS',hash=p['hash'],n=len(p['p']),id=a['id']))
    pd.DataFrame(rows).to_csv(ROOT/'results'/('smoke_'+d+'.csv'),index=False)
if d=='WDBC':
    task(d,path,0,0,'outer','sensitivity',('A',),protocol='M11-CF')
print('PASS',d)
