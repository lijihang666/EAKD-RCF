"""Prepare a deduplicated plan after decision. Execution requires explicit separate approval."""
from protocol import *
from baselines import CLASSIC,KD,NEW,run as baseline
import sys
R=ROOT/'reports'
def registry(base):
    cells=[format(i,'03b') for i in range(7,-1,-1)]
    controls=['supervised','KD','student','ensemble','noKD_RCF','KD_RCF','teacher_only','fixed',base]
    temps='T_INC T_FIXED T_DOWN T_CLASS_ENTROPY T_SAT T_MEAN_FIXED'.split()
    rels='REL_GLOBAL REL_FIXED REL_CONDITIONAL REL_BALANCED'.split()
    main={2:CLASSIC+KD+NEW+['ensemble','teacher_only',base],3:controls,4:cells,5:[base,'noBrier'],6:temps,7:rels}
    registered={};alias={}
    for num in [3,4,5,6,7,2]:
        for k in main[num]:
            if k in CLASSIC+KD[1:]+NEW:obj=('baseline',k)
            elif k in cells or k==base or k in temps+rels:
                obj=('student',*spec(k,base),'C0' if k in cells and k[-1]=='0' else 'full')
            else:obj=('control',k)
            alias[k]=registered.setdefault(obj,k)
    alias['Class-weighted LR']='LR'
    return main,alias
def freeze():
    dec=read(R/'decision.json');base=dec['default']
    assert dec['evidence']==sha((R/'14_final_internal_selection_results.csv').read_bytes())
    assert dec['rule']==sha((ROOT/'method_selection_rule.json').read_bytes())
    assert len(pd.read_csv(R/'13_final_four_variant_results.csv'))==360
    files=list(ROOT.glob('*.py'))+list((ROOT/'configs').glob('*'))+[ROOT/'method_selection_rule.json',ROOT/'requirements.txt',R/'03_final_method_definition.md']
    freeze=dict(status='FROZEN_DEVELOPMENT_SELECTION_ONLY',approved_for_formal_run=False,selected=base,mechanisms=variants[base],
        protocol='M12-S',weight='TARGET_EXCLUDED_NESTED_WEIGHT',scheme='A',fixed_teacher=.25,
        parameters=F.asdict(config(0)),seeds=list(range(42,47)),selection=dec,
        formulas=(R/'03_final_method_definition.md').read_text(encoding='utf-8'),
        hashes={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in files if p.is_file()})
    freeze['configuration_hash']=digest(freeze)
    f=ROOT/'FINAL_REVISED_CONFIG.json'
    if f.exists():assert freeze==read(f)
    else:save(f,freeze)
    main,alias=registry(base)
    rows=[]
    for k in main[4]:
        rows.append(dict(id=k,T=spec(k,base)[0],R=spec(k,base)[1],C='full' if k[2]=='1' else 'head_else_fixed',Brier=True,canonical=alias[k],base=base,protocol='M12-S/M13',status='PLANNED_NOT_RUN'))
    pd.DataFrame(rows).to_csv(R/'18_final_ablation_manifest.csv',index=False)
    coverage=pd.read_csv(R/'FINAL_REVIEWER_COVERAGE.csv',keep_default_na=False)
    assert len(coverage)==coverage.comment_id.nunique()==66
    for idx,row in coverage.iterrows():
        if row.experiment_id:coverage.at[idx,'configuration_hash']='plan reference '+freeze['configuration_hash']+' (scope pending)'
    coverage.to_csv(R/'FINAL_REVIEWER_COVERAGE.csv',index=False,encoding='utf-8-sig')
    ids=lambda n:'EXP-%02d'%n
    extra={1:'A B C D',8:'M11-CF M12-O M12-S M12-F GLOBAL Identity Guarded POOL_D fallback K0-K5',
           9:'IR <3 / 3–10 / >=10, size <300 / 300–999 / >=1000, remove Sick',
           10:'5 10 20 50 100',11:'ECE Brier NLL BSS slope bins AP',12:'Sub OOF and pure student reliability on vs neutral, gradients',
           13:'independent Sub/Val reallocation and eligibility',14:'32 vs 64-32, original gamma x tau grid',
           15:'latency batch/single memory deployment size',16:'corrupt Sub OOF p to 1-p, 0/5/10/20%',
           17:'flip Sub labels 0/5/10/20%',18:'paired dataset contrasts + intervals + ranks'}
    budgets={1:'39060 base,33480 sigmoid,720 students plus heads/calibration see 08',2:'38 incremental estimators per fold incl 8 KD students, excluding shared KD',3:'217 base+186 sigmoid+3 students per fold shared',4:'3 additional students/fold',5:'1 additional student/fold',6:'4 additional students/fold after aliasing',7:'2 additional students/fold after aliasing',
        8:'per fold M11=post only, O +217/186/1 Full, F +5x217/186/1 after Full, global +1 student if same teachers, calibration post only',
        9:'0',10:'217/186/1 per feasible intervention minimum',11:'0',12:'0 with gradient observer and pure student retained, otherwise paired students',13:'217/186/1 per changed allocation',14:'up to 7 students per fold',15:'0 with models retained, else rebuild selected DAG',16:'3 students per nonzero level',17:'217/186/3 per nonzero level',18:'0'}
    deps={1:'P2',2:'03 teachers',3:'01 decision',4:'03',5:'03',6:'04',7:'04',8:'03',9:'02',10:'01 decision',11:'02–08',12:'03,07',13:'03',14:'03',15:'02,03 during fit',16:'03',17:'01 decision',18:'02–17'}
    tasks=[]
    for n in range(1,19):
        ex=ids(n);matched=n in main
        tasks.append(dict(experiment=ex,datasets='core9' if n<=7 else 'WDBC,Sick proposed' if n in [16,17] else 'matched sources' if n in [9,11,12,15,18] else 'pending representative panel',
            repeats='0,1' if n==1 else '0..4 proposed' if matched else 'inherit or approval pending',folds='0..4' if n<=7 else 'matched scope pending',
            seed='42+repeat; interventions separately pending',methods='|'.join(main[n]) if matched else extra[n],
            fit_budget=budgets[n],dependencies=deps[n],reuse='same scope and hash only; see canonical_dag.csv' if matched else 'derived' if n in [9,11,18] else 'see 09',
            output='results/development' if n==1 else 'results/formal/'+ex,priority='P0' if n<=7 else 'P1',
            reviewers='|'.join(coverage[coverage.experiment_id.str.contains(ex)].comment_id) or 'development rationale',
            status='DEVELOPMENT_ONLY' if n==1 else 'PLANNED_NOT_RUN',blocker='' if n==1 else 'author approval; external qualification separate' if matched else 'approval + scope/parameter lock; see diagnostic_specification'))
    pd.DataFrame(tasks).to_csv(R/'10_final_experiment_manifest.csv',index=False)
    dag=[]
    for k in sorted(set(alias.values())):
        exs=[ids(n) for n,v in main.items() if k in [alias[t] for t in v]]
        dag.append(dict(canonical=k,labels='|'.join(t for t in alias if alias[t]==k),experiments='|'.join(exs),
            parent='Sub' if k in CLASSIC+NEW else 'Sub teacher chain',id=digest([freeze['configuration_hash'],k]),units=225))
    pd.DataFrame(dag).to_csv(R/'canonical_dag.csv',index=False)
    print(base,len(dag),len(dag)*225)
def formal(path,approve):
    f=read(ROOT/'FINAL_REVISED_CONFIG.json')
    h=f.pop('configuration_hash')
    if approve!=h or digest(f)!=h:raise PermissionError('Need separate author approval of exact manifest')
    for n,w in f['hashes'].items():assert sha((ROOT/n).read_bytes())==w
    for row in pd.read_csv(ROOT/'configs/input_hashes.csv').itertuples():assert sha((Path(path)/row.file).read_bytes()).upper()==row.sha
    base=f['selected'];main,alias=registry(base)
    keys=sorted(set(alias.values())-set(CLASSIC+KD[1:]+NEW))
    for d in splits.CORE:
        for i in range(5):
            for j in range(5):
                dest=task(d,path,i,j,'outer','formal',keys,base=base)
                z=unpack(dest);X,y,ids,g,q=data(d,path,i,j)
                y[q['test']]=-1
                for method in CLASSIC+KD[1:]+NEW:
                    p=dest.parent/(method+'.json')
                    token=digest([h,z['id'],method])
                    if p.exists():
                        stored=read(p);assert stored['id']==token and digest(stored['body'])==stored['hash'];continue
                    a=baseline(method,config(i),X,y,g,ids,q['sub'],q['val'],q['test'],z['teacher'])
                    save(p,dict(id=token,body=a,hash=digest(a)))
if __name__=='__main__':
    if sys.argv[1:]==['--freeze']:freeze()
    elif len(sys.argv)==4 and sys.argv[1]=='--approved-core':formal(*sys.argv[2:])
    else:raise SystemExit('No implicit training')

