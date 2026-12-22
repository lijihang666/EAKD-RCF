"""Sealed development matrix. No metrics computed by the workers."""
from protocol import *
import sys,concurrent.futures
def work(args):
    d,i,j,ep,path=args
    return str(task(d,path,i,j,ep,'development'))
def run(path):
    seal=read(ROOT/'reports/P2_gate.json')
    assert seal['status']=='PASS' and seal['code']==fingerprint()
    for name,h in seal['files'].items():assert sha((ROOT/name).read_bytes())==h
    for row in pd.read_csv(ROOT/'configs/input_hashes.csv').itertuples():
        assert sha((Path(path)/row.file).read_bytes()).upper()==row.sha
    rules=read(ROOT/'method_selection_rule.json')
    tasks=[(d,i,j,e,path) for j in range(5) for i in rules['repeat'] for d in ['Sick']+[n for n in rules['datasets'] if n!='Sick'] for e in ['internal','outer']]
    assert len(set(tasks))==180
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        for answer in pool.map(work,tasks):print(answer,flush=True)
    print('MATRIX_COMPLETE',flush=True)
if __name__=='__main__':run(sys.argv[1])

