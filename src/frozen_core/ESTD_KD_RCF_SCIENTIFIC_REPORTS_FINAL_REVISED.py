"""Single-fold CLI. Development matrices additionally require a sealed engineering gate."""
import argparse
from protocol import *
def main():
    p=argparse.ArgumentParser()
    p.add_argument('data_dir');p.add_argument('dataset',choices=splits.CORE)
    p.add_argument('--repeat',type=int,default=0);p.add_argument('--fold',type=int,default=0)
    p.add_argument('--keys',nargs='+',required=True)
    p.add_argument('--protocol',choices=['M12-O','M12-S','M11-CF','M12-F'],default='M12-S')
    p.add_argument('--global-weight',action='store_true')
    p.add_argument('--calibration',choices=['original','Guarded','Identity'],default='original')
    p.add_argument('--base',choices=list(variants),default='A',help='explicit factorial reference, not a frozen default')
    a=p.parse_args()
    valid=set(variants)|set('T_INC T_FIXED T_DOWN T_SAT T_CLASS_ENTROPY T_MEAN_FIXED REL_GLOBAL REL_BALANCED REL_FIXED REL_CONDITIONAL student KD noKD_RCF KD_RCF supervised fixed ensemble teacher_only POOL_D noBrier M13'.split())|{'K'+str(i) for i in range(6)}|{format(i,'03b') for i in range(8)}
    if not set(a.keys)<=valid:p.error('Unknown method')
    if a.protocol!='M12-S' and (len(a.keys)!=1 or a.keys[0] not in variants or a.calibration!='original'):p.error('one full candidate per protocol sensitivity')
    print(task(a.dataset,a.data_dir,a.repeat,a.fold,'outer','single_'+digest(vars(a))[:16],a.keys,base=a.base,protocol=a.protocol,nested=not a.global_weight,mode=a.calibration))
if __name__=='__main__':main()
