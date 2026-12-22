from __future__ import annotations
from typing import Mapping
from dataclasses import dataclass
import numpy as np
import core as F
from sklearn.metrics import matthews_corrcoef,f1_score
names=['LR','RF','XGB']
@dataclass
class CandidateScore:
    candidate_id: str
    calibrator_object_id: str
    threshold_object_id: str
    score: float
    metrics: Mapping[str, float]
    fit_ids: tuple[str, ...]
class CandidateSelector:
    """Frozen fixed-anchor guards/ties, evaluated only on S."""

    def __init__(self, cfg: F.ExperimentConfig):
        self.cfg = cfg

    def select(
        self, scores: Mapping[str, CandidateScore], *, enabled: bool,
    ) -> str:
        if not scores:
            raise ValueError("No candidate scores.")
        if not enabled:
            return "fixed" if "fixed" in scores else next(iter(scores))
        if "fixed" not in scores:
            return next(iter(scores))
        best_name = "fixed"
        fixed = scores["fixed"]
        fm = fixed.metrics
        fixed_score = fixed.score
        fixed_mcc = float(fm.get("MCC", 0.0))
        fixed_gmean = float(fm.get("GMean", 0.0))
        fixed_ece = float(fm.get("ECE", 0.0))
        fixed_brier = float(fm.get("Brier", 0.0))
        teacher_gain = float(self.cfg.rcf_teacher_min_gain)
        teacher_tie_tol = float(self.cfg.rcf_teacher_tie_tol)
        teacher_pool_ece_tol = float(self.cfg.rcf_teacher_pool_ece_tol)
        teacher_pool_brier_tol = float(self.cfg.rcf_teacher_pool_brier_tol)
        dynamic_brier_tol = float(self.cfg.rcf_dynamic_brier_tol)
        dynamic_tie_tol = float(self.cfg.rcf_dynamic_tie_tol)
        for name, candidate in scores.items():
            if name == "fixed":
                continue
            metrics = candidate.metrics
            score = candidate.score
            mcc = float(metrics.get("MCC", 0.0))
            gmean = float(metrics.get("GMean", 0.0))
            ece = float(metrics.get("ECE", 1.0))
            brier = float(metrics.get("Brier", 1.0))
            family = "teacher" if name.startswith("teacher") else name
            is_teacher_pool = name.startswith("teacher_pool:")
            allowed = score >= fixed_score + float(self.cfg.rcf_candidate_min_gain)
            if family == "teacher":
                allowed = score >= fixed_score + teacher_gain
                if is_teacher_pool:
                    allowed = allowed and ece <= fixed_ece + teacher_pool_ece_tol
                    allowed = allowed and brier <= fixed_brier + teacher_pool_brier_tol
                elif not allowed:
                    allowed = (
                        score >= fixed_score - teacher_tie_tol
                        and ece <= fixed_ece
                        and brier <= fixed_brier + dynamic_brier_tol
                    )
            elif family == "rcf":
                allowed = (
                    allowed
                    and ece <= fixed_ece + float(self.cfg.rcf_dynamic_ece_tol)
                    and brier <= fixed_brier + float(self.cfg.rcf_dynamic_brier_tol)
                )
            elif family == "student":
                allowed = (
                    fixed_mcc <= float(self.cfg.rcf_student_max_fixed_mcc)
                    and score >= fixed_score + float(self.cfg.rcf_student_min_gain)
                    and mcc >= fixed_mcc + float(self.cfg.rcf_student_mcc_gain)
                )
            if bool(self.cfg.rcf_pareto_guard):
                allowed = (
                    allowed
                    and score >= fixed_score + float(self.cfg.rcf_pareto_min_gain)
                    and ece <= fixed_ece + float(self.cfg.rcf_pareto_ece_tol)
                    and brier <= fixed_brier + float(self.cfg.rcf_pareto_brier_tol)
                )
            if bool(self.cfg.rcf_dual_pareto_guard):
                allowed = (
                    allowed
                    and mcc >= fixed_mcc - float(self.cfg.rcf_dual_mcc_tol)
                    and gmean >= fixed_gmean - float(self.cfg.rcf_dual_gmean_tol)
                    and ece <= fixed_ece + float(self.cfg.rcf_pareto_ece_tol)
                    and brier <= fixed_brier + float(self.cfg.rcf_pareto_brier_tol)
                )
            current = scores[best_name]
            current_metrics = current.metrics
            current_score = current.score
            current_family = "teacher" if best_name.startswith("teacher") else best_name
            current_ece = float(current_metrics.get("ECE", 1.0))
            current_brier = float(current_metrics.get("Brier", 1.0))
            replace_best = score > current_score
            if family == "teacher":
                replace_best = (
                    score > current_score + teacher_gain
                    or (
                        not is_teacher_pool
                        and score >= current_score - teacher_tie_tol
                        and ece <= current_ece
                        and brier <= current_brier + dynamic_brier_tol
                    )
                )
                if is_teacher_pool:
                    replace_best = (
                        replace_best
                        and ece <= current_ece + teacher_pool_ece_tol
                        and brier <= current_brier + teacher_pool_brier_tol
                    )
            elif family == "rcf" and current_family == "teacher":
                replace_best = (
                    score > current_score
                    or (
                        score >= current_score - dynamic_tie_tol
                        and ece <= current_ece
                        and brier <= current_brier + dynamic_brier_tol
                    )
                )
            if allowed and replace_best:
                best_name = name
        return best_name
def inputs(X,model,stack,w):
 return np.column_stack([model.predict_proba(X),F.sanitize_probabilities(np.average(stack,axis=0,weights=list(w.values()))),stack.T])
def raw(r,z,head,teacher,student=False):
 s,t=z[:,:2].T
 out={'fixed':.75*s+.25*t}
 if teacher:out.update(dict(teacher=t,**{'teacher_pool:'+n:z[:,i+2] for i,n in enumerate(names)}))
 if head is not None:out['rcf']=r._predict_rcf_blend(head,r._rcf_features(s,t,z[:,2:].T),s,t)[0]
 if student:out['student']=s
 return out
def fithead(r,z,y):
 s,t=z[:,:2].T
 obj=r._fit_rcf_head(y,r._rcf_features(s,t,z[:,2:].T))
 assert (obj is not None)==(len(y)>=60 and len(set(y))==2)
 return obj
def params(cal):
 if cal is None or cal.model is None:return None
 return [float(cal.model.coef_[0,0]),float(cal.model.intercept_[0])]
def grid(y,p,metric='MCC'):
 assert metric=='MCC'
 if len(set(y))<2:return .5
 g=np.linspace(.01,.99,199);pred=p[:,None]>=g
 tp=pred[y==1].sum(0).astype(float);fp=pred[y==0].sum(0).astype(float);tn=(y==0).sum()-fp;fn=(y==1).sum()-tp
 den=np.sqrt((tp+fp)*(tn+fn)*(tn+fp)*(tp+fn))
 return float(g[np.argmax(np.divide(tp*tn-fp*fn,den,out=np.zeros_like(tp),where=den>0))])
def score(y,p,t):
 pred=p>=t
 m=dict(MCC=matthews_corrcoef(y,pred),F1=f1_score(y,pred,zero_division=0),GMean=F.MetricUtils.gmean_from_confusion(y,pred),ECE=F.MetricUtils.ece_score(y,p,n_bins=10),Brier=np.mean((y-p)**2))
 return CandidateScore('','', '',F.MetricUtils.composite_score(m,'balanced'),m,())
def choose(c,scores):return CandidateSelector(c).select(scores,enabled=True)
def post(r,y,z,test,teach,kind='O',mode='original',pool='full'):
 c=r.cfg;head=fithead(r,z,y) if kind=='O' and pool in ('full','C0','POOL_D') else None
 v=raw(r,z,head,teach,pool in ('student','POOL_D'));out=raw(r,test,head,teach,pool in ('student','POOL_D'))
 if pool=='teacher_only':
  v={'teacher':z[:,1],**{'teacher_pool:'+n:z[:,i+2] for i,n in enumerate(names) if teach}}
  out={'teacher':test[:,1],**{'teacher_pool:'+n:test[:,i+2] for i,n in enumerate(names) if teach}}
 elif pool=='ensemble':
  v={'teacher':z[:,1]};out={'teacher':test[:,1]}
 elif pool!='full' and pool!='POOL_D':
  key=('rcf' if head is not None else 'fixed') if pool=='C0' else pool
  v={key:v[key]};out={key:out[key]}
 scores={};log={};objs={}
 for n,p in v.items():
  cal=F.ProbabilityCalibrator().fit(y,p) if mode!='Identity' else None
  beta=params(cal)
  use=cal is not None and beta is not None and np.isfinite(beta).all()
  variants=[None,cal] if mode=='original' and use else [cal] if mode=='Guarded' and use and beta[0]>0 else [None]
  vv=[]
  for obj in variants:
   q=obj.transform(p) if obj else p;t=grid(y,q);s=score(y,q,t);vv.append([bool(obj),t,s.score,s.metrics])
   if n not in scores or s.score>scores[n].score+1e-12 or (s.score>=scores[n].score-.002 and all(s.metrics[l]<=scores[n].metrics[l] for l in ['ECE','Brier'])):
    objs[n]=obj,t;scores[n]=s
  obj,t=objs[n];pr=obj.transform(out[n]) if obj else out[n]
  log[n]=dict(validation_raw=p,validation_final=obj.transform(p) if obj else p,beta=beta,applied=bool(obj),threshold=t,variants=vv,raw=out[n],p=pr)
 if pool=='teacher_only':
  win=choose(c,{'fixed':scores['teacher'],**{n:a for n,a in scores.items() if n!='teacher'}})
  if win=='fixed':win='teacher'
 else:win=choose(c,scores)
 sel=log[win]
 return sel['p'],sel['threshold'],dict(winner=win,choices=log,head=head is not None),[head,objs]
def role(r,y,z,test,idx,k,allow,folds,add=False):
 folds=[b for _,b in folds]
 S,H,C,A,D=[folds[(k+i)%5] for i in range(5)];R=np.r_[A,D]
 assert len(set(np.r_[S,H,C,R]))==len(idx)==len(S)+len(H)+len(C)+len(R)
 support=lambda q:min(np.bincount(y[q],minlength=2))
 head=fithead(r,z[R],y[R]);js=raw(r,z,head,allow,add);ts=raw(r,test,head,allow,add)
 sc={};vals={};logs={};mods={}
 for n,p in js.items():
  cal=F.ProbabilityCalibrator().fit(y[C],p[C]) if support(C)>=2 else None
  if cal:assert params(cal) and not cal.failed
  a1=cal.transform(p) if cal else p;pt=cal.transform(ts[n]) if cal else ts[n]
  t=grid(y[H],a1[H]) if support(H)>=2 else .5
  sc[n]=score(y[S],a1[S],t);vals[n]=(a1[S],pt,t)
  logs[n]=dict(score=sc[n].score,beta=params(cal),t=t,raw=ts[n],test=pt);mods[n]=cal
 win=choose(r.cfg,sc) if support(S) else 'fixed'
 return S,vals[win],dict(ids={l:idx[b] for l,b in zip('RCHS',[R,C,H,S])},counts=[np.bincount(y[b],minlength=2) for b in [R,C,H,S]],head=head is not None,C=support(C)>=2,H=support(H)>=2,S=support(S)>0,winner=win,choices=logs),[head,mods]
