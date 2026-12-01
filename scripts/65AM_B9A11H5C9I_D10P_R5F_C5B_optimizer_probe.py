# -*- coding: utf-8 -*-
"""C5B | Local Mac controlled AdamW vs L-BFGS continuation from frozen C3.
Fixed fit-only samples, identical starting weights, loss and validation cohort.
No test cases for tuning; no original checkpoint modified. Diagnostic, not FE-NO.
"""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,time,copy,math
from pathlib import Path
import numpy as np
import torch

C4='65AM_B9A11H5C9I_D10P_R5F_C4_balanced_traction.py'
OUTPUT='H5C9I_D10P_R5F_C5B'

def imp(p,name):
 if not p.is_file():raise FileNotFoundError(str(p))
 spec=importlib.util.spec_from_file_location(name,str(p));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def writecsv(p,rows):
 if not rows:raise RuntimeError('No rows')
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def selected_frame(case,level):
 frames=np.asarray(case.eligible,dtype=int)
 return int(frames[np.argmin(abs(case.q[frames]-level))])

def samples(c1,train,fs,per_case,device,seed):
 rng=np.random.default_rng(seed)
 x=fs[:,0]*24; z=fs[:,1]*8
 hot=((x>=6)&(x<=9)|(x>=15)&(x<=18)) & ((z<=2.01)|(z>=5.99))
 critical=np.flatnonzero(hot)
 if len(critical)==0:raise RuntimeError('No critical cohesive nodes')
 data=[]
 for case in sorted(train,key=lambda c:c.case):
  for targetq in (.45,.88):
   frame=selected_frame(case,targetq)
   nh=per_case//2
   ix=np.r_[rng.choice(critical,nh,replace=len(critical)<nh),rng.choice(len(fs),per_case-nh,replace=False)]
   delta=float(case.disp[frame]);b=c1.tensor(c1.branch_vector(case.params['E1_MPa'],case.params['G13_MPa'],delta),device)
   xx=c1.tensor(fs[ix],device);yy=c1.tensor(case.s[frame,ix]/c1.S_SCALE,device)
   local=c1.tensor(hot[ix].astype(np.float32),device)
   data.append((b,xx,yy,local,delta))
 return data

def objective(model,ds,c1):
 losses=[]
 for b,x,y,local,delta in ds:
  pr=model(b,x)*(delta/.055)
  err=(pr-y).square()
  # Signed S33 (normal compression and opening), global S13 and local critical S13.
  base=1.8*err[:,0].mean()+2.2*err[:,1].mean()+.3*err[:,2].mean()
  qc=c1.tq(pr);qr=c1.tq(y)
  qloss=(qc-qr).square().mean()
  local_s13=(err[:,1]*local).sum()/(local.sum().clamp(min=1.))
  local_s33=(err[:,0]*local).sum()/(local.sum().clamp(min=1.))
  losses.append(base+.4*qloss+.65*local_s13+.4*local_s33)
 return torch.stack(losses).mean()

def selftest():
 # checks optimizer closure with fixed samples, independent of project files
 class Dummy(torch.nn.Module):
  def __init__(self):super().__init__();self.a=torch.nn.Parameter(torch.tensor(1.))
  def forward(self,x):return self.a*x
 m=Dummy();o=torch.optim.LBFGS(m.parameters(),lr=.4,max_iter=2,history_size=4,line_search_fn=None)
 def closure():
  o.zero_grad();loss=(m(torch.tensor(2.))-torch.tensor(4.)).square();loss.backward();return loss
 before=float(closure().detach());o.step(closure);after=float(closure().detach())
 assert after<before and np.isfinite(after)
 print('C5B SELFTEST PASS | deterministic LBFGS closure and fixed objective')

def run(root,a):
 c4=imp(root/'scripts'/C4,'r5fc5b_existing_c4')
 c1,c3,lock,fs,data,ck1,ck3,dest,recs,prov=c4.setup(root,'train',verify=True)
 tr=[c1.CaseData(r,data) for r in recs if r['split']=='train']
 val=[c1.CaseData(r,data) for r in recs if r['split']=='val']
 if len(tr)!=8 or len(val)!=2:raise RuntimeError('Expected unchanged 8/2 fit/validation split')
 device=c1.get_device(a.device);torch.manual_seed(a.seed);np.random.seed(a.seed)
 torch.set_num_threads(a.threads)
 # A small, deterministic, fixed full training batch is essential for L-BFGS.
 ds=samples(c1,tr,fs,a.queries,device,a.seed)
 m0=c4.model_from(c1,ck3,'model',device)
 baseline=c4.val_metrics(c1,m0,val,fs,device,c4.graph_edges(fs),{r['case']:r for r in recs})
 rows=[dict(optimizer='C3_frozen',evals=0,seconds=0.,train_loss=float(objective(m0,ds,c1).detach().cpu()),
            validation_score=c4.score(baseline),**baseline)]
 out=root/'results'/OUTPUT;out.mkdir(parents=True,exist_ok=True)
 config=dict(stage='C5B',seed=a.seed,per_case_queries=a.queries,updates=a.updates,
             AdamW_lr=a.adamw_lr,LBFGS_lr=a.lbfgs_lr,LBFGS_history=a.history,
             training_cases=[c.case for c in tr],validation_cases=[c.case for c in val],
             dataset_lock_sha256=prov['C0_sha'],source_C3_sha256=prov['C3_sha'],device=str(device),
             note='Fixed fit-only collocation batch; no test input used; C3 unchanged')
 selected='C3_frozen';best_score=c4.score(baseline)
 comparison=[]
 for arm in ('adamw','lbfgs'):
  model=c4.model_from(c1,ck3,'model',device)
  if arm=='adamw':
   opt=torch.optim.AdamW(model.parameters(),lr=a.adamw_lr,weight_decay=1e-6)
   steps=a.updates
  else:
   opt=torch.optim.LBFGS(model.parameters(),lr=a.lbfgs_lr,max_iter=2,max_eval=3,
                          history_size=a.history,line_search_fn=None,
                          tolerance_grad=1e-9,tolerance_change=1e-12)
   steps=math.ceil(a.updates/2)
  calls=0;t0=time.perf_counter();bestarm=(float('inf'),None,None)
  for step in range(1,steps+1):
   model.train()
   if arm=='adamw':
    opt.zero_grad(set_to_none=True);loss=objective(model,ds,c1)
    if not bool(torch.isfinite(loss).item()):raise RuntimeError('Nonfinite loss '+arm)
    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step();calls+=1
   else:
    def closure():
     nonlocal calls
     opt.zero_grad(set_to_none=True)
     ls=objective(model,ds,c1)
     if not bool(torch.isfinite(ls).item()):raise RuntimeError('Nonfinite LBFGS closure')
     ls.backward();calls+=1
     return ls
    opt.step(closure)
   if step==steps or step%max(1,steps//4)==0:
    model.eval();vm=c4.val_metrics(c1,model,val,fs,device,c4.graph_edges(fs),{r['case']:r for r in recs})
    sc=c4.score(vm);elapsed=time.perf_counter()-t0
    row=dict(optimizer=arm,evals=calls,seconds=elapsed,
             train_loss=float(objective(model,ds,c1).detach().cpu()),validation_score=sc,**vm)
    rows.append(row)
    print(arm,'step',step,'gradient calls',calls,'validation',round(sc,6),'S13',round(vm['s13_all'],5),
          'hot',round(vm['s13_hot'],5),flush=True)
    gate,tests=c4.safeguards(vm,baseline,a)
    # Check both overall validation metric and the original C4 hotspot safeguarding.
    if gate and sc<bestarm[0]:bestarm=(sc,copy.deepcopy(model.state_dict()),row)
  if bestarm[1] is not None:
   path=out/'checkpoints'/(arm+'_candidate.pt');path.parent.mkdir(exist_ok=True)
   torch.save(dict(model=bestarm[1],optimizer=arm,provenance=prov,
                   validation_metrics=bestarm[2],source='C3'),path)
   if bestarm[0]<best_score: selected=arm;best_score=bestarm[0]
  comparison.append(dict(optimizer=arm,accepted_candidate=bestarm[1] is not None,
                         candidate_score=bestarm[0] if bestarm[1] is not None else None,
                         gradient_evaluations=calls,seconds=time.perf_counter()-t0))
 config.update(selected=selected,base_validation_metrics=baseline,optimizer_comparison=comparison,
               final_test_used=False,selected_is_not_full_FE_NO_coupling=True)
 writecsv(out/'csv'/'R5F_C5B_optimizer_validation.csv',rows)
 (out/'summaries').mkdir(exist_ok=True)
 (out/'summaries'/'R5F_C5B_decision.json').write_text(json.dumps(config,indent=2,allow_nan=False))
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 (out/'plots').mkdir(exist_ok=True)
 fig,ax=plt.subplots(figsize=(7,4))
 for arm in ('adamw','lbfgs'):
  rr=[r for r in rows if r['optimizer']==arm]
  ax.plot([r['evals'] for r in rr],[r['validation_score'] for r in rr],marker='o',label=arm)
 ax.axhline(c4.score(baseline),ls='--',color='gray',label='frozen C3')
 ax.set(xlabel='Gradient evaluations (not epochs)',ylabel='Validation composite score',title='C5B: AdamW vs L-BFGS');ax.legend();fig.tight_layout()
 fig.savefig(out/'plots'/'R5F_C5B_01_optimizer_validation.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,4))
 for arm in ('adamw','lbfgs'):
  rr=[r for r in rows if r['optimizer']==arm]
  ax.plot([r['seconds'] for r in rr],[r['s13_all'] for r in rr],marker='o',label=arm+' global S13')
  ax.plot([r['seconds'] for r in rr],[r['s13_hot'] for r in rr],ls='--',label=arm+' hotspot S13')
 ax.axhline(baseline['s13_hot'],ls=':',color='gray',label='C3 hotspot baseline')
 ax.set(xlabel='Elapsed seconds',ylabel='Validation MAE [MPa]',title='C5B: global vs local shear');ax.legend(fontsize=8);fig.tight_layout()
 fig.savefig(out/'plots'/'R5F_C5B_02_S13_tradeoff.png',dpi=160);plt.close(fig)
 print('C5B COMPLETE | selected:',selected,'| results',out)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',choices=['selftest','check','run'],default='check');p.add_argument('--project',default='.')
 p.add_argument('--device',choices=['mps','cpu','auto'],default='mps')
 p.add_argument('--threads',type=int,default=4);p.add_argument('--seed',type=int,default=20261114)
 p.add_argument('--updates',type=int,default=24);p.add_argument('--queries',type=int,default=192)
 p.add_argument('--adamw-lr',type=float,default=8e-5);p.add_argument('--lbfgs-lr',type=float,default=.4)
 p.add_argument('--history',type=int,default=10)
 p.add_argument('--required-s13-improvement',type=float,default=.01)
 p.add_argument('--s33-tolerance',type=float,default=.05)
 p.add_argument('--hot-tolerance',type=float,default=.10)
 p.add_argument('--q-tolerance',type=float,default=.10)
 p.add_argument('--gradient-tolerance',type=float,default=.10)
 a=p.parse_args()
 if a.updates<2 or a.queries<32 or a.history<2:raise ValueError('Invalid sample/optimization settings')
 if a.stage=='selftest':selftest();return
 root=Path(a.project).resolve()
 c4=imp(root/'scripts'/C4,'r5fc5b_check_C4');c1,c3,lock,fs,data,ck1,ck3,dest,recs,prov=c4.setup(root,'train',verify=True)
 print('C5B CHECK PASS | 8 training and 2 validation cases locked | C3 checkpoint unchanged')
 if a.stage=='run':run(root,a)
if __name__=='__main__':main()
