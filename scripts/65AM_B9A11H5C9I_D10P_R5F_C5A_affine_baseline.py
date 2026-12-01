# -*- coding: utf-8 -*-
"""C5A | case-safe affine-material baseline for healthy 3D Abaqus fields.
No training, no FEM rerun; predicts full U and signed (S33,S13,S23) from
fit-only cases. Values at same imposed displacement are interpolated within
frame histories. Never uses validation/test targets to build the baseline.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
import numpy as np

OUT='H5C9I_D10P_R5F_C5A'
SCALE=np.array([20.,8.,8.],dtype=np.float64)

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def writecsv(p,rows):
 if not rows: raise RuntimeError('No output rows')
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def qindex(s):
 x=np.asarray(s,dtype=np.float64)/SCALE
 return np.maximum(x[...,0],0)**2 + x[...,1]**2+x[...,2]**2

def onset(x,q):
 for i in range(1,len(x)):
  if q[i-1]<1<=q[i] and x[i]>x[i-1]:
   return float(x[i-1]+(1-q[i-1])*(x[i]-x[i-1])/max(q[i]-q[i-1],1e-12))
 return None

class Case:
 def __init__(self,root,record,verify=True):
  self.rec=record;self.name=record['case']
  p=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/record['file']
  if not p.exists():raise FileNotFoundError(str(p))
  if verify and record.get('sha256') and sha(p)!=record['sha256']:raise RuntimeError('Hash mismatch '+self.name)
  with np.load(p,allow_pickle=False) as z:
   self.delta=z['imposed_displacement_mm'].astype(np.float64)
   self.u=z['U_mm'].astype(np.float32)
   self.s=z['cohesive_S_MPa'].astype(np.float32).reshape(len(self.delta),2304,3)
   self.refq=z['max_Q'].astype(np.float64)
   self.node_labels=z['node_labels'].copy()
   self.element_labels=z['cohesive_element_labels'].copy()
  if self.u.shape[1:]!=(13050,3) or self.s.shape[1:]!=(2304,3):raise RuntimeError('Mesh dimension mismatch '+self.name)
  if np.max(np.abs(qindex(self.s).max(axis=1)-self.refq))>1e-3:raise RuntimeError('Q inconsistent '+self.name)
  # Loading history increases through the ramp, then can plateau during hold.
  self.ramp_end=int(np.argmax(self.delta>=.0799)) if np.any(self.delta>=.0799) else len(self.delta)-1
  self.ramp_end=max(self.ramp_end,1)
  self.x=self.delta[:self.ramp_end+1]
  if np.any(np.diff(self.x)<=0):
   keep=np.r_[True,np.diff(self.x)>1e-9]
   self.ids=np.flatnonzero(keep)
  else:self.ids=np.arange(len(self.x))
  self.x=self.x[self.ids]
 def at(self,field,delta):
  if delta<self.x[0]-1e-7 or delta>self.x[-1]+1e-7:raise ValueError('Out-of-ramp displacement '+self.name)
  j=int(np.searchsorted(self.x,delta,'left'))
  if j<=0:return field[self.ids[0]].astype(np.float64)
  if j>=len(self.x):return field[self.ids[-1]].astype(np.float64)
  i0=self.ids[j-1];i1=self.ids[j]
  f=np.clip((delta-self.x[j-1])/max(self.x[j]-self.x[j-1],1e-12),0,1)
  return (1-f)*field[i0].astype(np.float64)+f*field[i1].astype(np.float64)

def features(rec):
 return np.array([1.,(rec['E1_MPa']-22620.)/1131.,(rec['G13_MPa']-3100.)/155.],dtype=np.float64)

def weights(train,request,lam):
 X=np.stack([features(c.rec) for c in train]); xx=features(request)
 P=np.diag([0.,lam,lam])
 B=np.linalg.solve(X.T@X+P,X.T)
 return xx@B

def predict(train,w,delta,field):
 # Linear in material parameters at fixed load; delta interpolation per case.
 return np.sum([v*c.at(getattr(c,field),delta) for v,c in zip(w,train)],axis=0)

def metrics(s_true,s_pred,refdelta,estimated_delta,case,stage):
 d=s_pred-s_true;qs=qindex(s_pred);qt=qindex(s_true)
 row=dict(case=case,stage=stage,displacement_mm=refdelta,reference_Qmax=float(qt.max()),baseline_Qmax=float(qs.max()),
          Qmax_signed_error=float(qs.max()-qt.max()),Qmax_absolute_error=float(abs(qs.max()-qt.max())),
          S33_MAE_MPa=float(abs(d[:,0]).mean()),S13_MAE_MPa=float(abs(d[:,1]).mean()),S23_MAE_MPa=float(abs(d[:,2]).mean()),
          stress_relative_L2_pct=float(100*np.linalg.norm(d)/max(np.linalg.norm(s_true),1e-12)))
 return row

def selftest():
 y=np.array([[-2.,4.,0.],[1.,0.,2.]])
 assert np.allclose(qindex(y),[.25,.065])
 train=[type('Z',(),{'rec':{'E1_MPa':22620+1131*a,'G13_MPa':3100+155*b}}) for a,b in [(0,0),(1,0),(0,1),(-1,-1)]]
 w=weights(train,{'E1_MPa':22620+1131*.3,'G13_MPa':3100+155*.4},1e-9)
 assert np.allclose(np.sum(w),1.,atol=1e-7)
 assert np.allclose(np.dot(w,[1.,2.,3.,-2.]),1+.3+2*.4,atol=1e-6)
 print('C5A SELFTEST PASS | signed Q, affine material weights')

def run(root,a):
 start=time.perf_counter()
 lock=json.loads((root/'results'/'H5C9I_D10P_R5F_C0'/'dataset_lock.json').read_text())
 splits=lock['splits']
 cohort=['val'] if a.cohort=='val' else ['test'] if a.cohort=='test' else ['val','test']
 assert set(splits['train']).isdisjoint(splits['val']) and set(splits['train']).isdisjoint(splits['test'])
 rec={r['case']:r for r in lock['cases']}
 if len(splits['train'])!=8:raise RuntimeError('Expected eight fit-only cases')
 print('Reading eight training material cases...',flush=True)
 fit=[Case(root,rec[name],verify=not a.skip_hash) for name in splits['train']]
 for c in fit[1:]:
  if not np.array_equal(c.node_labels,fit[0].node_labels) or not np.array_equal(c.element_labels,fit[0].element_labels):
   raise RuntimeError('Mismatched mesh labels: '+c.name)
 out=root/'results'/OUT
 rows=[];summary=[];urows=[];curves=[]
 for group in cohort:
  for name in splits[group]:
   target=Case(root,rec[name],verify=not a.skip_hash)
   if not np.array_equal(target.node_labels,fit[0].node_labels):raise RuntimeError('Nonidentical node ordering '+name)
   w=weights(fit,target.rec,a.ridge)
   # Evaluate near-initiation on five prespecified reference-Q stages, shared with C3/C4.
   allowed=np.asarray(rec[name]['eligible_frames'],dtype=int)
   frames=[]
   for level in [.30,.55,.72,.85,.94]:
    k=int(allowed[np.argmin(np.abs(target.refq[allowed]-level))])
    if k not in frames:frames.append(k)
   for k in frames:
    delta=float(target.delta[k]);sp=predict(fit,w,delta,'s');up=predict(fit,w,delta,'u')
    ss=target.s[k];uu=target.u[k]
    row=metrics(ss,sp,delta,delta,name,'near_Q')
    row.update(split=group,baseline='affine_3_parameter',U_relative_L2_pct=float(100*np.linalg.norm(up-uu)/max(np.linalg.norm(uu),1e-12)),
               U2_MAE_mm=float(np.mean(abs(up[:,1]-uu[:,1]))))
    rows.append(row)
   # Predict full Q history only along ramp and around initiation to prevent extrapolating outside stored training loads.
   x=[];qp=[];qr=[]
   for k in range(len(target.x)):
    delta=float(target.x[k])
    # Compare only within the common displacement range; no load extrapolation.
    if delta>min(c.x[-1] for c in fit)-1e-7 or delta>0.065:break
    sp=predict(fit,w,delta,'s')
    x.append(delta);qp.append(float(qindex(sp).max()));qr.append(float(target.refq[target.ids[k]]))
    curves.append(dict(case=name,split=group,displacement_mm=delta,Abaqus_Qmax=qr[-1],affine_Qmax=qp[-1]))
   o0=onset(x,qr);o1=onset(x,qp)
   summary.append(dict(case=name,split=group,Abaqus_onset_mm=o0,affine_onset_mm=o1,
                       affine_onset_abs_error_pct=(100*abs(o1/o0-1) if o0 and o1 else None),
                       affine_weights_json=json.dumps([float(v) for v in w])))
   print(name,group,'mean Q error',np.mean([r['Qmax_absolute_error'] for r in rows if r['case']==name]),'onset',o0,o1,flush=True)
  od=out/group
  sub=[r for r in rows if r['split']==group];sums=[r for r in summary if r['split']==group]
  writecsv(od/'csv'/'R5F_C5A_affine_metrics.csv',sub)
  writecsv(od/'csv'/'R5F_C5A_onset.csv',sums)
  writecsv(od/'csv'/'R5F_C5A_Q_curves.csv',[r for r in curves if r['split']==group])
  # No C3 checkpoint required to compute the independent baseline.
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  (od/'plots').mkdir(exist_ok=True)
  fig,ax=plt.subplots(figsize=(6,4));
  for name in splits[group]:
   rr=[r for r in curves if r['case']==name]
   ax.plot([r['displacement_mm'] for r in rr],[r['Abaqus_Qmax'] for r in rr],label=name+' FEM')
   ax.plot([r['displacement_mm'] for r in rr],[r['affine_Qmax'] for r in rr],'--',label=name+' affine')
  ax.axhline(1.,ls=':',color='gray');ax.set(xlabel='Displacement [mm]',ylabel='Max trial initiation Q',title='C5A material-affine baseline | '+group)
  ax.legend(fontsize=7);fig.tight_layout();fig.savefig(od/'plots'/'R5F_C5A_01_Q_curves.png',dpi=155);plt.close(fig)
  fig,axs=plt.subplots(1,2,figsize=(10,3.7))
  cc=[r['case'] for r in sums]
  axs[0].bar(np.arange(len(cc))-.17,[np.mean([r['S13_MAE_MPa'] for r in sub if r['case']==c]) for c in cc],.34,label='S13')
  axs[0].bar(np.arange(len(cc))+.17,[np.mean([r['S33_MAE_MPa'] for r in sub if r['case']==c]) for c in cc],.34,label='S33')
  axs[0].set(xticks=range(len(cc)),xticklabels=cc,ylabel='MAE [MPa]',title='Traction errors');axs[0].legend()
  yy=[r['affine_onset_abs_error_pct'] if r['affine_onset_abs_error_pct'] is not None else np.nan for r in sums]
  axs[1].bar(cc,yy);axs[1].set(ylabel='Absolute onset error [%]',title='Q=1 onset error')
  fig.tight_layout();fig.savefig(od/'plots'/'R5F_C5A_02_stress_onset.png',dpi=155);plt.close(fig)
  (od/'summaries').mkdir(exist_ok=True)
  (od/'summaries'/'R5F_C5A_audit.json').write_text(json.dumps(dict(stage='C5A',split=group,training_cases=splits['train'],evaluated_cases=splits[group],
         ridge=a.ridge,source='12-case R5F-B2B healthy 3D Abaqus arrays',method='per-output affine regression in E1 and G13 at matched load',
         result_for_test_descriptive_only=True,solver_coupling_not_proven=True,elapsed_seconds=time.perf_counter()-start),indent=2))
 print('C5A COMPLETE |',out)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',choices=['selftest','check','run'],default='check')
 p.add_argument('--project',default='.')
 p.add_argument('--cohort',choices=['val','test','all'],default='val')
 p.add_argument('--ridge',type=float,default=.10,help='Fixed slope shrinkage, no test tuning')
 p.add_argument('--skip-hash',action='store_true',help='For a disposable local smoke test only')
 a=p.parse_args()
 if a.ridge<0:raise ValueError('ridge must be nonnegative')
 if a.stage=='selftest':selftest()
 elif a.stage=='check':
  root=Path(a.project).expanduser().resolve();lock=json.loads((root/'results'/'H5C9I_D10P_R5F_C0'/'dataset_lock.json').read_text());
  for r in lock['cases']:
   if not (root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/r['file']).exists():raise FileNotFoundError(r['file'])
  print('C5A CHECK PASS |',len(lock['cases']),'NPZ files present')
 else:run(Path(a.project).expanduser().resolve(),a)
