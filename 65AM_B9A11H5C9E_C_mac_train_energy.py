#!/usr/bin/env python3
"""H5-C9E-C: learn/test a conservative local 2-mode interface operator.
The force is an energy derivative, with SPD tangent via positive quadratic +
nonnegative quartic ridge terms.  Training and model choice use TRAIN/VAL only.
Test results are reported once; this is NOT full 26x26 or coupled convergence.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
PLAN=BASE/'energy_interface_pilot01/H5C9E_plan.json'
SRC=Path('H5C9E_exports/H5C9E_force_dataset.csv')
OUT=BASE/'energy_interface_fit01'
PAIRS={'inner_left':(5,6),'inner_right':(14,15)}
V=np.array([[1,0],[0,1],[2**-.5,2**-.5]],dtype=float)
STEP=.04

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rms(x):
 z=np.asarray(x,dtype=float)
 return float(np.sqrt(np.mean(z*z)))
def softplus(t):return np.logaddexp(0,np.asarray(t,float))
def inv_softplus(v):
 v=np.maximum(np.asarray(v,float),1e-10)
 return np.log(np.expm1(v))

def params_to_parts(param,eps):
 # normalized units of work-conjugate force per normalized z
 l11,l21,l22=np.array([softplus(param[0]),param[1],softplus(param[2])],float)
 L=np.array([[l11,0],[l21,l22]])
 K=L@L.T+eps*np.eye(2)
 beta=softplus(param[3:6])
 return K,beta

def gradient(q,ref,model):
 """dE/dq in work conjugate normalized-q coordinates (N mm)."""
 z=(np.asarray(q,float)-ref)/STEP
 K,beta=params_to_parts(np.asarray(model['params']),model['eps'])
 v=z@V.T
 g=np.asarray(model['w_anchor'],float)+z@K.T+(v**3*beta)@V
 return g

def stiffness(q,ref,model):
 """Hessian of physical interface energy wrt q, in N mm."""
 z=(np.asarray(q,float)-ref)/STEP
 K,beta=params_to_parts(np.asarray(model['params']),model['eps'])
 for k,v in enumerate(V):K=K+3*beta[k]*(v@z)**2*np.outer(v,v)
 return K/STEP

def potential(q,ref,model):
 """Energy in N mm; derivative exactly equals gradient() above."""
 z=(np.asarray(q,float)-ref)/STEP
 K,beta=params_to_parts(np.asarray(model['params']),model['eps'])
 return float(STEP*(np.asarray(model['w_anchor'])@z+.5*z@K@z+np.dot(beta,(V@z)**4)/4))

def unconstrained_fit(z,y):
 """Affine (possibly nonconservative) comparator, anchor-subtracted."""
 return np.linalg.lstsq(z,y,rcond=None)[0].T

def encode_K(K):
 L=np.linalg.cholesky(K)
 return np.array([inv_softplus(L[0,0]),L[1,0],inv_softplus(L[1,1])],float)

def train_one(data,variant):
 """Two constant-material modes; w in physically work-conjugate units."""
 rows=data[data.split=='TRAIN'].copy()
 rows=rows.sort_values('job')
 if len(rows)!=6:raise RuntimeError('Need exactly 6 TRAIN states')
 center=rows[(abs(rows.dqa)<1e-13)&(abs(rows.dqb)<1e-13)]
 if len(center)!=1:raise RuntimeError('Missing unique TRAIN anchor for force offset')
 w_anchor=np.array(center.iloc[0].work_fem,float)
 x=rows[['dqa','dqb']].to_numpy(float)/STEP
 y=np.vstack(rows.work_fem.to_numpy())-w_anchor[None]
 # Dynamic scale makes the tiny local stiffness numerically resolvable.
 scale=max(float(np.linalg.norm(y,axis=1).max()),1e-9)
 Kraw=unconstrained_fit(x,y)/scale
 Ks=.5*(Kraw+Kraw.T)
 eig,vec=np.linalg.eigh(Ks)
 eig=np.maximum(eig,1e-4)
 K0=vec@np.diag(eig)@vec.T
 eps=1e-5
 par0=np.r_[encode_K(K0-eps*np.eye(2) if np.linalg.eigvalsh(K0).min()>eps else K0),np.full(3,-11.)]
 def residual(p):
  K,beta=params_to_parts(p,eps)
  pred=x@K.T+((x@V.T)**3*beta)@V
  # Stronger penalty on quartic until evidence supports nonlinearity.
  w=0.025 if variant=='nonlinear' else 1e5
  return np.r_[(pred-y/scale).ravel(),0.01*(K-K0).ravel(),w*beta]
 opt=least_squares(residual,par0,max_nfev=1000,xtol=1e-11,gtol=1e-11,ftol=1e-11)
 if not opt.success and np.linalg.norm(opt.fun)>1:raise RuntimeError('Fit failed: '+opt.message)
 # Convert learned parameters from scaled work to N mm exactly.
 K,beta=params_to_parts(opt.x,eps)
 K*=scale;beta*=scale
 # Re-encode physical K (eps rescales too) for direct energy evaluation.
 eps_phys=eps*scale
 pphys=np.r_[encode_K(K-eps_phys*np.eye(2)),inv_softplus(beta)]
 model={'variant':variant,'params':pphys.tolist(),'eps':eps_phys,
       'w_anchor':w_anchor.tolist(),'training_work_scale_Nmm':scale,
       'fit_cost':float(np.linalg.norm(opt.fun))}
 return model

def read_and_check(root):
 pf=root/PLAN;hf=pf.parent/'H5C9E_plan.sha256';meta=root/'H5C9E_exports/H5C9E_export_summary.json';sf=root/SRC
 for p in (pf,hf,meta,sf):
  if not p.is_file():raise FileNotFoundError('Missing prior plan/export: '+str(p))
 if sha(pf)!=hf.read_text().strip():raise RuntimeError('Altered original plan')
 plan=json.loads(pf.read_text());s=json.loads(meta.read_text())
 if s['plan_sha256']!=sha(pf) or s['csv_sha256']!=sha(sf) or s['case_count']!=24:
  raise RuntimeError('Export does not match locked prospective plan')
 if s['anchor_sha256']!=plan['original_65V_anchor_sha256']:
  raise RuntimeError('Changed original 65V anchor')
 anchor=root/'B9_coupled_anchor/B9_65V_anchor.npz'
 if sha(anchor)!=s['anchor_sha256']:raise RuntimeError('Saved original 65V anchor changed')
 with np.load(anchor,allow_pickle=False) as z:
  sc=np.asarray(z['c_scale'],float).reshape(-1);q0=np.asarray(z['q'],float).reshape(-1)
 if q0.shape!=(26,) or sc.shape!=(26,):raise RuntimeError('Invalid original anchor shape')
 raw=pd.read_csv(sf)
 req={'job','region','split','qa','qb','dqa','dqb','face','output_q_index_0based','FEM_g_N','old_NO_g_N','force_scale_N','c_scale_mm'}
 if not req.issubset(raw):raise RuntimeError('Missing export columns: '+str(req-set(raw)))
 if len(raw)!=216 or raw[['job','output_q_index_0based']].duplicated().any():raise RuntimeError('Missing/duplicate 24x9 outputs')
 if not np.isfinite(raw[['dqa','dqb','FEM_g_N','old_NO_g_N','force_scale_N','c_scale_mm']].to_numpy(float)).all():
  raise RuntimeError('Nonfinite export')
 if (raw.force_scale_N<=0).any() or (raw.c_scale_mm<=0).any():raise RuntimeError('Invalid scales')
 plan_by_job={c['job']:c for c in plan['cases']}
 if set(raw.job)!=set(plan_by_job):raise RuntimeError('Job IDs changed')
 for job,g in raw.groupby('job'):
  c=plan_by_job[job];qi,qj=c['q_indices_0based'];da,db=c['normalized_shifts']
  if len(g)!=9 or g.region.nunique()!=1 or g.split.nunique()!=1 or g.split.iloc[0]!=c['split']:
   raise RuntimeError('Inconsistent case metadata '+job)
  if g.region.iloc[0]!=c['region'] or not np.all(g.qa==qi) or not np.all(g.qb==qj):raise RuntimeError('Wrong q index/region '+job)
  if np.max(abs(g.dqa-da))>1e-12 or np.max(abs(g.dqb-db))>1e-12:raise RuntimeError('Changed q perturbation '+job)
  ids=g.output_q_index_0based.to_numpy(int)
  if np.max(abs(g.c_scale_mm.to_numpy()-sc[ids]))>1e-7:raise RuntimeError('Incorrect work scale '+job)
 return raw,plan

def make_samples(raw,region):
 a,b=PAIRS[region];sub=raw[raw.region==region]
 r=[]
 for job,g in sub.groupby('job'):
  v=g.set_index('output_q_index_0based')
  if a not in v.index or b not in v.index:raise RuntimeError('Missing local paired modes '+job)
  v=v.loc[[a,b]];row=v.iloc[0]
  r.append(dict(job=job,region=region,split=row['split'],dqa=float(row['dqa']),dqb=float(row['dqb']),
    work_fem=(v.FEM_g_N*v.c_scale_mm).to_numpy(float),
    work_old=(v.old_NO_g_N*v.c_scale_mm).to_numpy(float),
    scales=(v.force_scale_N*v.c_scale_mm).to_numpy(float)))
 df=pd.DataFrame(r)
 if df.split.value_counts().to_dict()!={'TRAIN':6,'VAL':3,'TEST':3}:
  raise RuntimeError('Invalid partition counts')
 return df

def eval_model(df,model):
 q=df[['dqa','dqb']].to_numpy(float)
 return np.vstack([gradient(qq,np.zeros(2),model) for qq in q])

def weighted_error(pred,ref,scale):return rms((np.asarray(pred)-np.asarray(ref))/np.asarray(scale))

def evaluate(df,model,tag):
 pred=eval_model(df,model);truth=np.vstack(df.work_fem);sig=np.vstack(df.scales)
 return weighted_error(pred,truth,sig)

def pipeline(raw,output,make_plots=True):
 summaries=[];rows=[];models={};partrows=[]
 for region in PAIRS:
  df=make_samples(raw,region);tr=df[df.split=='TRAIN'];val=df[df.split=='VAL'];test=df[df.split=='TEST']
  learned=[train_one(df,'linear'),train_one(df,'nonlinear')]
  selected=min(learned,key=lambda x:evaluate(val,x,'VAL'))
  val_old=weighted_error(np.vstack(val.work_old),np.vstack(val.work_fem),np.vstack(val.scales))
  val_new=evaluate(val,selected,'VAL')
  eligible=val_new<.99*val_old and all(np.isfinite(stiffness(q,np.zeros(2),selected)).all()
                                         and np.linalg.eigvalsh(stiffness(q,np.zeros(2),selected)).min()>0
                                         for q in pd.concat([tr,val])[['dqa','dqb']].to_numpy())
  # Trust radius predeclared from TRAIN + VAL only; test data never tune it.
  radius=max(float(np.linalg.norm(x)) for x in pd.concat([tr,val])[['dqa','dqb']].to_numpy())*1.05
  models[region]={'fitted_energy_model':selected,'val_old_RMS':val_old,'val_energy_RMS':val_new,
                  'energy_allowed_by_val':bool(eligible),'trust_radius_dq':radius,'q_indices_0based':list(PAIRS[region])}
  pnew=eval_model(df,selected)
  for k,c in enumerate(df.itertuples()):
   pred=np.array(pnew[k]);ref=np.asarray(c.work_fem);old=np.asarray(c.work_old);sigma=np.asarray(c.scales)
   inradius=np.linalg.norm([c.dqa,c.dqb])<=radius+1e-12
   use=eligible and inradius
   predguard=pred if use else old
   for i,qi in enumerate(PAIRS[region]):
    rows.append(dict(region=region,job=c.job,split=c.split,input_dqa=c.dqa,input_dqb=c.dqb,
      output_q_index_0based=qi,FEM_work_Nmm=ref[i],old_work_Nmm=old[i],
      energy_work_Nmm=pred[i],guarded_work_Nmm=predguard[i],
      work_scale_Nmm=sigma[i],selected_energy=bool(use)))
  for part,subset in df.groupby('split'):
   mask=df.split==part;eq=eval_model(df[mask],selected);y=np.vstack(df[mask].work_fem);old=np.vstack(df[mask].work_old)
   scale=np.vstack(df[mask].scales)
   selection=np.array([eligible and np.linalg.norm([r.dqa,r.dqb])<=radius+1e-12 for r in df[mask].itertuples()])
   guarded=np.where(selection[:,None],eq,old)
   partrows.append(dict(region=region,split=part,old_scaled_RMS=weighted_error(old,y,scale),
     energy_scaled_RMS=weighted_error(eq,y,scale),guarded_scaled_RMS=weighted_error(guarded,y,scale),
     energy_accepted_states=int(selection.sum()),sample_count=int(len(y))))
  K0=stiffness(np.zeros(2),np.zeros(2),selected)
  summaries.append(dict(region=region,selected_variant=selected['variant'],gate_open=bool(eligible),
    val_old_RMS=val_old,val_energy_RMS=val_new,trust_radius=radius,
    symmetry_error_pct=100*np.linalg.norm(K0-K0.T)/max(np.linalg.norm(K0,'fro'),1e-16),
    lambda_min_Nmm=float(np.linalg.eigvalsh(K0).min()),lambda_max_Nmm=float(np.linalg.eigvalsh(K0).max()),
    local_K_energy_Nmm=K0.tolist()))
 out=Path(output)
 if out.exists() and any(out.iterdir()):raise RuntimeError('Protected H5-C9E result directory exists: '+str(out))
 out.mkdir(parents=True,exist_ok=True)
 point=pd.DataFrame(rows);perf=pd.DataFrame(partrows)
 point.to_csv(out/'H5C9E_force_predictions.csv',index=False)
 perf.to_csv(out/'H5C9E_split_performance.csv',index=False)
 (out/'H5C9E_learned_models.json').write_text(json.dumps(models,indent=2)+'\n')
 (out/'H5C9E_summary.json').write_text(json.dumps(dict(stage='H5-C9E-C',
  local_2mode_only=True,no_full_coupling=True,no_unseen_materials=True,untouched_test_partition=True,
  physical_energy_and_SPD_local_tangent=True,model_selection_uses_test=False,
  adaptive_mechanism='Validation-gated whole-operator switch within a training/validation trust radius; no arbitrary force interpolation',
  scientific_scope='proof-of-concept, NOT novel architecture yet',regions=summaries,plots=6),indent=2)+'\n')
 if make_plots:plot_all(point,perf,models,out)
 print(perf.to_string(index=False));print('H5-C9E C completed:',out)
 return point,perf,models

def plot_all(point,perf,models,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 regions=list(PAIRS)
 for key,num,title in [('old_scaled_RMS','01','Original NO'),('energy_scaled_RMS','02','Learned conservative energy')]:
  fig,ax=plt.subplots(figsize=(8,4));b=perf.pivot(index='region',columns='split',values=key).loc[regions,['TRAIN','VAL','TEST']]
  x=np.arange(2);w=.24
  for i,part in enumerate(['TRAIN','VAL','TEST']):ax.bar(x+(i-1)*w,b[part],width=w,label=part)
  ax.set_xticks(x,regions);ax.set_ylabel('Normalized force RMS');ax.set_title(title+' by locked split');ax.legend();ax.grid(axis='y',alpha=.2)
  fig.tight_layout();fig.savefig(out/('H5C9E_'+num+'_split_errors.png'),dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4))
 for ax,region in zip(axes,regions):
  r=point[(point.region==region)&(point.split=='TEST')]
  a=r.FEM_work_Nmm.to_numpy();mn=min(np.r_[a,r.old_work_Nmm,r.energy_work_Nmm]);mx=max(np.r_[a,r.old_work_Nmm,r.energy_work_Nmm])
  ax.scatter(a,r.old_work_Nmm,label='Original NO',marker='o');ax.scatter(a,r.energy_work_Nmm,label='Conservative energy',marker='x')
  ax.plot([mn,mx],[mn,mx],'k--',linewidth=1);ax.set(title=region+' / TEST',xlabel='FEM work-force (N mm)',ylabel='Predicted work-force (N mm)');ax.legend()
 fig.tight_layout();fig.savefig(out/'H5C9E_03_test_force_scatter.png',dpi=180);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4))
 for ax,region in zip(axes,regions):
  r=point[(point.region==region)&(point.output_q_index_0based==PAIRS[region][0])].drop_duplicates('job')
  for part,marker in [('TRAIN','o'),('VAL','s'),('TEST','x')]:
   s=r[r.split==part];ax.scatter(s.input_dqa,s.input_dqb,label=part,marker=marker,s=55)
  t=np.linspace(0,2*np.pi,200);rho=models[region]['trust_radius_dq'];ax.plot(rho*np.cos(t),rho*np.sin(t),'k:',lw=1)
  ax.set(title=region+' q-space',xlabel='Δq_a',ylabel='Δq_b');ax.axhline(0,color='grey',lw=.5);ax.axvline(0,color='grey',lw=.5);ax.set_aspect('equal');ax.legend()
 fig.tight_layout();fig.savefig(out/'H5C9E_04_locked_q_design.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4));x=np.arange(2);w=.23
 p=perf[perf.split=='TEST'].set_index('region').loc[regions]
 for j,(col,title) in enumerate([('old_scaled_RMS','Old NO'),('energy_scaled_RMS','Energy'),('guarded_scaled_RMS','Guarded')]):
  ax.bar(x+(j-1)*w,p[col],w,label=title)
 ax.set_xticks(x,regions);ax.set_ylabel('Normalized TEST force RMS');ax.set_title('Untouched TEST: learned model versus validation-gated mechanism');ax.legend();ax.grid(axis='y',alpha=.2)
 fig.tight_layout();fig.savefig(out/'H5C9E_05_guarded_test_comparison.png',dpi=180);plt.close(fig)
 # Positive-definite learned Hessian across locked sample centers, not full FEM stability.
 fig,ax=plt.subplots(figsize=(8,4));pts=point.drop_duplicates(['region','job'])
 for region in regions:
  model=models[region]['fitted_energy_model']
  rr=pts[pts.region==region]
  vals=[float(np.linalg.eigvalsh(stiffness(np.array([r.input_dqa,r.input_dqb]),np.zeros(2),model)).min()) for r in rr.itertuples()]
  ax.plot(range(1,len(vals)+1),vals,marker='o',label=region)
 ax.set(xlabel='Sample index (each region)',ylabel='Smallest Hessian eigenvalue (N mm)',
        title='Local energy-model stiffness: positive across sampled q states')
 ax.axhline(0,color='black',lw=1);ax.grid(alpha=.2);ax.legend()
 fig.tight_layout();fig.savefig(out/'H5C9E_06_energy_hessian_eigenvalues.png',dpi=180);plt.close(fig)

def selftest():
 # Analytic energy-force-Hessian consistency on synthetic convex nonlinear potential.
 m={'params':np.r_[encode_K(np.array([[2.,.3],[.3,1.5]])),inv_softplus(np.array([.4,.2,.1]))].tolist(),
    'eps':1e-7,'w_anchor':[0.4,-0.3]}
 q=np.array([.01,-.02]);eps=1e-6
 g=np.array([(potential(q+eps*np.eye(2)[i],np.zeros(2),m)-potential(q-eps*np.eye(2)[i],np.zeros(2),m))/(2*eps) for i in range(2)])
 assert np.max(abs(g-gradient(q,np.zeros(2),m)))<1e-6
 K=stiffness(q,np.zeros(2),m)
 assert np.linalg.eigvalsh(K).min()>0 and np.allclose(K,K.T)
 J=np.column_stack([(gradient(q+eps*np.eye(2)[i],np.zeros(2),m)-gradient(q-eps*np.eye(2)[i],np.zeros(2),m))/(2*eps) for i in range(2)])
 assert np.max(abs(J-K))<1e-5
 print('H5-C9E-C SELFTEST PASS: exact force = energy gradient; tangent = symmetric positive Hessian')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['selftest','check','run']);p.add_argument('--project',default='.')
 a=p.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).expanduser().resolve();raw,plan=read_and_check(root)
 print('H5-C9E-C CHECK PASS: original anchor, 24 verified cases, 12/6/6 locked train/val/test')
 if a.stage=='check':return
 pipeline(raw,root/OUT)
if __name__=='__main__':main()
