#!/usr/bin/env python3
"""H5-C9H C: compare frozen NO, conditioned force offsets, symmetric positive-definite energy laws.
Prospectively locked new H TEST never used for training, tuning, or gate thresholds.
G previously examined cases are DEVELOPMENT only. No 7-region coupling or neural operator claims.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
OUT=BASE/'h_conditioned_interface01'
PAIRS={'inner_left':(5,6),'inner_right':(14,15)}
MODELS=['Original NO','Frozen anchor-bias NO','Fixed SPD','Material-offset SPD','Material-conditioned SPD']
LAMS=[1e-5,1e-4,1e-3,1e-2,1e-1,1.]
QREF=.08;MREF=.05

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
 return h.hexdigest()

def matrix(m,q):
 """Two work-force equations, 20 energy-conjugate linear coefficients."""
 z=np.asarray(q,dtype=float)/QREF;v=np.asarray(m,dtype=float)/MREF
 f=np.zeros((2,20));f[0,0]=1;f[1,1]=1
 for j in range(3):f[0,2+2*j]=v[j];f[1,3+2*j]=v[j]
 def kcolumns(start,w):
  f[0,start+0]+=w*z[0];f[0,start+1]+=w*z[1]
  f[1,start+1]+=w*z[0];f[1,start+2]+=w*z[1]
 kcolumns(8,1)
 for j in range(3):kcolumns(11+3*j,v[j])
 return f

def energy_params(p,m):
 v=np.asarray(m,float)/MREF
 b=p[:2].copy()
 for j in range(3):b+=p[2+2*j:4+2*j]*v[j]
 k=p[8:11].copy()
 for j in range(3):k+=p[11+3*j:14+3*j]*v[j]
 K=np.array([[k[0],k[1]],[k[1],k[2]]],float)/QREF
 ev,U=np.linalg.eigh(K)
 # SPD eigenvalue floor, fixed before validation; projection is symmetric in q.
 floor=1e-8
 K=U@np.diag(np.maximum(ev,floor))@U.T
 return b,K

def pred_energy(p,m,q):
 b,K=energy_params(p,m)
 q=np.asarray(q,float)
 return b+K@q

def scalar_energy(p,m,q):
 b,K=energy_params(p,m);q=np.asarray(q,float)
 return float(b@q+.5*q@K@q)

def cases_from(rows,kind):
 req=['job','region','mode_0based','dqa','dqb','E1_MPa','E2_MPa','G12_MPa','FEM_work_Nmm','old_NO_work_Nmm','force_scale_N','c_scale_mm']
 if any(c not in rows for c in req):raise RuntimeError('Input CSV missing fields: '+str(set(req)-set(rows)))
 cases=[]
 for job,g in rows.groupby('job'):
  if len(g)!=2:raise RuntimeError('Wrong number of modes for '+job)
  g=g.sort_values('mode_0based');reg=g.region.iloc[0];pair=PAIRS.get(reg)
  if pair is None or g.mode_0based.tolist()!=list(pair):raise RuntimeError('Bad mode pair '+job)
  if any(g.region!=reg):raise RuntimeError('Mixed regions in '+job)
  m=np.array([float(g[c].iloc[0])/n-1 for c,n in [('E1_MPa',46500),('E2_MPa',12500),('G12_MPa',4750)]])
  q=g[['dqa','dqb']].to_numpy(float)[0]
  if not np.allclose(g[['dqa','dqb']].to_numpy(float),q,atol=1e-10):raise RuntimeError('Mismatched q per job')
  sc=(g.force_scale_N*g.c_scale_mm).to_numpy(float)
  if np.min(sc)<=0:raise RuntimeError('Nonpositive scale')
  y=g.FEM_work_Nmm.to_numpy(float);old=g.old_NO_work_Nmm.to_numpy(float)
  if not np.isfinite(np.concatenate([m,q,sc,y,old])).all():raise RuntimeError('Nonfinite data '+job)
  split=g.split.iloc[0] if 'split' in g else 'DEV'
  typ=g.experiment_type.iloc[0] if 'experiment_type' in g else 'mixed'
  cases.append(dict(job=job,region=reg,split=split,typ=typ,phase=kind,q=q,m=m,y=y,old=old,scale=sc))
 return cases

def dev_from_g(g):
 out=g.rename(columns={'mode':'mode_0based','Original NO':'old_NO_work_Nmm','work_scale_Nmm':'work_scale_combined'})
 if not {'region','job','mode_0based','FEM_work_Nmm','old_NO_work_Nmm','work_scale_combined','dqa','dqb','delta_E1','delta_E2','delta_G12'}.issubset(out):
  raise RuntimeError('Existing H5C9G material_generalization_points incompatible')
 out=out.copy()
 out['E1_MPa']=46500*(1+out.delta_E1);out['E2_MPa']=12500*(1+out.delta_E2);out['G12_MPa']=4750*(1+out.delta_G12)
 out['force_scale_N']=out.work_scale_combined;out['c_scale_mm']=1.0
 out['split']='DEV';out['experiment_type']='mixed'
 return cases_from(out,'G_dev')

def prior_params(fr):
 b=np.asarray(fr['anchor_force_Nmm'],float)
 K=np.asarray(fr['K_symmetric_SPD_Nmm'],float)
 if b.shape!=(2,) or K.shape!=(2,2) or not np.allclose(K,K.T,atol=1e-9):raise RuntimeError('Invalid prefit SPD anchor')
 if np.linalg.eigvalsh(K).min()<=0:raise RuntimeError('Non-SPD nominal anchor')
 p=np.zeros(20);p[:2]=b;p[8:11]=QREF*np.array([K[0,0],K[0,1],K[1,1]])
 return p

def fit_variant(data,prior,variant,lam):
 active={'Fixed SPD':[0,1,8,9,10], 'Material-offset SPD':list(range(11)), 'Material-conditioned SPD':list(range(20))}[variant]
 F=[];r=[]
 for d in data:
  A=matrix(d['m'],d['q']);sc=d['scale']
  F.extend((A[:,active]/sc[:,None]).tolist())
  r.extend(((d['y']-A@prior)/sc).tolist())
 F=np.array(F);r=np.array(r)
 # Predict changes, with interpretable parameter scales for ridge regularization.
 scales=np.array([.015,.008]+[.015,.008]*3+[1.5e-4,5e-5,5e-5]+[8e-5,3e-5,3e-5]*3)[active]
 Z=F*scales
 lhs=np.concatenate([Z,np.sqrt(lam)*np.eye(len(active))],axis=0)
 rhs=np.concatenate([r,np.zeros(len(active))])
 t=np.linalg.lstsq(lhs,rhs,rcond=None)[0]
 p=prior.copy();p[active]+=scales*t
 return p

def metric(cases,predictor):
 xx=[]
 for d in cases:xx.extend(((predictor(d)-d['y'])/d['scale']).tolist())
 return float(np.sqrt(np.mean(np.array(xx,float)**2)))

def load_all(root):
 pf=root/BASE/'h_factorial_plan01/H5C9H_plan.json';ph=root/BASE/'h_factorial_plan01/H5C9H_plan.sha256'
 hf=root/'H5C9H_exports/H5C9H_material_q_forces.csv';meta=root/'H5C9H_exports/H5C9H_export_summary.json'
 gp=root/BASE/'material_q_generalization01/H5C9G_material_generalization_points.csv'
 fr=root/BASE/'baseline_gate01/H5C9G_frozen_models.json'
 anchor=root/'B9_coupled_anchor/B9_65V_anchor.npz'
 for f in [pf,ph,hf,meta,gp,fr,anchor]:
  if not f.is_file():raise FileNotFoundError('Required source missing: '+str(f))
 if sha(pf)!=ph.read_text().strip():raise RuntimeError('H plan hash mismatch')
 plan=json.loads(pf.read_text());mm=json.loads(meta.read_text())
 if plan.get('stage')!='H5-C9H-A' or len(plan['cases'])!=24:raise RuntimeError('Wrong H plan')
 if plan['anchor_sha256']!=sha(anchor) or mm.get('anchor_sha256')!=sha(anchor):raise RuntimeError('65V anchor mismatch')
 if mm.get('plan_sha256')!=sha(pf) or mm.get('csv_sha256')!=sha(hf) or mm.get('case_count')!=24 or mm.get('rows')!=48:
  raise RuntimeError('H Windows export wrong checksum or dimensions')
 rows=pd.read_csv(hf);hcases=cases_from(rows,'H_new')
 ids={x['job']:x for x in plan['cases']}
 if {x['job'] for x in hcases}!=set(ids):raise RuntimeError('H cases not matching plan')
 for x in hcases:
  ref=ids[x['job']]
  if x['region']!=ref['region'] or x['split']!=ref['split'] or x['typ']!=ref['experiment_type']:
   raise RuntimeError('H split/provenance mismatch '+x['job'])
  if not np.allclose(x['q'],ref['normalized_shifts'],atol=1e-9) or not np.allclose(x['m'],[ref['material_delta_fraction'][k] for k in ['E1','E2','G12']],atol=1e-9):
   raise RuntimeError('H case input discrepancy '+x['job'])
 dev=dev_from_g(pd.read_csv(gp))
 fr_models=json.loads(fr.read_text())['models']
 if set(fr_models)!=set(PAIRS):raise RuntimeError('Frozen prefit regions mismatched')
 return dev,hcases,fr_models,plan

def train_compare(dev,hcases,fr):
 prediction={};selected={};reg_perf=[];point_rows=[];lambda_rows=[];stiff_rows=[]
 for reg in PAIRS:
  gdev=[d for d in dev if d['region']==reg];tr=[d for d in hcases if d['region']==reg and d['split']=='TRAIN']
  va=[d for d in hcases if d['region']==reg and d['split']=='VAL']
  te=[d for d in hcases if d['region']==reg and d['split']=='TEST']
  if len(gdev)!=12 or (len(tr),len(va),len(te))!=(6,3,3):raise RuntimeError('Expected 12 G development, 6 new TRAIN, 3 VAL, 3 TEST per region')
  prior=prior_params(fr[reg]);bias=np.array(fr[reg]['NO_anchor_bias_Nmm'],float)
  fitted={};val_errors={}
  for variant in MODELS[2:]:
   best=None
   for lam in LAMS:
    p=fit_variant(gdev+tr,prior,variant,lam)
    score=metric(va,lambda d:pred_energy(p,d['m'],d['q']))
    lambda_rows.append(dict(region=reg,variant=variant,lam=lam,val_RMS=score))
    if best is None or score<best[0]:best=(score,lam,p)
   score,lam,p=best;fitted[variant]=p;val_errors[variant]=score
  candidates={'Frozen anchor-bias NO':metric(va,lambda d:d['old']+bias)}
  candidates.update(val_errors)
  winner=min(candidates,key=candidates.get)
  selected[reg]={'winner':winner,'validation_RMS':candidates[winner], 'selected_without_H_test':True,
                 'best_hyperparameters':{v:next(x['lam'] for x in lambda_rows if x['region']==reg and x['variant']==v and x['val_RMS']==val_errors[v]) for v in fitted}}
  prediction[reg]={k:p.tolist() for k,p in fitted.items()}
  for phase,cases in [('G_DEV',gdev),('H_TRAIN',tr),('H_VAL',va),('H_TEST',te)]:
   for model in MODELS+['Validation selector']:
    def pred(d):
     if model=='Original NO':return d['old']
     if model=='Frozen anchor-bias NO':return d['old']+bias
     if model=='Validation selector':
      if winner=='Frozen anchor-bias NO':return d['old']+bias
      return pred_energy(fitted[winner],d['m'],d['q'])
     return pred_energy(fitted[model],d['m'],d['q'])
    reg_perf.append(dict(region=reg,phase=phase,model=model,scaled_RMS=metric(cases,pred),jobs=len(cases)))
   for d in cases:
    row={k:d[k] for k in ['job','region','split','typ']};row['phase']=phase;row.update(dm_E1=d['m'][0],dm_E2=d['m'][1],dm_G12=d['m'][2],dq_a=d['q'][0],dq_b=d['q'][1])
    for j,mode in enumerate(PAIRS[reg]):
     rec=dict(row,mode=mode,FEM_work_Nmm=d['y'][j],work_scale_Nmm=d['scale'][j])
     for model in MODELS:
      v=d['old']+bias if model=='Frozen anchor-bias NO' else d['old'] if model=='Original NO' else pred_energy(fitted[model],d['m'],d['q'])
      rec[model]=v[j];rec[model+'_abs_error']=abs((v[j]-d['y'][j])/d['scale'][j])
     ww=d['old']+bias if winner=='Frozen anchor-bias NO' else pred_energy(fitted[winner],d['m'],d['q'])
     rec['Validation selector']=ww[j]
     point_rows.append(rec)
  for m in [np.array([0.,0.,0.]),np.array([.05,0.,0.]),np.array([0.,-.05,0.]),np.array([0.,0.,-.05])]:
   for v,p in fitted.items():
    K=energy_params(p,m)[1];stiff_rows.append(dict(region=reg,model=v,dm_E1=m[0],dm_E2=m[1],dm_G12=m[2],
     lambda_min=float(np.linalg.eigvalsh(K).min()),symmetry_gap=float(np.linalg.norm(K-K.T))))
 return pd.DataFrame(reg_perf),pd.DataFrame(point_rows),pd.DataFrame(lambda_rows),pd.DataFrame(stiff_rows),prediction,selected

def plots(perf,points,stiff,selected,out):
 for phase in ['H_VAL','H_TEST']:
  fig,axes=plt.subplots(1,2,figsize=(14,5))
  for ax,reg in zip(axes,PAIRS):
   df=perf[(perf.region==reg)&(perf.phase==phase)].set_index('model')
   models=MODELS+['Validation selector']
   ax.bar(range(len(models)),[df.loc[z,'scaled_RMS'] for z in models]);ax.set_xticks(range(len(models)),['Original','Bias NO','Fixed SPD','Mat-offset','Mat-K SPD','Val selector'],rotation=35,ha='right')
   ax.set(title=reg,ylabel='Normalized force RMS (lower better)');ax.grid(axis='y',alpha=.2)
  fig.suptitle('H5-C9H '+phase+' — explicit baselines');fig.tight_layout();fig.savefig(out/('H5C9H_01_'+phase+'_model_RMS.png'),dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(13,5))
 for ax,reg in zip(axs,PAIRS):
  d=points[(points.region==reg)&(points.phase=='H_TEST')]
  for model in ['Frozen anchor-bias NO','Material-offset SPD','Material-conditioned SPD']:
   ax.scatter(d['FEM_work_Nmm'],d[model],label=model,alpha=.8)
  z=np.r_[d.FEM_work_Nmm.to_numpy(),d[['Frozen anchor-bias NO','Material-offset SPD','Material-conditioned SPD']].to_numpy().ravel()]
  ax.plot([z.min(),z.max()],[z.min(),z.max()],'k--',lw=.7)
  ax.set(xlabel='FEM work-force (N mm)',ylabel='Predicted work-force (N mm)',title=reg+' independent H TEST')
 axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'H5C9H_02_test_force_scatter.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(13,5))
 for ax,reg in zip(axs,PAIRS):
  d=points[(points.region==reg)&(points.phase=='H_TEST')]
  types=['material_only','q_only','mixed']
  xx=np.arange(3);w=.25
  for j,model in enumerate(['Frozen anchor-bias NO','Material-offset SPD','Material-conditioned SPD']):
   vals=[float(np.sqrt(np.mean(d[d.typ==typ][model+'_abs_error'].to_numpy()**2))) for typ in types]
   ax.bar(xx+(j-1)*w,vals,w,label=model)
  ax.set_xticks(xx,types);ax.set(ylabel='Normalized force RMS (one held-out case/type)',title=reg)
 axs[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'H5C9H_03_test_by_factor.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,5))
 for reg in PAIRS:
  d=stiff[(stiff.region==reg)&(stiff.model=='Material-conditioned SPD')]
  ax.plot(range(len(d)),d.lambda_min,marker='o',label=reg)
 ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(4),['Nominal','E1 +5%','E2 -5%','G12 -5%'])
 ax.set(ylabel='Smallest energy Hessian eigenvalue (N mm)',title='SPD projection check — material-conditioned local interface')
 ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'H5C9H_04_energy_stiffness.png',dpi=180);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(13,5))
 for ax,reg in zip(axs,PAIRS):
  d=points[(points.region==reg)&(points.phase=='H_TEST')]
  for name in ['Frozen anchor-bias NO','Material-conditioned SPD']:
   ax.scatter(d.dm_E1+d.dm_E2+d.dm_G12,d[name+'_abs_error'],label=name)
  ax.set(xlabel='Sum of material perturbations (diagnostic only)',ylabel='Per-mode scaled absolute error',title=reg)
 axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'H5C9H_05_test_error_vs_material.png',dpi=180);plt.close(fig)

def selftest():
 p=np.zeros(20);p[:2]=[-.2,-.03];p[8:11]=QREF*np.array([.008,.0002,.002])
 m=np.array([.05,-.02,.03]);q=np.array([.02,-.05]);b,K=energy_params(p,m)
 h=1e-6;der=np.array([(scalar_energy(p,m,q+np.eye(2)[i]*h)-scalar_energy(p,m,q-np.eye(2)[i]*h))/(2*h) for i in range(2)])
 assert np.allclose(der,pred_energy(p,m,q),atol=1e-10)
 assert np.allclose(K,K.T) and np.linalg.eigvalsh(K).min()>0
 assert np.allclose(matrix(m,q)@p,b+K@q,atol=1e-10)
 print('SELFTEST PASS: exact energy-force derivative, symmetric SPD tangent, valid feature matrix')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=['selftest','check','run']);ap.add_argument('--project',default='.')
 a=ap.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).resolve();dev,h,fr,plan=load_all(root)
 if a.stage=='check':
  print('CHECK PASS: validated transferred case layout/checksums, 24 H cases and 24 existing G development cases; no fit or TEST evaluation performed')
  return
 perf,points,lam,stiff,fit,selector=train_compare(dev,h,fr)
 print('CHECK PASS: 24 H cases, 24 prior G cases (development), H-TEST not fitted or used for validation')
 print(perf[perf.phase=='H_TEST'][['region','model','scaled_RMS']].to_string(index=False))
 out=root/OUT
 if out.exists() and any(out.iterdir()):raise RuntimeError('Protected previous H5-C9H output: '+str(out))
 out.mkdir(parents=True,exist_ok=True)
 perf.to_csv(out/'H5C9H_performance.csv',index=False)
 points.to_csv(out/'H5C9H_predictions.csv',index=False)
 lam.to_csv(out/'H5C9H_validation_hyperparameters.csv',index=False)
 stiff.to_csv(out/'H5C9H_stiffness_checks.csv',index=False)
 (out/'H5C9H_models_and_selector.json').write_text(json.dumps({'stage':'H5-C9H-C','candidate_parameters':fit,'validation_only_selection':selector,
   'limitations':'Local 2-mode surrogate, eigenvalue-clipped energy, not neural architecture or 7-region converged coupling. G development cases previously inspected. H test cases untouched until reporting.'},indent=2)+'\n')
 plots(perf,points,stiff,selector,out)
 (out/'H5C9H_summary.json').write_text(json.dumps({'stage':'H5-C9H-C','case_count_H':len(h),'G_development_cases':len(dev),
  'H_TEST':perf[perf.phase=='H_TEST'].to_dict(orient='records'),'selector':selector,'plots':6,
  'notes':['Material-only and q-only are separated in prospective H test','H TEST one case per type per region: exploratory sample size','Projection enforces SPD local tangent but cannot ensure accurate force/coupling','No full 26d coupled solve or unseen damage inverse']},indent=2)+'\n')
 print('SAVED:',out)
if __name__=='__main__':main()
