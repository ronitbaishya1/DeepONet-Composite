#!/usr/bin/env python3
"""H5-C9D C: four models vs preserved C9 FEM 2x2 interface tangents.
Original 65V, original H5A Galerkin, frozen C4 face blend, Abaqus reference.
No training, FEM runs, new interpolation, full Jacobian, or solver deployment.
Six automatic plots; read-only sources and protected new report directory.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
RESULT=BASE/'model_structure01'
PAIR={'inner_left':(5,6,'left_inner'),'inner_right':(14,15,'center_right')}
FACES={'inner_left':('left_inner','center_left'),'inner_right':('center_right','right_inner')}
FACES_ALL=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNT=(4,4,5,5,4,4)
MODS=('FEM','Original NO','B5+Galerkin','Frozen blend')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_json(p):return json.loads(Path(p).read_text())
def rms(a):
 a=np.asarray(a,float)
 if not a.size or not np.isfinite(a).all():raise ValueError('No finite numbers for RMS')
 return float(np.sqrt(np.mean(np.square(a))))
def require(p,n):
 if not p.is_file():raise FileNotFoundError('Missing '+n+': '+str(p))
 return p

def load(root):
 c9plan=require(root/BASE/'reciprocity_pilot01/H5C9_plan.json','H5C9 original plan')
 planhash=require(c9plan.parent/'H5C9_plan.sha256','H5C9 plan checksum')
 if sha(c9plan)!=planhash.read_text().strip():raise RuntimeError('H5C9 plan changed')
 plan=read_json(c9plan)
 anchor=require(root/'B9_coupled_anchor/B9_65V_anchor.npz','Mac original anchor')
 if sha(anchor)!=plan['anchor_sha256']:raise RuntimeError('Original 65V anchor checksum differs from C9')
 with np.load(anchor,allow_pickle=False) as z:
  cscale=np.asarray(z['c_scale'],float).ravel();fs=np.asarray(z['force_scale'],float).ravel()
 if cscale.shape!=(26,) or fs.shape!=(26,) or min(cscale)<=0 or min(fs)<=0:raise RuntimeError('Invalid 65V scales')
 c4candidates=[root/'H5C9_source_C4/H5C4_component_derivatives.csv',root/'H5C5_source_C4/H5C4_component_derivatives.csv']
 c4path=next((x for x in c4candidates if x.is_file() and sha(x)==plan['c4_source_sha256']),None)
 if c4path is None:raise RuntimeError('Original C4 CSV missing/modified; copy from preserved C9 package or C5 source')
 c4=pd.read_csv(c4path)
 if len(c4)!=18 or set(c4.input_q_index_0based)!={6,15}:raise RuntimeError('Unexpected C4 mode sample')
 src=root/'H5C9_exports';pF=require(src/'H5C9_Abaqus_reciprocity_forces.csv','C9 FEM output')
 femmeta=read_json(require(src/'H5C9_windows_summary.json','C9 FEM summary'))
 if sha(pF)!=femmeta['csv_sha256'] or femmeta['anchor_sha256']!=plan['anchor_sha256'] or femmeta['n_rows']!=36:
  raise RuntimeError('C9 FEM export source integrity fails')
 pOld=root/'H5C9D_original_NO_export/H5C9D_original_NO_force_points.csv'
 oldm=read_json(require(root/'H5C9D_original_NO_export/H5C9D_original_NO_summary.json','C9D A Windows meta'))
 if sha(require(pOld,'C9D A original NO'))!=oldm['csv_sha256'] or oldm['anchor_sha256']!=plan['anchor_sha256'] or oldm['n_force_points']!=36:
  raise RuntimeError('C9D A original NO provenance fails')
 pGal=root/BASE/'galerkin_model01/H5C9D_galerkin_force_points.csv'
 galm=read_json(require(pGal.parent/'H5C9D_galerkin_summary.json','C9D B Galerkin meta'))
 if sha(require(pGal,'C9D B Galerkin'))!=galm['csv_sha256'] or galm['anchor_sha256']!=plan['anchor_sha256'] or not galm['old_H5A_6mode_Galerkin_replay']:
  raise RuntimeError('C9D B Galerkin provenance fails')
 weights_path=root/'H5C5_plan/H5C5_frozen_C4_weights.csv'
 weights=pd.read_csv(require(weights_path,'H5-C5 frozen, C4-only alphas'))
 c5plan=read_json(require(root/'H5C5_plan/H5C5_plan.json','Original C5 plan'))
 if sha(weights_path)!=c5plan['weights_csv_sha256'] or c5plan['anchor_sha256']!=plan['anchor_sha256']:
  raise RuntimeError('C5 weights were modified or used different anchor')
 if set(weights.face)!={face for faces in FACES.values() for face in faces} or len(weights)!=4 or not weights.alpha.between(0,1).all():
  raise RuntimeError('Expected four fixed C4 alpha weights')
 c9comp=pd.read_csv(require(root/BASE/'reciprocity_results01/H5C9C_2x2_components.csv','Previous C9C FEM matrices'))
 if len(c9comp)!=8:raise RuntimeError('Previous C9C matrix component count must be 8')
 p=[pd.read_csv(x) for x in (pF,pOld,pGal)]
 if any(len(df)!=36 for df in p):raise RuntimeError('Expected 36 rows each of FEM/old/Galerkin')
 if set(x['job'] for x in plan['cases'])!=set(p[0].job):raise RuntimeError('FEM job set differs from original plan')
 return dict(plan=plan,cscale=cscale,force_scale=fs,c4=c4,fem=p[0],old=p[1],gal=p[2],weights=weights,c9comp=c9comp,
  source_hashes={'C9_plan':sha(c9plan),'C9_FEM':sha(pF),'C9D_old':sha(pOld),'C9D_Galerkin':sha(pGal),
                'C4':sha(c4path),'alphas':sha(weights_path)})

def joined_forces(d):
 keys=['job','face','output_q_index_0based']
 fem=d['fem'];old=d['old'];gal=d['gal']
 for label,df in [('FEM',fem),('old',old),('Galerkin',gal)]:
  if df[keys].duplicated().any():raise RuntimeError('Duplicate job/face/output in '+label)
 r=fem.merge(old[keys+['old_NO_g_N']],on=keys,how='inner',validate='one_to_one').merge(
      gal[keys+['trained_Galerkin_g_N']],on=keys,how='inner',validate='one_to_one').merge(
      d['weights'][['face','alpha']],on='face',how='inner',validate='many_to_one')
 if len(r)!=36:raise RuntimeError('Missing FEM/NO/Galerkin forces; expected 36 joined rows')
 for c in d['plan']['cases']:
  v=r[r.job==c['job']]
  if len(v)!=9 or v.region.nunique()!=1 or str(v.region.iloc[0])!=c['region']:
   raise RuntimeError('Nine per job expected '+c['job'])
  if not set(v.face).issubset(set(FACES[c['region']])):raise RuntimeError('Unexpected output faces')
  if any(int(x)!=int(c['input_q_index_0based']) for x in v.input_q_index_0based):raise RuntimeError('Wrong q index on '+c['job'])
  if not np.allclose(v.signed_normalized_shift,c['signed_normalized_shift'],rtol=0,atol=1e-12):
   raise RuntimeError('Wrong central difference q shift '+c['job'])
  if not (len(set(v.fd_sign))==1 and int(v.fd_sign.iloc[0])==int(c['sign'])):
   raise RuntimeError('Wrong plus/minus designation '+c['job'])
 r['force_scale_N']=d['force_scale'][r.output_q_index_0based.to_numpy(int)]
 r['frozen_blend_g_N']=r.old_NO_g_N + r.alpha*(r.trained_Galerkin_g_N-r.old_NO_g_N)
 for name,key in [('old','old_NO_g_N'),('trained','trained_Galerkin_g_N'),('blend','frozen_blend_g_N')]:
  r[name+'_normalized_force_error']=(r[key]-r.Abaqus_g_N)/r.force_scale_N
 return r

def build_tangents(d,r):
 rows=[]
 for reg,(qnew,qold,_) in PAIR.items():
  for face in FACES[reg]:
   minus=r[(r.region==reg)&(r.face==face)&(r.fd_sign==-1)].set_index('output_q_index_0based')
   plus=r[(r.region==reg)&(r.face==face)&(r.fd_sign==1)].set_index('output_q_index_0based')
   if len(minus)!=len(plus) or set(minus.index)!=set(plus.index):raise RuntimeError('q+/- not matched '+face)
   for idx in sorted(minus.index):
    m=minus.loc[idx];p=plus.loc[idx]
    if abs(float(p.signed_normalized_shift-m.signed_normalized_shift)-.02)>1e-9:
     raise RuntimeError('Wrong finite difference interval')
    v={'region':reg,'face':face,'row_q':int(idx),'col_q':qnew,'force_scale_N':float(m.force_scale_N)}
    for n,col in [('FEM','Abaqus_g_N'),('old','old_NO_g_N'),('trained','trained_Galerkin_g_N'),('blend','frozen_blend_g_N')]:
     v[n+'_dg_dq_N_per_q']=(float(p[col])-float(m[col]))/.02
    rows.append(v)
 # Existing q6/q15 baseline (same 65V anchor); NOT an additional new FEM test.
 for x in d['c4'].itertuples():
  qi=int(x.input_q_index_0based)
  reg='inner_left' if qi==6 else 'inner_right'
  rows.append({'region':reg,'face':str(x.face),'row_q':int(x.output_q_index_0based),'col_q':qi,
   'force_scale_N':float(x.force_scale_N),'FEM_dg_dq_N_per_q':float(x.Abaqus_dg_dq_N_per_q),
   'old_dg_dq_N_per_q':float(x.old_NO_dg_dq_N_per_q),
   'trained_dg_dq_N_per_q':float(x.trained_B5_Galerkin_dg_dq_N_per_q)})
 tang=pd.DataFrame(rows)
 if len(tang)!=36 or tang[['col_q','row_q']].duplicated().any():raise RuntimeError('Expected 36 unique derivative components')
 amap={str(row.face):float(row.alpha) for row in d['weights'].itertuples()}
 tang['blend_dg_dq_N_per_q']=tang.old_dg_dq_N_per_q + tang.face.map(amap)*(tang.trained_dg_dq_N_per_q-tang.old_dg_dq_N_per_q)
 for n in ('old','trained','blend'):
  tang[n+'_normalized_tangent_error']=(tang[n+'_dg_dq_N_per_q']-tang.FEM_dg_dq_N_per_q)/tang.force_scale_N
 if not np.allclose(tang['force_scale_N'],d['force_scale'][tang.row_q.to_numpy(int)],rtol=0,atol=1e-7):
  raise RuntimeError('Different row-based 65V force normalization C4 and current anchor')
 return tang

def matrices(d,tang):
 rows=[];matrix={};component=[]
 original=d['c9comp'].set_index(['region','row_q','col_q'])
 for reg,(a,b,face) in PAIR.items():
  block=tang[(tang.region==reg)&(tang.face==face)&(tang.row_q.isin((a,b)))].set_index(['row_q','col_q'])
  expected={(a,a),(a,b),(b,a),(b,b)}
  if len(block)!=4 or set(block.index)!=expected:raise RuntimeError('Incomplete 2x2 '+reg)
  matrix[reg]={}
  for label,key in [('FEM','FEM'),('Original NO','old'),('B5+Galerkin','trained'),('Frozen blend','blend')]:
   J=np.array([[float(block.loc[(i,j),key+'_dg_dq_N_per_q']) for j in (a,b)] for i in (a,b)])
   K=d['cscale'][np.array([a,b]),None]*J
   sym=.5*(K+K.T)
   eig=np.linalg.eigvalsh(sym)
   asym=float(np.linalg.norm(K-K.T,'fro')/max(np.linalg.norm(sym,'fro'),1e-14))
   matrix[reg][label]=K
   r={'region':reg,'face':face,'model':label,
      'symmetry_error_pct':100*asym,
      'lambda_min_Nmm':float(eig[0]),'lambda_max_Nmm':float(eig[-1]),
      'positive_definite_local_2x2':bool(eig[0]>0),
      'cross_K_ab_Nmm':float(K[0,1]),'cross_K_ba_Nmm':float(K[1,0]),
      'cross_mismatch_abs_Nmm':float(abs(K[0,1]-K[1,0])),
      'K_relative_FEM_error_pct':None}
   if label!='FEM':
    r['K_relative_FEM_error_pct']=100*float(np.linalg.norm(K-matrix[reg]['FEM'],'fro')/max(np.linalg.norm(matrix[reg]['FEM'],'fro'),1e-14))
   rows.append(r)
   for i,qi in enumerate((a,b)):
    for j,qj in enumerate((a,b)):
     component.append({'region':reg,'model':label,'row_q':qi,'col_q':qj,
          'K_energy_Nmm':float(K[i,j])})
  for i in (a,b):
   for j in (a,b):
    known=float(original.loc[(reg,i,j)].K_energy_Nmm)
    actual=float(matrix[reg]['FEM'][[a,b].index(i),[a,b].index(j)])
    if abs(known-actual)>max(1e-9,1e-7*abs(known)):
     raise RuntimeError('C9D FEM matrix does NOT reproduce C9C verified result '+reg+str((i,j)))
 return pd.DataFrame(rows),pd.DataFrame(component),matrix

def metrics(tang,force):
 records=[]
 for reg in PAIR:
  tr=tang[tang.region==reg];fo=force[force.region==reg]
  for name,key in [('Original NO','old'),('B5+Galerkin','trained'),('Frozen blend','blend')]:
   records.append({'region':reg,'model':name,'tangent_scaled_RMS':rms(tr[key+'_normalized_tangent_error']),
                   'new_C9_force_scaled_RMS':rms(fo[key+'_normalized_force_error'])})
 return pd.DataFrame(records)

def plots(tang,force,met,blocks,mats,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 labels=['FEM','Original NO','B5+Galerkin','Frozen blend']
 # Side-by-side mode-specific matrix views; scale per region so patterns comparable.
 fig,axes=plt.subplots(2,4,figsize=(17,7.5))
 for ri,region in enumerate(PAIR):
  a,b,_=PAIR[region];mx=mats[region];scale=max(abs(x).max() for x in mx.values())
  for col,name in enumerate(labels):
   ax=axes[ri,col];im=ax.imshow(mx[name],cmap='coolwarm',vmin=-scale,vmax=scale)
   ax.set_xticks([0,1],[str(a),str(b)]);ax.set_yticks([0,1],[str(a),str(b)])
   ax.set_title(region+' | '+name,fontsize=10)
   for i in range(2):
    for j in range(2):ax.text(j,i,'%.2g'%mx[name][i,j],ha='center',va='center',fontsize=9,
                              bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
   if col==0:ax.set_ylabel('output q')
   ax.set_xlabel('input q')
 fig.suptitle('Energy-conjugate 2x2 tangents (N mm); same scale within each region')
 fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(out/'H5C9D_01_model_tangent_matrices.png',dpi=190);plt.close(fig)
 # Frobenius symmetry and error vs FEM are DIFFERENT metrics.
 x=np.arange(2);width=.2
 for key,ylabel,title,filename in [
  ('symmetry_error_pct','Reciprocity gap (%)','Local 2x2 reciprocity (lower better)','H5C9D_02_symmetry_errors.png'),
  ('K_relative_FEM_error_pct','Relative matrix error (%)','2x2 stiffness accuracy vs Abaqus (lower better)','H5C9D_03_stiffness_accuracy.png')]:
  fig,ax=plt.subplots(figsize=(10,5))
  names=labels if key=='symmetry_error_pct' else labels[1:]
  for k,name in enumerate(names):
   v=[float(blocks[(blocks.region==reg)&(blocks.model==name)][key].iloc[0]) for reg in PAIR]
   ax.bar(x+(k-(len(names)-1)/2)*width,v,width,label=name)
  ax.set_xticks(x,list(PAIR));ax.set_ylabel(ylabel);ax.set_title(title);ax.legend();ax.grid(axis='y',alpha=.2)
  fig.tight_layout();fig.savefig(out/filename,dpi=190);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,5));w=.2
 for k,name in enumerate(labels):
  v=[float(blocks[(blocks.region==reg)&(blocks.model==name)]['lambda_min_Nmm'].iloc[0]) for reg in PAIR]
  ax.bar(x+(k-1.5)*w,v,w,label=name)
 ax.axhline(0,c='k',lw=1);ax.set_xticks(x,list(PAIR));ax.set_ylabel('Smallest symmetric-part eigenvalue (N mm)')
 ax.set_title('Local positive-definiteness (2x2 only)');ax.legend();ax.grid(axis='y',alpha=.2)
 fig.tight_layout();fig.savefig(out/'H5C9D_04_minimum_eigenvalues.png',dpi=190);plt.close(fig)
 for val,y,title,filename in [
  ('tangent_scaled_RMS','Normalized tangent RMS','36 measured tangent entries: C4 + C9','H5C9D_05_tangent_errors.png'),
  ('new_C9_force_scaled_RMS','Normalized force RMS','36 new C9 force entries','H5C9D_06_force_errors.png')]:
  fig,ax=plt.subplots(figsize=(10,5));w=.26
  for k,name in enumerate(labels[1:]):
   arr=[float(met[(met.region==reg)&(met.model==name)][val].iloc[0]) for reg in PAIR]
   ax.bar(x+(k-1)*w,arr,w,label=name)
  ax.set_xticks(x,list(PAIR));ax.set(ylabel=y,title=title);ax.legend();ax.grid(axis='y',alpha=.2)
  fig.tight_layout();fig.savefig(out/filename,dpi=190);plt.close(fig)

def selftest():
 # Work-consistent scaling and strictly simple toy tangent.
 qsc=np.array([.2,.4]);J=np.array([[8.,4.],[2.,5.]])
 K=qsc[:,None]*J;assert np.allclose(K,K.T)
 sym=(K+K.T)/2;assert np.linalg.eigvalsh(sym).min()>0
 assert np.isclose(rms([3,4]),np.sqrt(12.5))
 print('H5-C9D C SELFTEST PASS: q scaling, local reciprocity, RMS')

def run(root,stage):
 d=load(root)
 print('H5-C9D C SOURCE CHECK PASS: same 65V anchor and C9C FEM matrices, frozen C4 weights')
 if stage=='check':return
 f=joined_forces(d);t=build_tangents(d,f);b,components,M=matrices(d,t);m=metrics(t,f)
 out=root/RESULT
 if out.exists():raise RuntimeError('Protected output folder exists: '+str(out))
 out.mkdir(parents=True)
 f.to_csv(out/'H5C9D_force_point_comparison.csv',index=False)
 t.to_csv(out/'H5C9D_full_measured_tangent_columns.csv',index=False)
 b.to_csv(out/'H5C9D_model_reciprocity.csv',index=False)
 m.to_csv(out/'H5C9D_error_metrics.csv',index=False)
 components.to_csv(out/'H5C9D_2x2_matrices.csv',index=False)
 plots(t,f,m,b,M,out)
 report={'stage':'H5-C9D','tested_FEM_blocks':2,'measured_tangent_entries':len(t),
    'fresh_C9_force_points':len(f),'models':list(MODS),
    'structure':b.to_dict(orient='records'),'errors':m.to_dict(orient='records'),
    'C9C_FEM_matrix_reproduction':True,'blend_C4_weights_locked':True,
    'no_new_FEM':True,'no_model_training':True,'no_full_26x26':True,'no_coupled_solver_deployment':True,
    'limits':'Only q5/q6 and q14/q15 subblocks and fixed 65V middle material. No new independent material generalization.'}
 (out/'H5C9D_summary.json').write_text(json.dumps(report,indent=2)+'\n')
 print('H5-C9D COMPLETE:',out)
 print(b[['region','model','symmetry_error_pct','lambda_min_Nmm','K_relative_FEM_error_pct']].to_string(index=False))

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','check','run'))
 p.add_argument('--project',default=str(ROOT));x=p.parse_args()
 if x.stage=='selftest':return selftest()
 run(Path(x.project).expanduser().resolve(),x.stage)
if __name__=='__main__':main()
