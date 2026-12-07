#!/usr/bin/env python3
"""Exploratory M2 length sweep, reusing the unchanged E2 solver."""
import argparse,importlib.util,json,zipfile
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_04C9E2_energy_audit as e
ELLS=(.001,.0025,.005,.01,.025,.05,.1,.25)
def main():
 p=argparse.ArgumentParser();p.add_argument('--e2',type=Path);p.add_argument('--audit',type=Path);p.add_argument('--kernel',type=Path,default=Path(__file__).with_name('PF_CZM_04B_surface.py'));p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','smoke','pilot','standard'],default='pilot');a=p.parse_args()
 source=None;work=[]
 if a.study!='smoke':
  if not a.e2 or not a.audit:p.error('--e2 and --audit required')
  doc=json.loads((a.e2/'E2_summary.json').read_text())
  if doc['study']!='standard' or doc['case_count']!=25 or not all(doc[k] for k in ['case_numerical_pass','point_checks_pass','tangent_checks_pass']):raise ValueError('E2 standard must have passed')
  if e.sha(Path(e.__file__))!=doc['script_sha256'] or e.sha(a.kernel)!=doc['kernel_sha256']:raise ValueError('E2 or 04B kernel hash mismatch')
  spec=importlib.util.spec_from_file_location('kernel04b',a.kernel);k=importlib.util.module_from_spec(spec);spec.loader.exec_module(k)
  m0,t0,de0,_,_,source=k.source(a.audit)
  if source['sha256']!=doc['source']['sha256']:raise ValueError('04A input hash mismatch')
  print('E2 standard and solver/source hashes PASS',flush=True)
 if a.out.exists() and any(a.out.iterdir()):raise RuntimeError('Protected nonempty output: '+str(a.out))
 a.out.mkdir(parents=True,exist_ok=True);(a.out/'plots').mkdir();(a.out/'cases').mkdir()
 lengths=[]
 for ell in ELLS:
  for beta in (0.,.5,1.):
   y,G,c=e.cal(beta)
   for D in (0.,.1,.35,.5,.8,.95):
    rp=2*y*c/(1-c*D)**3;lengths.append(dict(ell_mm=ell,beta=beta,D=D,effective_length_mm=float(ell*np.sqrt(2*e.GR/rp))))
 e.writecsv(a.out/'effective_lengths.csv',lengths)
 if a.study=='check':print('CHECK PASS');return
 grids={'smoke':[(12,4),(24,8)],'pilot':[(48,16),(96,32)],'standard':[(48,16),(96,32),(144,48)]}[a.study]
 for nx,nz in grids:
  m=e.mesh(nx,nz);t,de=e.manufactured(m,49 if a.study=='smoke' else 109);work.append(('SYN',m,t,de))
 if source:
  for nx,nz in ([(144,16)] if a.study=='pilot' else [(144,16),(288,16),(288,32)]):
   _,de=k.resample(m0,de0,nx,nz);work.append(('FE',e.mesh(nx,nz),t0,de))
 ells=(.005,.05) if a.study=='smoke' else ELLS
 rows=[];maps={};comparisons=[];repro=[]
 for kind,m,t,de in work:
  key=(kind,m['nx'],m['nz']);maps[key]={};base=None
  for model,ell in [('M0',0.),('M1',1.)]+[('M2',v) for v in ells]:
   name=f'{kind}_{model}_ELL{ell:.4f}_X{m["nx"]}_Z{m["nz"]}';r=e.solve(m,t,de,model,ell);s=e.summary(name,kind,model,ell,m,r)
   if model=='M0':base=r['D'].copy()
   s['rmse_vs_M0']=e.rmse(r['D'],base);s['peak_suppression_pct']=float(100*(1-r['D'].max()/max(base.max(),1e-30)))
   ll=[v['effective_length_mm'] for v in lengths if v['ell_mm']==ell and v['D']<=.5] if model=='M2' else [];h=max(24/m['nx'],8/m['nz']);s['h_max_mm']=h;s['min_L_over_h_D_le_05']=min(ll)/h if ll else None;s['max_L_over_h_D_le_05']=max(ll)/h if ll else None
   rows.append(s);maps[key][(model,ell)]=(m,r['D'][-1].copy(),r['D'].max(axis=1),r['diss'].copy(),t)
   np.savez_compressed(a.out/'cases'/(name+'.npz'),**r,xy=m['xy'],ell=ell)
   if source and (model=='M0' or (model=='M1' and ell==1.) or (model=='M2' and ell==.25)):
    prior=a.e2/'cases'/f'{kind}_{model}_ELL{round(ell*100):03d}_X{m["nx"]}_Z{m["nz"]}.npz'
    if prior.is_file():
     with np.load(prior,allow_pickle=False) as z:err=float(np.max(abs(z['D']-r['D'])))
     repro.append(dict(case=name,max_abs_D=err,passed=err<2e-5))
   print(name,'Dmax',round(s['max_D'],6),'PASS',s['numerical_pass'],flush=True);e.writecsv(a.out/'cases.csv',rows)
 for kind in sorted({k[0] for k in maps}):
  keys=sorted([k for k in maps if k[0]==kind],key=lambda k:k[1]*k[2]);fine=keys[-1]
  for coarse in keys[:-1]:
   for (model,ell),(m,D,_,_,_) in maps[coarse].items():
    mf,Df,*_=maps[fine][(model,ell)];xy=mf['xy'][:,::-1].copy();xy[:,0]=np.clip(xy[:,0],m['z'][0],m['z'][-1]);xy[:,1]=np.clip(xy[:,1],m['x'][0],m['x'][-1]);cmp=RegularGridInterpolator((m['z'],m['x']),D.reshape(m['nz'],m['nx']))(xy)
    comparisons.append(dict(kind=kind,model=model,ell_mm=ell,coarse=f'{coarse[1]}x{coarse[2]}',fine=f'{fine[1]}x{fine[2]}',final_D_rmse=e.rmse(cmp,Df),peak_final_D_difference=float(abs(D.max()-Df.max()))))
  fig,ax=plt.subplots(2,2,figsize=(11,8))
  for key in keys:
   rr=[r for r in rows if (r['kind'],r['nx'],r['nz'])==key and r['model']=='M2'];x=[r['ell_mm'] for r in rr]
   for aa,field in zip(ax.flat,['max_D','final_diss_Nmm','final_area_D_gt_01_mm2','peak_regularization_to_drive']):aa.semilogx(x,[r[field] for r in rr],'o-',label=f'{key[1]}x{key[2]}');aa.set(xlabel='Nominal ell (mm)',ylabel=field);aa.grid(alpha=.2);aa.legend()
  fig.tight_layout();fig.savefig(a.out/'plots'/f'{kind}_sweep.png',dpi=160);plt.close(fig)
  data=maps[fine];selected=list(data);fig,ax=plt.subplots(2,5,figsize=(15,6));vmax=max(data[k][1].max() for k in selected)
  for aa,key in zip(ax.flat,selected):
   m,D,*_=data[key];im=aa.imshow(D.reshape(m['nz'],m['nx']),extent=[0,24,0,8],origin='lower',aspect='auto',vmin=0,vmax=max(vmax,1e-9));aa.set(title=f'{key[0]} ell={key[1]:g}',xlabel='x (mm)',ylabel='z (mm)')
  for aa in list(ax.flat)[len(selected):]:aa.axis('off')
  fig.colorbar(im,ax=list(ax.flat),label='Final D',shrink=.75);fig.savefig(a.out/'plots'/f'{kind}_maps.png',dpi=160,bbox_inches='tight');plt.close(fig)
  fig,ax=plt.subplots(1,2,figsize=(11,4))
  for key,(m,D,peak,diss,t) in data.items():
   for aa,v in zip(ax,[peak,diss]):aa.plot(t*1000,v,label=f'{key[0]} {key[1]:g}')
  for aa,y in zip(ax,['Peak damage','Dissipation (N mm)']):aa.set(xlabel='Time (ms)',ylabel=y);aa.legend(fontsize=7);aa.grid(alpha=.2)
  fig.tight_layout();fig.savefig(a.out/'plots'/f'{kind}_histories.png',dpi=160);plt.close(fig)
 e.writecsv(a.out/'grid_comparison.csv',comparisons);e.writecsv(a.out/'E2_reproduction.csv',repro)
 passed=all(r['numerical_pass'] for r in rows) and all(r['passed'] for r in repro) and (not source or len(repro)>0)
 e.dump(a.out/'E3A_summary.json',dict(stage='04C9E3A',study=a.study,case_count=len(rows),numerical_pass=passed,source=source,ell_values=list(ells),E2_reproduction_count=len(repro),E2_reproduction_pass=all(r['passed'] for r in repro) if repro else None,physical_validation=False,model_selected=False,scope='Prescribed histories, not coupled fracture. Linearized L/h is diagnostic, not process-zone validation. No automatic calibration.'))
 tmp=a.out/'final_fields.npz';np.savez_compressed(tmp,**{f'{k[0]}_{k[1]}_{k[2]}_{model}_{ell:g}':D for k,group in maps.items() for (model,ell),(m,D,*_) in group.items()})
 with zipfile.ZipFile(a.out/'PF_CZM_04C9E3A_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in sorted(a.out.rglob('*')):
   if f.is_file() and (f.suffix in ('.csv','.json','.png') or f==tmp):z.write(f,f.relative_to(a.out))
 if not passed:raise RuntimeError('Numerical gate failed; inspect archived outputs')
if __name__=='__main__':main()
