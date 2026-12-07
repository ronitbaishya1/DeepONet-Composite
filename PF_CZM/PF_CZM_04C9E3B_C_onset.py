#!/usr/bin/env python3
"""Separate common physical loading from onset-normalized loading, numerical fixtures only.
Reuse unchanged E3BB solver; separate numerical gate and damage activation. No length calibration.
"""
import argparse,json,zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_04C9E3B_B_matched_fracture as F
from PF_CZM_04C10A0B_dataset_lock import fresh,dump,require,zipreport

def main():
 p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],default='pilot');p.add_argument('--steps',type=int);p.add_argument('--factor',type=float,default=1.12);a=p.parse_args();old=json.loads((a.previous/'E3BB_summary.json').read_text());require(old['completed_cases']==old['expected_cases'] and not old['failed_cases'],'Incomplete E3BB execution');require(a.factor>1 and a.factor<=1.5,'Factor range (1,1.5]');fresh(a.out);(a.out/'plots').mkdir();(a.out/'cases').mkdir();hs=[.25,.125,.0625] if a.study!='standard' else [.25,.125,.0625,.03125];modes=['DCB','ENF','MIX'];meshes={h:F.mesh(h) for h in hs};screens={};sr=[]
 for h,m in meshes.items():
  for mode in modes:
   onset,beta,x=F.screen(m,mode);screens[h,mode]=onset;sr.append(dict(h_tip_mm=h,mode=mode,onset_mm=onset,beta_at_hotspot=beta,x_hotspot_mm=x))
 F.table(a.out/'elastic_screen.csv',sr);fig,ax=plt.subplots(figsize=(7,4));
 for mode in modes:ax.plot(hs,[screens[h,mode] for h in hs],'o-',label=mode)
 ax.set(xlabel='Crack-tip spacing (mm)',ylabel='Elastic onset amplitude (mm)',xscale='log');ax.invert_xaxis();ax.legend();fig.tight_layout();fig.savefig(a.out/'plots'/'01_onset.png',dpi=160);plt.close(fig)
 if a.study=='check':dump(a.out/'E3BC_summary.json',dict(study='check',screens=len(sr),physical_validation=False));zipreport(a.out,'PF_CZM_04C9E3B_C_results.zip');return
 steps=a.steps or (100 if a.study=='pilot' else 200);require(steps>0,'steps');models=[('M0',0.),('M1',1.)]+[('M2',v) for v in ((.00025,.001,.005) if a.study=='pilot' else (.00025,.0005,.001,.0025,.005))];run_hs=[.25,.0625] if a.study=='pilot' else hs;run_modes=modes if a.study=='pilot' else modes+['MIX_ORDER'];rows=[];errs=[];curves={};nexp=0
 # Common physical end amplitude uses coarsest onset; onset-normalized is a different experiment.
 # Coarsest common case equals normalized, so reuse it rather than rerun.
 for protocol in ('normalized','common'):
  for h in run_hs:
   for mode in run_modes:
    refmode='MIX' if mode=='MIX_ORDER' else mode;onset=screens[h,refmode] if protocol=='normalized' else screens[hs[0],refmode]
    for model,ell in models:
     nexp+=1;key=(protocol,h,mode,model,ell);name=f'{protocol}_{mode}_H{h:g}_{model}_L{ell:g}';print(name,flush=True)
     try:
      if protocol=='common' and h==hs[0]:
       prev=curves['normalized',h,mode,model,ell];row,hist,D,loads=prev;row=dict(row)
      else:row,hist,D,loads=F.solve(meshes[h],mode,model,ell,onset,steps,a.factor)
      numerical=bool(row['max_energy_error_fraction']<.01 and row['max_equilibrium_N']<1e-5 and row['max_damage_fixed_point']<1e-8 and row['max_damage_projected_residual']<3e-6 and min(row['min_D_increment'],row['min_diss_increment'])>=-1e-10);row.update(case=name,protocol=protocol,h_tip_mm=h,reference_onset_mm=onset,own_onset_mm=screens[h,refmode],peak_amplitude_mm=onset*a.factor,peak_over_own_onset=onset*a.factor/screens[h,refmode],numerical_pass=numerical,damage_activated=bool(row['max_D']>1e-4),high_damage_reached=bool(row['max_D']>.5));folder=a.out/'cases'/name;folder.mkdir();F.table(folder/'history.csv',hist);np.savez_compressed(folder/'fields.npz',x=meshes[h]['xi'],D=D,loads=loads);dump(folder/'summary.json',row);rows.append(row);curves[key]=(row,hist,D,loads);print('  numerical',numerical,'activated',row['damage_activated'],'D',row['max_D'],flush=True)
     except (RuntimeError,ValueError,FloatingPointError,KeyError) as ex:errs.append(dict(case=name,error=str(ex)));print('  FAILED',ex,flush=True)
     if rows:F.table(a.out/'cases.csv',rows)
     dump(a.out/'errors.json',errs)
 comparisons=[]
 for key,(row,hist,D,loads) in curves.items():
  protocol,h,mode,model,ell=key;ref=curves.get((protocol,h,mode,'M0',0.))
  if ref is None:continue
  rr,rh,R,rl=ref;require(np.array_equal(loads,rl),'Load mismatch');force=np.array([[v['opening_force_N'],v['bending_force_N']] for v in hist]);rf=np.array([[v['opening_force_N'],v['bending_force_N']] for v in rh]);comparisons.append(dict(case=row['case'],protocol=protocol,h_tip_mm=h,mode=mode,model=model,ell_mm=ell,force_relative_L2_vs_M0=float(np.linalg.norm(force-rf)/max(np.linalg.norm(rf),1e-30)),damage_RMSE_vs_M0=float(np.sqrt(np.mean(np.average((D-R)**2,axis=1,weights=meshes[h]['hi'])))),both_numerical_pass=row['numerical_pass'] and rr['numerical_pass']))
 if comparisons:F.table(a.out/'comparison_vs_M0.csv',comparisons)
 for protocol in ('normalized','common'):
  for mode in run_modes:
   fig,ax=plt.subplots(2,2,figsize=(11,7));h=run_hs[-1]
   for model,ell in models:
    q=curves.get((protocol,h,mode,model,ell));
    if q is None:continue
    row,hist,D,loads=q;label=f'{model} {ell:g}';ax[0,0].plot(np.arange(len(hist)),[np.hypot(r['opening_force_N'],r['bending_force_N']) for r in hist],label=label);ax[0,1].plot(D.max(1),label=label);ax[1,0].plot(meshes[h]['xi'],D[-1],label=label);ax[1,1].plot([r['energy_error_Nmm'] for r in hist],label=label)
   for z,t in zip(ax.flat,['Force norm (N)','Peak D','Final D vs x (mm)','Energy residual (N mm)']):z.set_title(t);z.grid(alpha=.2);handles,_=z.get_legend_handles_labels();
   for z in ax.flat:
    if z.get_legend_handles_labels()[0]:z.legend(fontsize=7)
   fig.tight_layout();fig.savefig(a.out/'plots'/f'{protocol}_{mode}.png',dpi=150);plt.close(fig)
 dump(a.out/'E3BC_summary.json',dict(study=a.study,expected_cases=nexp,completed_cases=len(rows),solver_errors=len(errs),numerical_pass_count=sum(r['numerical_pass'] for r in rows),activation_count=sum(r['damage_activated'] for r in rows),high_damage_count=sum(r['high_damage_reached'] for r in rows),all_numerical_pass=len(rows)==nexp and all(r['numerical_pass'] for r in rows),physical_validation=False,model_selected=False,steps_per_segment=steps,peak_factor=a.factor,scope='Same E3BB two-way 2D solver; common loads based on coarse onset, onset-normalized loads differ by mesh. Damage activation is not numerical failure; high D is not verified crack propagation. Transverse mesh unchanged. No experimental calibration. Common coarse rows reuse identical normalized solves.'))
 with zipfile.ZipFile(a.out/'PF_CZM_04C9E3B_C_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in a.out.rglob('*'):
   if f.is_file() and f.suffix in ('.csv','.json','.png','.npz'):z.write(f,f.relative_to(a.out))
if __name__=='__main__':main()
