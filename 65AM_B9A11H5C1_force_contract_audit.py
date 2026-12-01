#!/usr/bin/env python3
"""H5-C1: read-only cross-platform 26D interface-force audit.
Run with ordinary Python 3 + numpy, matplotlib for PNG. Does not use FEM truth in corrections.
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
NAMES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
INNER=set(NAMES[1:5])

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def vector(d):return np.concatenate([np.asarray(d[n],float) for n in NAMES])
def rms(v):return float(np.sqrt(np.mean(np.asarray(v,float)**2)))
def slices():
 out={};i=0
 for n,k in zip(NAMES,COUNTS):out[n]=slice(i,i+k);i+=k
 return out

def audit(A,B):
 if A['anchor_sha256']!=B['anchor_sha256'] or A['model_variant']!=B['model_variant']:raise ValueError('Anchor or model mismatch')
 if not np.allclose(A['q_normalized'],B['q_normalized'],atol=1e-12,rtol=0):raise ValueError('q differs')
 if not np.allclose(A['material_MPa'],B['material_MPa'],atol=1e-9,rtol=0):raise ValueError('Material differs')
 if B.get('verified_FEM_patch_count')!=3:raise ValueError('Not a three-FEM-patch result')
 old=vector(B['old_NO_forces_N']);new=vector(B['new_NO_forces_N']);fe=vector(B['FE_patch_forces_N'])
 scale=np.asarray(B['force_scales_N'],float)
 if old.shape!=(26,) or not np.isfinite(scale).all() or (scale<=0).any():raise ValueError('Wrong force scales')
 r_old=(fe+old)/scale;r_new=(fe+new)/scale
 if not np.allclose(r_old,B['old_normalized_residual'],rtol=0,atol=1e-9):raise ValueError('Old residual inconsistency')
 if not np.allclose(r_new,B['candidate_normalized_residual'],rtol=0,atol=1e-9):raise ValueError('New residual inconsistency')
 for n in NAMES:
  s=slices()[n]
  if n in INNER:
   if not np.allclose(new[s],A['inner_force_N'][n],atol=1e-9,rtol=0):raise ValueError('Mac/Windows NO disagreement '+n)
  elif not np.allclose(new[s],old[s],atol=1e-11,rtol=0):raise ValueError('Outer NO force changed: '+n)
 if abs(rms(r_old)-B['old_reproduced_rms'])>1e-9 or abs(rms(r_new)-B['candidate_measured_rms'])>1e-9:raise ValueError('Stored RMS mismatch')
 rows=[]
 for n in NAMES:
  s=slices()[n];ds=(new-old)[s]
  rows.append({'interface':n,'old_rms':rms(r_old[s]),'new_rms':rms(r_new[s]),
               'force_difference_N':float(np.linalg.norm(ds)),'max_force_difference_N':float(np.max(abs(ds))),
               'normalized_difference_rms':rms(ds/scale[s]),
               'new_squared_residual_share_pct':100*float(np.sum(r_new[s]**2)/np.sum(r_new**2))})
 comp=[]
 for n in NAMES:
  s=slices()[n]
  for j,g in enumerate(range(s.start,s.stop)):
   comp.append({'interface':n,'global_index_0based':g,'local_mode_0based':j,
                'force_scale_N':float(scale[g]),'FE_force_N':float(fe[g]),'old_NO_force_N':float(old[g]),
                'new_NO_force_N':float(new[g]),'delta_NO_N':float(new[g]-old[g]),
                'old_normalized_residual':float(r_old[g]),'new_normalized_residual':float(r_new[g])})
 return {'status':'PASS','old_rms':rms(r_old),'new_rms':rms(r_new),'ratio':rms(r_new)/rms(r_old),
         'all_three_FE_patches_verified':True,'unchanged_outer_NO':True,
         'cannot_infer_sign_or_PCA_physical_correctness_from_algebra_only':True,
         'only_one_q_cannot_identify_force_offset_versus_slope':True},rows,comp

def selftest():
 A={'anchor_sha256':'abc','model_variant':'trained_B5','q_normalized':[0]*26,'material_MPa':[1,2,3],
    'inner_force_N':{n:[0]*k for n,k in zip(NAMES,COUNTS) if n in INNER}}
 O={n:[0]*k for n,k in zip(NAMES,COUNTS)};R=[0]*26
 B={'anchor_sha256':'abc','model_variant':'trained_B5','q_normalized':[0]*26,'material_MPa':[1,2,3],
    'verified_FEM_patch_count':3,'old_NO_forces_N':O,'new_NO_forces_N':O,'FE_patch_forces_N':O,
    'force_scales_N':[1]*26,'old_normalized_residual':R,'candidate_normalized_residual':R,
    'old_reproduced_rms':0,'candidate_measured_rms':0}
 # Avoid zero reference denominator in test
 B['FE_patch_forces_N']={n:[0]*k for n,k in zip(NAMES,COUNTS)};B['FE_patch_forces_N']['left_outer'][0]=2;R[0]=2;B['old_reproduced_rms']=B['candidate_measured_rms']=rms(R)
 d,r,c=audit(A,B);assert d['ratio']==1 and len(r)==6 and len(c)==26
 print('H5-C1 SELFTEST PASS | 26D contract | SHA-ready | residual algebra')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['selftest','audit']);p.add_argument('--h5a');p.add_argument('--h5b');p.add_argument('--out',default='results/65AM_B9A11H5C1_audit/anchor01');a=p.parse_args()
 if a.stage=='selftest':selftest();return
 if not a.h5a or not a.h5b:raise SystemExit('Require --h5a and --h5b')
 A=json.loads(Path(a.h5a).read_text());B=json.loads(Path(a.h5b).read_text())
 if digest(a.h5a)!=B['H5A_candidate_sha256']:raise ValueError('H5A SHA does not match Windows recorded input')
 summary,rows,components=audit(A,B)
 out=Path(a.out)
 if out.exists():raise FileExistsError('Read-only source is safe, but destination tag exists: '+str(out))
 out.mkdir(parents=True)
 summary.update({'anchor_sha256':A['anchor_sha256'],'H5A_sha256':digest(a.h5a)})
 (out/'H5C1_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 for filename,entries in [('H5C1_interface_audit.csv',rows),('H5C1_component_audit.csv',components)]:
  with (out/filename).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
 try:
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  x=np.arange(6);fig,ax=plt.subplots(figsize=(10,4.4));ax.bar(x-.18,[v['old_rms'] for v in rows],width=.36,label='Original');ax.bar(x+.18,[v['new_rms'] for v in rows],width=.36,label='Trained B5 + Galerkin')
  ax.set_xticks(x,[v['interface'] for v in rows],rotation=20,ha='right');ax.set_ylabel('Normalized interface residual RMS');ax.legend();fig.tight_layout();fig.savefig(out/'H5C1_interface_residuals.png',dpi=160);plt.close(fig)
 except ImportError:print('matplotlib absent; PNG skipped')
 print('H5-C1 PASS original RMS %.8f, new %.8f, ratio %.3fx'%(summary['old_rms'],summary['new_rms'],summary['ratio']));print('OUTPUT',out)
if __name__=='__main__':main()
