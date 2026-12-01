#!/usr/bin/env python3
"""H5-C2 Mac: diagnose four/six/eight measured q perturbations, not a 26D solver.
Reads original H5-A/B baseline and new Windows H5-B evaluations for each q.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
NAMES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def flat(d):return np.concatenate([np.asarray(d[n],float) for n in NAMES])
def rms(x):return float(np.sqrt(np.mean(np.asarray(x,float)**2)))
def slices():
 s={};i=0
 for n,k in zip(NAMES,COUNTS):s[n]=slice(i,i+k);i+=k
 return s

def validate_record(path,cand,manifest,probe):
 d=read(path)
 if d['anchor_sha256']!=manifest['anchor_sha256'] or d['model_variant']!='trained_B5' or d.get('verified_FEM_patch_count')!=3:
  raise RuntimeError('Wrong anchor/model or missing FE patches: '+str(path))
 if d['H5A_candidate_sha256']!=sha(cand):raise RuntimeError('Windows results do not match Mac candidate SHA '+str(path))
 if not np.allclose(d['q_normalized'],probe['q_normalized'],atol=1e-12,rtol=0):raise RuntimeError('Wrong candidate q')
 sc=np.asarray(d['force_scales_N'],float)
 if len(sc)!=26 or min(sc)<=0:raise RuntimeError('Invalid force scale')
 fo=flat(d['FE_patch_forces_N']);oo=flat(d['old_NO_forces_N']);nn=flat(d['new_NO_forces_N'])
 if not np.allclose((fo+oo)/sc,d['old_normalized_residual'],atol=1e-9,rtol=0):raise RuntimeError('Old residual not reproducible')
 if not np.allclose((fo+nn)/sc,d['candidate_normalized_residual'],atol=1e-9,rtol=0):raise RuntimeError('Candidate residual not reproducible')
 return d

def analyze(A,B,M,records):
 q0=np.asarray(M['q_base_normalized'],float);delta=float(M['delta_q_normalized']);fs=np.asarray(B['force_scales_N'],float)
 old0=flat(B['old_NO_forces_N']);new0=flat(B['new_NO_forces_N']);fe0=flat(B['FE_patch_forces_N'])
 per=[];com=[]
 for idx in M['indices_0based']:
  rminus,rplus=records[(idx,-1)],records[(idx,1)]
  oldm,oldp=flat(rminus['old_NO_forces_N']),flat(rplus['old_NO_forces_N'])
  newm,newp=flat(rminus['new_NO_forces_N']),flat(rplus['new_NO_forces_N'])
  fem, fep=flat(rminus['FE_patch_forces_N']),flat(rplus['FE_patch_forces_N'])
  if not np.allclose(fs,rminus['force_scales_N'],rtol=1e-8,atol=1e-8) or not np.allclose(fs,rplus['force_scales_N'],rtol=1e-8,atol=1e-8):raise ValueError('force scales changed')
  kf=(fep-fem)/(2*delta);ko=(oldp-oldm)/(2*delta);kn=(newp-newm)/(2*delta)
  rn0=(fe0+new0)/fs
  mid=((fep+newp)+(fem+newm))/(2*fs)
  for face,s in slices().items():
   offset=(new0-old0)[s]/fs[s];slope_diff=(kn-ko)[s]/fs[s]
   rnew=(kf+kn)[s]/fs[s];rold=(kf+ko)[s]/fs[s]
   per.append({'input_q_index_0based':idx,'interface':face,'baseline_force_offset_rms_normalized':rms(offset),
     'new_vs_old_slope_difference_rms_per_unit_q':rms(slope_diff),
     'slope_change_at_test_delta_relative_to_baseline_offset':float(np.linalg.norm(delta*slope_diff)/(np.linalg.norm(offset)+1e-15)),
     'new_total_residual_slope_rms_per_q':rms(rnew),
     'old_total_residual_slope_rms_per_q':rms(rold),
     'midpoint_residual_nonlinearity_rms':rms(mid[s]-rn0[s])})
  for j in range(26):
   face=next(n for n,s in slices().items() if s.start<=j<s.stop)
   com.append({'input_q_index_0based':idx,'output_index_0based':j,'output_interface':face,
    'FE_slope_N_per_q':float(kf[j]),'old_NO_slope_N_per_q':float(ko[j]),'new_NO_slope_N_per_q':float(kn[j]),
    'new_minus_old_NO_slope_N_per_q':float(kn[j]-ko[j]),
    'old_residual_slope_normalized_per_q':float((kf[j]+ko[j])/fs[j]),
    'new_residual_slope_normalized_per_q':float((kf[j]+kn[j])/fs[j])})
 summary={'stage':'H5-C2-analysis','status':'PASS','anchor_sha256':A['anchor_sha256'],
  'baseline_original_rms':rms(B['old_normalized_residual']),
  'baseline_new_rms':rms(B['candidate_normalized_residual']),
  'q_delta':delta,'q_columns_tested':M['indices_0based'],
  'FE_evaluation_count':2*len(M['indices_0based']),
  'FE_patch_solve_count':6*len(M['indices_0based']),
  'offset_vs_slope_is_local_diagnostic_only':True,
  'not_full_26x26_jacobian':True,'not_re_equilibrated':True,
  'note':'Do NOT cancel anchor reaction offsets by construction and call it validation. Local +/-q secants are independent slope information.'}
 return summary,per,com

def selftest():
 q=np.zeros(26);d=.01
 def force(x):return 5+4*x
 v=(force(q[6]+d)-force(q[6]-d))/(2*d)
 assert abs(v-4)<1e-12 and sum(COUNTS)==26
 print('H5-C2 ANALYSIS SELFTEST PASS | paired slopes | known baseline offset')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',required=True,choices=['selftest','analyze'])
 p.add_argument('--project',default='.')
 p.add_argument('--tag',default='pilot01')
 p.add_argument('--baseline-h5a',default='H5A_inner_forces.json')
 p.add_argument('--baseline-h5b',default='H5B_measured_interface_residual.json')
 p.add_argument('--out',default=None)
 a=p.parse_args()
 if a.stage=='selftest':selftest();return
 root=Path(a.project).resolve();base=root/'H5_C2_probes'/a.tag;mpath=base/'manifest.json'
 M=read(mpath);Afile=root/a.baseline_h5a;Bfile=root/a.baseline_h5b
 A=read(Afile);B=read(Bfile)
 if M['baseline_H5A_sha256']!=sha(Afile) or M['baseline_H5B_sha256']!=sha(Bfile):raise ValueError('Baseline hash differs from frozen plan')
 if A['anchor_sha256']!=M['anchor_sha256'] or B['anchor_sha256']!=M['anchor_sha256']:raise ValueError('Anchor SHA mismatch')
 if B['H5A_candidate_sha256']!=sha(Afile):raise ValueError('Baseline bridge hash mismatch')
 records={}
 for probe in M['probes']:
  cand=base/'candidates'/probe['id']/'H5A_inner_forces.json'
  f=base/'windows_results'/(probe['id']+'.json')
  if not f.is_file():raise FileNotFoundError('Windows result missing: '+str(f))
  records[probe['q_index_0based'],probe['sign']]=validate_record(f,cand,M,probe)
 summary,per,com=analyze(A,B,M,records)
 out=Path(a.out) if a.out else root/'results'/'65AM_B9A11H5C2_secants'/a.tag
 if out.exists():raise FileExistsError('Protected analysis tag: '+str(out))
 out.mkdir(parents=True)
 (out/'H5C2_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 for n,vals in [('H5C2_interface_secants.csv',per),('H5C2_component_secants.csv',com)]:
  with (out/n).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=vals[0].keys());w.writeheader();w.writerows(vals)
 try:
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  names=[n for n in NAMES if n not in ('left_outer','right_outer')]
  fig,ax=plt.subplots(figsize=(10,4));width=.8/len(M['indices_0based']);x=np.arange(len(names))
  for k,idx in enumerate(M['indices_0based']):
   yy=[next(d['slope_change_at_test_delta_relative_to_baseline_offset'] for d in per if d['input_q_index_0based']==idx and d['interface']==n) for n in names]
   ax.bar(x-.4+width*(k+.5),yy,width,label='q[%d]'%idx)
  ax.axhline(1,c='gray',ls='--',lw=1);ax.set_xticks(x,names,rotation=20,ha='right');ax.set_ylabel('|delta * (new-old slope)| / |baseline offset|');ax.legend();fig.tight_layout()
  fig.savefig(out/'H5C2_offset_vs_slope.png',dpi=160);plt.close(fig)
 except ImportError:print('matplotlib not installed; plot skipped')
 print('H5-C2 ANALYSIS PASS | %d q columns, %d measured FE patches'%(len(M['indices_0based']),summary['FE_patch_solve_count']));print('OUTPUT',out)
if __name__=='__main__':main()
