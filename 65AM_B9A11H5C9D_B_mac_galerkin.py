#!/usr/bin/env python3
"""H5-C9D B: replay original H5A Galerkin force at q5/q14 C9 states.
Uses unchanged H5-C2 six-mode bounded correction, not raw B5/LK.
Writes to NEW B9A11H5C9/galerkin_model01, caches H5_bridge outputs.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
ROOT=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
OUT=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9/galerkin_model01')
PLAN=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9/reciprocity_pilot01/H5C9_plan.json')
FACES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
REGIONS={'inner_left':('left_inner','center_left'),'inner_right':('center_right','right_inner')}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_json(p):return json.loads(Path(p).read_text())

def context(root):
 planfile=root/PLAN;hashfile=planfile.with_suffix('.sha256') # overridden by actual separate naming below
 hashfile=planfile.parent/'H5C9_plan.sha256'
 anc=root/'B9_coupled_anchor/B9_65V_anchor.npz'
 c2=root/'H5_C2_probes/pilot01/manifest.json'
 c6e=root/'results/65AM_B9_coupled_feasibility/B9A11H5C6/galerkin_replay01/H5C6E_summary.json'
 bridge=root/'65AM_B9A11H5A_mac_inner_galerkin_bridge.py'
 for x in (planfile,hashfile,anc,c2,c6e,bridge):
  if not x.is_file():raise FileNotFoundError('Required existing project file missing: '+str(x))
 if sha(planfile)!=hashfile.read_text().strip():raise RuntimeError('H5-C9 plan checksum mismatch')
 plan=load_json(planfile);c2m=load_json(c2);s6=load_json(c6e)
 if sha(anc)!=plan['anchor_sha256'] or c2m['anchor_sha256']!=plan['anchor_sha256']:
  raise RuntimeError('Mixed original 65V anchors')
 if c2m.get('frozen',{}).get('method')!='Galerkin' or c2m['frozen'].get('modes')!=6 or abs(c2m['frozen'].get('cap_rms_mm',0)-5e-6)>1e-12:
  raise RuntimeError('Original H5-C2 Galerkin settings changed')
 if s6.get('anchor_C2_reproduction_normalized_RMS',1)>0.005 or not s6.get('Galerkin_replay_from_original_H5A'):
  raise RuntimeError('Original C2 Galerkin was not reproduced by H5-C6E')
 if len(plan['cases'])!=4 or set(x['input_q_index_0based'] for x in plan['cases'])!={5,14}:
  raise RuntimeError('Not verified C9 additional q probes')
 with np.load(anc,allow_pickle=False) as z:q=np.asarray(z['q'],float)
 if q.shape!=(26,):raise RuntimeError('Wrong 65V q shape')
 return plan,c2m,q

def one(root,plan,c2m,q,case):
 job=case['job'];qi=int(case['input_q_index_0based']);delta=float(case['signed_normalized_shift'])
 qq=q.copy();qq[qi]+=delta
 req=root/OUT/'requests'/(job+'.json')
 tag='H5C9D_'+job
 obj={'anchor_sha256':plan['anchor_sha256'],'probe_id':job,'q_normalized':qq.tolist()}
 if req.exists():
  if load_json(req)!=obj:raise RuntimeError('Existing request content changed '+str(req))
 else:
  req.parent.mkdir(parents=True,exist_ok=True);req.write_text(json.dumps(obj,indent=2)+'\n')
 result=root/'H5_bridge'/(tag+'_trained_B5')/'H5A_inner_forces.json'
 if not result.exists():
  cmd=[sys.executable,str(root/'65AM_B9A11H5A_mac_inner_galerkin_bridge.py'),
       '--stage','export','--project',str(root),'--model','trained_B5','--tag',tag,'--q-json',str(req)]
  print('RUN H5-A',job,flush=True)
  subprocess.run(cmd,cwd=root,check=True)
 if not result.is_file():raise FileNotFoundError('H5-A output missing '+str(result))
 d=load_json(result)
 if d.get('stage')!='H5-A' or d.get('model_variant')!='trained_B5' or d.get('anchor_sha256')!=plan['anchor_sha256']:
  raise RuntimeError('Invalid H5A bridge provenance '+str(result))
 if d.get('frozen')!=c2m['frozen'] or d.get('correction_does_not_use_FEM_truth') is not True:
  raise RuntimeError('H5-A correction settings changed or used FEM truth')
 if not np.allclose(d['q_normalized'],qq,atol=1e-12,rtol=0):raise RuntimeError('H5-A used wrong q '+job)
 checks=d.get('per_region_checks',[])
 if len(checks)!=2:raise RuntimeError('Missing H5-A Galerkin per-region checks')
 for a in checks:
  if a.get('correction_rms_mm',1e99)>5.00001e-6 or a.get('free_node_force_after_N',1e99)>a.get('free_node_force_before_N',0)+1e-8:
   raise RuntimeError('H5-A Galerkin physics safeguard failed')
 return d

def gather(plan,cache):
 rows=[];offs={};k=0
 for f,n in zip(FACES,COUNTS):offs[f]=k;k+=n
 for case in plan['cases']:
  d=cache[case['job']]
  for face in REGIONS[case['region']]:
   vals=np.asarray(d['inner_force_N'][face],float)
   if vals.shape!=(COUNTS[FACES.index(face)],) or not np.isfinite(vals).all():
    raise RuntimeError('Incorrect H5-A force shape '+face)
   for j,x in enumerate(vals):
    rows.append(dict(job=case['job'],region=case['region'],input_q_index_0based=int(case['input_q_index_0based']),
       fd_sign=int(case['sign']),signed_normalized_shift=float(case['signed_normalized_shift']),
       face=face,output_q_index_0based=offs[face]+j,trained_Galerkin_g_N=float(x)))
 if len(rows)!=36 or len(set((r['job'],r['output_q_index_0based']) for r in rows))!=36:
  raise RuntimeError('Expected 36 unique Galerkin force outputs')
 return rows

def selftest():
 plan={'cases':[dict(job='q'+str(k),region=r,input_q_index_0based=qi,sign=sign,signed_normalized_shift=sign*.01) for k,(r,qi,sign) in enumerate([('inner_left',5,-1),('inner_left',5,1),('inner_right',14,-1),('inner_right',14,1)])]}
 fake={c['job']:{'inner_force_N':{f:[1.]*COUNTS[FACES.index(f)] for f in REGIONS[c['region']]}} for c in plan['cases']}
 assert len(gather(plan,fake))==36
 print('H5-C9D B SELFTEST PASS')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('selftest','check','run'),required=True)
 ap.add_argument('--project',default=str(ROOT));a=ap.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).expanduser().resolve();plan,c2m,q=context(root)
 print('H5-C9D B CHECK PASS: anchor, original H5-A correction, C2 and C6E reproduction')
 if a.stage=='check':return
 out=root/OUT;csvfile=out/'H5C9D_galerkin_force_points.csv'
 if csvfile.exists():raise RuntimeError('Protected complete B force export: '+str(csvfile))
 cache={}
 for case in plan['cases']:cache[case['job']]=one(root,plan,c2m,q,case)
 rows=gather(plan,cache)
 out.mkdir(parents=True,exist_ok=True)
 with csvfile.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summary={'stage':'H5-C9D-B','anchor_sha256':plan['anchor_sha256'],'plan_sha256':sha(root/PLAN),
    'csv_sha256':sha(csvfile),'n_force_points':36,'old_H5A_6mode_Galerkin_replay':True,
    'no_training':True,'no_new_Abaqus_jobs':True,'not_deployed':True}
 (out/'H5C9D_galerkin_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('H5-C9D B DONE:',csvfile)
if __name__=='__main__':main()
