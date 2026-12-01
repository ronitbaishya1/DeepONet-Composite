# -*- coding: utf-8 -*-
"""H5-C9D A: ORIGINAL force-head evaluations at verified C9 q5/q14 probes.
No FEM jobs, no training, no solver modification. Windows ODBS/scripts.
"""
from __future__ import print_function
import argparse,csv,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(r'C:\Users\rrb225_lehigh\Pictures\ODBS')
PLAN=ROOT/'H5C9_plan'/'H5C9_plan.json'
PH=ROOT/'H5C9_plan'/'H5C9_plan.sha256'
OUT=ROOT/'H5C9D_original_NO_export'
FACES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
PAIRS={'inner_left':(5,'left_inner','center_left'),'inner_right':(14,'center_right','right_inner')}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def source():
 p=ROOT/'scripts'/'65AM_B9A11H5C6_A_windows_original_NO.py'
 if not p.is_file():raise FileNotFoundError('Original C6A helper missing: '+str(p))
 s=importlib.util.spec_from_file_location('h5c9d_original_c6a',str(p))
 m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
 if str(ROOT/'scripts') not in sys.path:sys.path.insert(0,str(ROOT/'scripts'))
 return m

def load():
 for p in (PLAN,PH):
  if not p.is_file():raise FileNotFoundError('Copy original H5C9_plan files to Windows: '+str(p))
 if sha(PLAN)!=PH.read_text().strip():raise RuntimeError('C9 plan hash mismatch')
 plan=json.loads(PLAN.read_text());a=source()
 q,sc,mat,saved,anchorhash,_=a.load()
 if plan.get('stage')!='H5-C9-A-reciprocity-plan' or plan.get('anchor_sha256')!=anchorhash:
  raise RuntimeError('Wrong C9 probe plan or saved 65V anchor')
 if len(plan.get('cases',[]))!=4 or plan.get('probe_pairs')!={'inner_left':[5,6],'inner_right':[14,15]}:
  raise RuntimeError('Expected exactly q5/q14 probe plan')
 expect={('inner_left',5,-.01),('inner_left',5,.01),('inner_right',14,-.01),('inner_right',14,.01)}
 observed=set((c['region'],int(c['input_q_index_0based']),round(float(c['signed_normalized_shift']),8)) for c in plan['cases'])
 if observed!=expect:raise RuntimeError('Probe columns or signs differ from C9 original')
 predicted=a.evaluate(q,sc,mat)
 maxgap=float(np.max(np.abs(np.concatenate([predicted[x] for x in FACES])-saved)))
 if maxgap>.02:raise RuntimeError('Original NO does not reproduce saved 65V anchor; max gap N = '+str(maxgap))
 return a,plan,q,sc,mat,anchorhash,maxgap

def records(ctx):
 a,plan,q,sc,mat,anchorhash,maxgap=ctx
 offs={};k=0
 for f,n in zip(FACES,COUNTS):offs[f]=k;k+=n
 rows=[]
 for c in plan['cases']:
  qi=int(c['input_q_index_0based']);delta=float(c['signed_normalized_shift'])
  new=q.copy();new[qi]+=delta
  forces=a.evaluate(new,sc,mat)
  for face in PAIRS[c['region']][1:]:
   for i,g in enumerate(forces[face]):
    rows.append(dict(job=c['job'],region=c['region'],input_q_index_0based=qi,fd_sign=int(c['sign']),
       signed_normalized_shift=delta,face=face,output_q_index_0based=offs[face]+i,old_NO_g_N=float(g)))
 if len(rows)!=36 or len(set((r['job'],r['output_q_index_0based']) for r in rows))!=36:
  raise RuntimeError('Expected 36 unique original NO projected forces')
 return rows

def selftest():
 assert sum(COUNTS)==26 and PAIRS['inner_left'][0]==5
 assert len(set((r,qi,sgn) for r,qi in [('inner_left',5),('inner_right',14)] for sgn in (-1,1)))==4
 print('H5-C9D A SELFTEST PASS')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=('selftest','check','run'),required=True)
 args=p.parse_args()
 if args.stage=='selftest':return selftest()
 ctx=load();print('H5-C9D A CHECK PASS | 65V anchor and q5/q14 plan match, max force gap N:',ctx[-1])
 if args.stage=='check':return
 if OUT.exists() and any(OUT.iterdir()):raise RuntimeError('Protected output folder exists: '+str(OUT))
 rows=records(ctx);OUT.mkdir(parents=True,exist_ok=True)
 dest=OUT/'H5C9D_original_NO_force_points.csv'
 with dest.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 m={'stage':'H5-C9D-A','anchor_sha256':ctx[5],'C9_plan_sha256':sha(PLAN),'csv_sha256':sha(dest),
    'n_force_points':len(rows),'no_new_Abaqus_jobs':True,'original_65V_frozen':True,
    'max_anchor_force_gap_N':ctx[6]}
 (OUT/'H5C9D_original_NO_summary.json').write_text(json.dumps(m,indent=2)+'\n')
 print('DONE: Copy ENTIRE folder H5C9D_original_NO_export to Mac DeepONet_Composite root.')
if __name__=='__main__':main()
