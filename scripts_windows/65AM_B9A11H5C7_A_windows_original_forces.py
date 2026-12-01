# -*- coding: utf-8 -*-
"""H5-C7A: fresh original-65V force values at eight preserved H5-C5 q states.

No Abaqus jobs. No checkpoint writes. Only new H5C7_original_forces_export/.
Requires original H5-C6A Windows script, source anchor, verified C5 plan.
"""
from __future__ import print_function
import argparse,csv,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(r'C:\Users\rrb225_lehigh\Pictures\ODBS')
FACES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNT=(4,4,5,5,4,4)
SELECT={6:('left_inner','center_left'),15:('center_right','right_inner')}
OUT=ROOT/'H5C7_original_forces_export'

def sha(p):
 h=hashlib.sha256()
 with open(str(p),'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def src():
 path=ROOT/'scripts'/'65AM_B9A11H5C6_A_windows_original_NO.py'
 if not path.is_file():raise FileNotFoundError('Copy H5C6A original NO evaluator into ODBS/scripts: '+str(path))
 spec=importlib.util.spec_from_file_location('h5c6a_original',str(path))
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 return m

def check():
 a=src();q,scale,mat,saved,anchor_sha,plan_sha=a.load()
 planpath=ROOT/'H5C5_plan'/'H5C5_plan.json'
 p=json.loads(planpath.read_text())
 if len(p.get('cases',[]))!=8:raise RuntimeError('C5 plan must list 8 jobs')
 if p['anchor_sha256']!=anchor_sha:raise RuntimeError('Anchor mismatch')
 if str(ROOT/'scripts') not in sys.path:sys.path.insert(0,str(ROOT/'scripts'))
 ref=a.evaluate(q,scale,mat)
 if np.max(abs(np.concatenate([ref[x] for x in FACES])-saved))>0.02:
  raise RuntimeError('Original NO reference fails anchor value reproduction')
 keys=set()
 for c in p['cases']:
  job=c['job'];qi=int(c['input_q_index_0based']);sh=float(c['total_normalized_q_shift'])
  if qi not in SELECT or abs(sh)>0.08 or job in keys:raise RuntimeError('Unexpected C5 case '+str(c))
  keys.add(job)
 return a,q,scale,mat,p,anchor_sha,plan_sha

def records(checkresult):
 a,q,scale,mat,p,anchor_sha,plan_sha=checkresult
 starts={};k=0
 for face,n in zip(FACES,COUNT):starts[face]=k;k+=n
 rows=[]
 for c in p['cases']:
  qi=int(c['input_q_index_0based']);qq=q.copy();qq[qi]+=float(c['total_normalized_q_shift'])
  data=a.evaluate(qq,scale,mat)
  for face in SELECT[qi]:
   for mode,g in enumerate(data[face]):
    rows.append(dict(job=c['job'],region=c['region'],input_q_index_0based=qi,
      center_normalized_q_shift=float(c['center_normalized_q_shift']),fd_sign=int(c['fd_sign']),
      total_normalized_q_shift=float(c['total_normalized_q_shift']),face=face,
      output_q_index_0based=starts[face]+mode,old_NO_g_N=float(g)))
 if len(rows)!=9*len(p['cases']):raise RuntimeError('Wrong number of force rows: '+str(len(rows)))
 return rows

def selftest():
 fake={'cases':[dict(job='j',region='inner_left',input_q_index_0based=6,total_normalized_q_shift=-.05,center_normalized_q_shift=-.04,fd_sign=-1)]}
 class Toy:
  def evaluate(self,q,s,m):return {f:np.arange(n,dtype=float)+3*q[6] for f,n in zip(FACES,COUNT)}
 x=records((Toy(),np.zeros(26),np.ones(26),np.ones(3),fake,'xx','yy'))
 assert len(x)==9 and x[0]['job']=='j'
 print('H5C7A SELFTEST PASS')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','check','run'));x=p.parse_args()
 if x.stage=='selftest':return selftest()
 d=check();print('H5C7A CHECK PASS: H5-C5 8 states and original NO anchor')
 if x.stage=='check':return
 if OUT.exists() and any(OUT.iterdir()):raise RuntimeError('Protected H5C7A output exists: '+str(OUT))
 OUT.mkdir(exist_ok=True)
 rows=records(d);o=OUT/'H5C7_original_NO_force_points.csv'
 with o.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (OUT/'H5C7_original_NO_summary.json').write_text(json.dumps(dict(stage='H5-C7A',anchor_sha256=d[5],plan_sha256=d[6],csv_sha256=sha(o),nrows=72,not_Abaqus=True,old_NO_fresh_force_evaluation=True),indent=2)+'\n')
 print('H5C7A COMPLETE: Copy ENTIRE folder',str(OUT),'to Mac DeepONet_Composite root.')
if __name__=='__main__':main()
