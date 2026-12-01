# -*- coding: utf-8 -*-
"""B9A11W2-H3B: new independent Abaqus jobs, safe outputs only.
Run using `abaqus python ...` from ODBS, after copying H3 plan into ODBS/B9A11W2H3_plan.
Imports existing validated B9A9 deck writer and B9A10H field exporter. Never edits originals.
"""
from __future__ import print_function
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
INPUT=ROOT/'B9A11W2H3_plan'; JOBS=ROOT/'B9A11W2H3_ODB'; OUT=ROOT/'B9A11W2H3_exports'
N=6;REGIONS=('inner_left','inner_right')

def sha(p):
 h=hashlib.sha256()
 with open(str(p),'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def load_module(name,path):
 if not path.is_file():raise FileNotFoundError(str(path))
 spec=importlib.util.spec_from_file_location(name,str(path))
 m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def sources():
 old=load_module('b9a9_deck_h3',ROOT/'scripts'/'65AM_B9A9_W_reference_cases.py')
 export=load_module('b9a10h_export_h3',ROOT/'scripts'/'65AM_B9A10H_W_export_cases.py')
 return old,export

def name(reg,i):return 'H3_'+('L' if reg=='inner_left' else 'R')+'%02d'%(i+1)

def plan():
 a=INPUT/'B9A11W2H3_plan.npz';m=INPUT/'B9A11W2H3_manifest.json'
 if not a.is_file() or not m.is_file():raise FileNotFoundError('Copy H3 plan NPZ and manifest into '+str(INPUT))
 man=json.loads(m.read_text())
 if man['h3_plan_sha256']!=sha(a) or man['case_count']!=12 or not man['locked']:
  raise RuntimeError('Plan checksum/count/lock mismatch')
 with np.load(str(a),allow_pickle=False) as z:db={k:np.asarray(z[k]).copy() for k in z.files}
 if str(db['anchor_sha256'].item())!=man['anchor_sha256']:raise RuntimeError('Anchor mismatch in NPZ')
 if list(db['class_names'])!=['material','material','interface','interface','combined','combined']:
  raise RuntimeError('Unexpected case order')
 for reg in REGIONS:
  x=db['x_'+reg]
  if x.shape!=(N,12) or not np.isfinite(x).all() or (x[:,:3]<=0).any():raise RuntimeError('Invalid '+reg)
 old,exp=sources();m3=old.imported_b9a3();anch,anchorhash=m3.anchor()
 if anchorhash!=man['anchor_sha256']:raise RuntimeError('B9A3 anchor sha mismatch')
 for reg in REGIONS:m3.grid(anch,reg)
 return db,man,old,exp,m3,anch,anchorhash

def selftest():
 assert name('inner_left',0)=='H3_L01'
 assert name('inner_right',5)=='H3_R06'
 print('H3 WINDOWS SELFTEST PASS | separate H3 jobs and no overwrite')

def check():
 db,man,old,exp,m3,anch,h=plan()
 print('H3 WINDOWS PLAN CHECK PASS | 12 untouched holdout jobs | frozen settings')
 return db,man,old,exp,m3,anch,h

def prepare():
 db,man,old,exp,m3,anch,h=check()
 JOBS.mkdir(exist_ok=True)
 names=[name(reg,i) for reg in REGIONS for i in range(N)]
 if any((JOBS/(n+ext)).exists() for n in names for ext in ('.inp','.odb','.sta')):
  raise RuntimeError('Existing H3 jobs detected, refusing to overwrite')
 # Existing reference writer reads only geometry and anchor; redirect its output safely.
 old.JOB=JOBS;old.job_name=name
 for reg in REGIONS:
  for i,x in enumerate(db['x_'+reg]):
   created=old.write_job(m3,anch,h,reg,x,i)
   print('GENERATED',created)
 files={n:sha(JOBS/(n+'.inp')) for n in names}
 (JOBS/'B9A11W2H3_input_audit.json').write_text(json.dumps(dict(plan_sha256=man['h3_plan_sha256'],
  input_sha256=files,job_count=12,frozen_config=man['fixed_config']),indent=2))
 print('H3 PREPARE PASS | 12 separate jobs. Run Abaqus interactively; then --stage export')

def readiness():
 db,man,old,exp,m3,anch,h=check()
 audit_path=JOBS/'B9A11W2H3_input_audit.json'
 if not audit_path.is_file():raise RuntimeError('Run --stage prepare first')
 audit=json.loads(audit_path.read_text())
 if audit['plan_sha256']!=man['h3_plan_sha256']:raise RuntimeError('Plan changed since inputs generated')
 for n,sourcehash in audit['input_sha256'].items():
  if sha(JOBS/(n+'.inp'))!=sourcehash:raise RuntimeError('INP altered '+n)
  sta=JOBS/(n+'.sta');odb=JOBS/(n+'.odb')
  if not sta.is_file() or not odb.is_file():raise RuntimeError('Missing ODB/STA '+n)
  if 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='ignore').upper():
   raise RuntimeError('Job did not complete successfully '+n)
 print('H3 JOB CHECK PASS | all 12 analyses complete; plans and decks unchanged')
 return db,man,old,exp

def export():
 db,man,old,ex=readiness()
 OUT.mkdir(exist_ok=True)
 npz=OUT/'B9A11W2H3_fields.npz';summary=OUT/'B9A11W2H3_windows_summary.json'
 if npz.exists() or summary.exists():raise FileExistsError('H3 output already exists; refusing overwrite')
 ex.ODBS=JOBS
 result={'plan_sha256':np.asarray(man['h3_plan_sha256']),
         'anchor_sha256':np.asarray(man['anchor_sha256']),
         'case_ids':db['case_ids'],'class_names':db['class_names']}
 rows=[]
 for reg in REGIONS:
  result['x_'+reg]=db['x_'+reg]
  for i in range(N):
   n=name(reg,i);v,metadata=ex.read_job(n)
   for key,arr in v.items():
    outkey=('Q_global_to_local' if key=='Q_global_to_local' else key)
    result[n+'_'+outkey]=arr
   rows.append(metadata);print('H3 EXPORTED',n,'max |U|',float(np.max(np.abs(v['U']))))
 np.savez_compressed(str(npz),**result)
 summary.write_text(json.dumps(dict(stage='B9A11W2H3',cases=len(rows),
  plan_sha256=man['h3_plan_sha256'],anchor_sha256=man['anchor_sha256'],
  export_sha256=sha(npz),jobs=rows,all_complete=True,
  validation_frozen_before_odb_export=True),indent=2))
 print('H3 EXPORT PASS',npz,summary)

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=('selftest','check','prepare','verify','export'))
 a=p.parse_args()
 if a.stage=='selftest':selftest()
 elif a.stage=='check':check()
 elif a.stage=='prepare':prepare()
 elif a.stage=='verify':readiness()
 else:export()
if __name__=='__main__':main()
