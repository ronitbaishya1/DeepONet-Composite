#!/usr/bin/env python3
"""H5-C2 Mac: frozen paired perturbations in 65V normalized interface q.
Uses existing H5-A for every candidate; never freezes NO forces when q changes.
"""
import argparse, hashlib, json, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np

DEFAULT_INDICES=(6,15)  # 0-based, left-inner and center-right. Pilot = 4 q evaluations.
ALL_INDICES=(6,10,15,19) # Optional follow-up, 8 q evaluations.

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(path):return json.loads(Path(path).read_text())
def name(i,sign):return 'q%02d_%s'%(i,'plus' if sign>0 else 'minus')
def validate_base(A,B):
 if A.get('stage')!='H5-A' or B.get('stage')!='H5-B':raise ValueError('Expected H5-A/H5-B baseline')
 if sha(A['_path'])!=B['H5A_candidate_sha256']:raise ValueError('Baseline H5A SHA mismatch')
 if A['anchor_sha256']!=B['anchor_sha256'] or A['model_variant']!=B['model_variant']:raise ValueError('Baseline provenance mismatch')
 if not np.allclose(A['q_normalized'],B['q_normalized'],rtol=0,atol=1e-12):raise ValueError('Baseline q mismatch')
 if not np.allclose(A['material_MPa'],B['material_MPa'],rtol=0,atol=1e-9):raise ValueError('Baseline material mismatch')
 if A['model_variant']!='trained_B5':raise ValueError('Expected sensitivity-trained B5')

def make_manifest(A,B,tag,indices,delta):
 q=np.asarray(A['q_normalized'],float)
 if len(q)!=26 or delta<=0 or delta>0.025:raise ValueError('Bad q/delta')
 if len(indices)!=len(set(indices)) or any(i not in range(4,22) for i in indices):raise ValueError('Choose valid inner interface indices 4..21')
 probes=[]
 for idx in indices:
  for sign in (-1,1):
   qq=q.copy();qq[idx]+=sign*delta
   if np.linalg.norm(qq-q)>0.20 or np.max(abs(qq))>3:raise ValueError('Outside q guard')
   probes.append({'id':name(idx,sign),'q_index_0based':int(idx),'sign':int(sign),'q_normalized':qq.tolist()})
 return {'stage':'H5-C2-plan','tag':tag,'anchor_sha256':A['anchor_sha256'],'baseline_H5A_sha256':sha(A['_path']),
         'baseline_H5B_sha256':sha(B['_path']),'model_variant':'trained_B5','frozen':A['frozen'],
         'material_MPa':A['material_MPa'],'q_base_normalized':q.tolist(),
         'delta_q_normalized':float(delta),'indices_0based':list(indices),'probes':probes,
         'status':'PLANNED','note':'No q optimization. Central finite differences in 2 or 4 chosen columns only.'}

def selftest():
 a={'anchor_sha256':'aa','model_variant':'trained_B5','material_MPa':[1,2,3],
    'q_normalized':[0]*26,'frozen':{},'_path':None}
 # deterministic synthetic test with mock hash
 original=sha;globals()['sha']=lambda p:'123'
 try:
  b={'_path':None};d=make_manifest(a,b,'pilot01',DEFAULT_INDICES,0.01)
  assert len(d['probes'])==4 and np.linalg.norm(np.asarray(d['probes'][0]['q_normalized']))==0.01
  assert set(x['q_index_0based'] for x in d['probes'])==set(DEFAULT_INDICES)
 finally:globals()['sha']=original
 print('H5-C2 Mac SELFTEST PASS | 26D q | symmetric pairs | fixed source provenance')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',required=True,choices=['selftest','plan','compute','package'])
 p.add_argument('--project',default='.')
 p.add_argument('--tag',default='pilot01')
 p.add_argument('--baseline-h5a',default='H5A_inner_forces.json')
 p.add_argument('--baseline-h5b',default='H5B_measured_interface_residual.json')
 p.add_argument('--indices',default='6,15',help='0-based q index pilot 6,15; optional 6,10,15,19')
 p.add_argument('--delta',type=float,default=0.01)
 a=p.parse_args()
 if a.stage=='selftest':selftest();return
 root=Path(a.project).resolve();base=root/'H5_C2_probes'/a.tag;man=base/'manifest.json'
 if a.stage=='plan':
  aa=(root/a.baseline_h5a).resolve();bb=(root/a.baseline_h5b).resolve()
  A=load(aa);B=load(bb);A['_path']=aa;B['_path']=bb;validate_base(A,B)
  m=make_manifest(A,B,a.tag,tuple(int(x) for x in a.indices.split(',')),a.delta)
  if base.exists():raise FileExistsError('Protected C2 tag exists: '+str(base))
  (base/'requests').mkdir(parents=True);(base/'candidates').mkdir()
  for pr in m['probes']:
   req={'anchor_sha256':m['anchor_sha256'],'probe_id':pr['id'],'q_normalized':pr['q_normalized']}
   (base/'requests'/(pr['id']+'.json')).write_text(json.dumps(req,indent=2)+'\n')
  man.write_text(json.dumps(m,indent=2)+'\n')
  print('PLANNED',len(m['probes']),'new q evaluations, expected FE jobs:',3*len(m['probes']));print(man);return
 if not man.is_file():raise FileNotFoundError('First run --stage plan: '+str(man))
 m=load(man)
 if m['tag']!=a.tag or m['stage']!='H5-C2-plan':raise ValueError('Manifest mismatch')
 if a.stage=='compute':
  code=root/'65AM_B9A11H5A_mac_inner_galerkin_bridge.py'
  if not code.is_file():raise FileNotFoundError('Original H5-A Mac script missing: '+str(code))
  for pr in m['probes']:
   pid=pr['id'];target=base/'candidates'/pid/'H5A_inner_forces.json';request=base/'requests'/(pid+'.json')
   req=load(request)
   if req['anchor_sha256']!=m['anchor_sha256'] or not np.allclose(req['q_normalized'],pr['q_normalized'],atol=0,rtol=0):raise ValueError('Request modified: '+pid)
   if target.exists():
    cand=load(target)
    if cand.get('anchor_sha256')!=m['anchor_sha256'] or not np.allclose(cand['q_normalized'],pr['q_normalized'],atol=1e-12,rtol=0):raise ValueError('Existing candidate is not same q: '+pid)
    print('SKIP verified existing',pid);continue
   cmd=[sys.executable,str(code),'--stage','export','--project',str(root),'--model','trained_B5',
        '--tag','H5C2_'+a.tag+'_'+pid,'--q-json',str(request)]
   print('COMPUTE',pid,'q_index',pr['q_index_0based'])
   subprocess.run(cmd,cwd=str(root),check=True)
   exported=root/'H5_bridge'/('H5C2_'+a.tag+'_'+pid+'_trained_B5')/'H5A_inner_forces.json'
   if not exported.is_file():raise RuntimeError('H5A export missing: '+str(exported))
   dat=load(exported)
   if not np.allclose(dat['q_normalized'],pr['q_normalized'],atol=1e-12,rtol=0):raise RuntimeError('H5A exported wrong q')
   target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(exported,target)
  print('C2 Mac COMPLETE. Run --stage package.');return
 if a.stage=='package':
  paths=[man]
  for pr in m['probes']:
   path=base/'candidates'/pr['id']/'H5A_inner_forces.json'
   if not path.is_file():raise FileNotFoundError('Not computed: '+str(path))
   a1=load(path)
   if a1['anchor_sha256']!=m['anchor_sha256'] or a1['model_variant']!='trained_B5' or not np.allclose(a1['q_normalized'],pr['q_normalized'],rtol=0,atol=1e-12):raise ValueError('Candidate mismatch '+pr['id'])
   paths.append(path)
  output=base/('H5C2_'+a.tag+'_mac_candidates.zip')
  if output.exists():raise FileExistsError(str(output))
  with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as z:
   for path in paths:z.write(path,path.relative_to(root))
  print('PACKAGE',output,'contains',len(paths),'files');return
if __name__=='__main__':main()
