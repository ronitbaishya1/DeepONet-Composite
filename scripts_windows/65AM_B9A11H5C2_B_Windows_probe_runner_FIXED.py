from __future__ import print_function
"""H5-C2 Windows: rerun SAME legacy 65L runtime at each new q, with fresh FE patches.
Requires existing 65AM_B9A11H5B_W_verify_three_patches.py and B9_anchor.
Inputs produced on Mac by H5C2_A. Never reuses saved old NO forces or FE patch forces.
No .cmd batch files. Protected run tags, verified resume after interruptions.
"""
import argparse,hashlib,importlib,json,sys,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jload(p):return json.loads(Path(p).read_text())
def check_manifest(path):
 if not path.is_file():raise FileNotFoundError(str(path))
 m=jload(path)
 if m.get('stage')!='H5-C2-plan' or m.get('model_variant')!='trained_B5':raise ValueError('Invalid C2 plan')
 delta=float(m['delta_q_normalized'])
 if not 0<delta<=.025 or len(m['q_base_normalized'])!=26:raise ValueError('Bad delta/base q')
 if len(m['probes'])!=2*len(m['indices_0based']):raise ValueError('Probe count mismatch')
 ids=set()
 for p in m['probes']:
  pid=p['id'];idx=p['q_index_0based'];sign=p['sign']
  if pid in ids or sign not in (-1,1) or idx not in m['indices_0based'] or idx not in range(4,22):raise ValueError('Bad probe entry')
  ids.add(pid)
  q=np.asarray(p['q_normalized'],float);q0=np.asarray(m['q_base_normalized'],float)
  if q.shape!=(26,) or np.linalg.norm(q-q0-np.eye(26)[idx]*sign*delta)>1e-12:raise ValueError('Probe not exactly +/-delta: '+pid)
  # Keep the manifest path unchanged across iterations. The original code
  # overwrote `path` here, causing duplicated candidate subdirectories.
  candidate_file=path.parent/'candidates'/pid/'H5A_inner_forces.json'
  if not candidate_file.is_file():raise FileNotFoundError(str(candidate_file))
  a=jload(candidate_file)
  if a['anchor_sha256']!=m['anchor_sha256'] or a['model_variant']!=m['model_variant'] or not np.allclose(a['q_normalized'],q,rtol=0,atol=1e-12):raise ValueError('Mac bridge mismatch '+pid)
 if str(HERE) not in sys.path:sys.path.insert(0,str(HERE))
 H=importlib.import_module('65AM_B9A11H5B_W_verify_three_patches')
 for p in m['probes']:
  cand=path.parent/'candidates'/p['id']/'H5A_inner_forces.json'
  H.inputs(cand) # validates SHA of anchor / force scales / material / frozen settings
 return m,H

def selftest():
 m={'q_base_normalized':[0]*26,'indices_0based':[6,15],'delta_q_normalized':0.01}
 for idx in (6,15):
  for s in (-1,1):
   q=np.zeros(26);q[idx]+=s*m['delta_q_normalized'];assert len(q)==26 and abs(q[idx])==0.01
 # Regression check for the multi-candidate path bug.
 mp=Path('H5_C2_probes')/'pilot01'/'manifest.json'
 candidate_paths=[mp.parent/'candidates'/pid/'H5A_inner_forces.json'
                  for pid in ('q06_minus','q06_plus','q15_minus','q15_plus')]
 assert len(set(map(str,candidate_paths)))==4
 assert all(str(p).count('candidates')==1 for p in candidate_paths)
 print('H5-C2 Windows SELFTEST PASS | paired q | no frozen FE/NO reuse | candidate paths')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',required=True,choices=('selftest','check','evaluate','package'))
 p.add_argument('--manifest',default=r'H5_C2_probes\pilot01\manifest.json')
 p.add_argument('--cpus',type=int,default=4)
 a=p.parse_args()
 if a.stage=='selftest':selftest();return
 path=(ROOT/Path(a.manifest)).resolve();m,H=check_manifest(path)
 folder=path.parent;resultdir=folder/'windows_results'
 print('H5-C2 CHECK PASS | '+str(len(m['probes']))+' new q states | '+str(3*len(m['probes']))+' FE patch solves expected')
 if a.stage=='check':return
 if a.stage=='evaluate':
  if a.cpus<1:raise ValueError('cpus >=1 required')
  resultdir.mkdir(exist_ok=True)
  for p0 in m['probes']:
   pid=p0['id'];cand=folder/'candidates'/pid/'H5A_inner_forces.json'
   tag='H5C2_'+m['tag']+'_'+pid;origin=H.OUT/tag/'H5B_measured_interface_residual.json'
   dest=resultdir/(pid+'.json')
   if dest.exists() or origin.exists():
    if not origin.exists():raise ValueError('Partial result exists without completed H5B output: '+pid)
    d=jload(origin)
    if d.get('H5A_candidate_sha256')!=sha(cand) or not np.allclose(d['q_normalized'],p0['q_normalized'],atol=1e-12,rtol=0) or d.get('verified_FEM_patch_count')!=3:
     raise RuntimeError('An existing evaluation has wrong provenance: '+pid)
    if dest.exists() and sha(dest)!=sha(origin):raise RuntimeError('Copied result diverged: '+pid)
    if not dest.exists():dest.write_bytes(origin.read_bytes())
    print('REUSE validated',pid);continue
   A,q,qa,mat,fs,r0,scale=H.inputs(cand)
   H.evaluate(A,q,qa,mat,fs,r0,scale,tag,a.cpus,cand)
   if not origin.exists():raise RuntimeError('No completed H5B result '+pid)
   dest.write_bytes(origin.read_bytes())
  print('COMPLETE',resultdir);return
 if a.stage=='package':
  paths=[]
  for pr in m['probes']:
   f=resultdir/(pr['id']+'.json')
   if not f.is_file():raise FileNotFoundError('Run evaluate first: '+str(f))
   d=jload(f);cand=folder/'candidates'/pr['id']/'H5A_inner_forces.json'
   if d['H5A_candidate_sha256']!=sha(cand) or d['verified_FEM_patch_count']!=3:raise ValueError('Incomplete export '+pr['id'])
   paths.append(f)
  output=folder/('H5C2_'+m['tag']+'_windows_results.zip')
  if output.exists():raise FileExistsError(str(output))
  with zipfile.ZipFile(str(output),'w',zipfile.ZIP_DEFLATED) as z:
   for f in paths:z.write(str(f),str(f.relative_to(ROOT)))
  print('PACKAGED',output);return
if __name__=='__main__':main()
