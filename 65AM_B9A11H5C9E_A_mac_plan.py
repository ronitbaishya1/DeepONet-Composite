#!/usr/bin/env python3
"""H5-C9E-A: locked, prospective 2-mode interface-learning pilot plan.
Exactly 24 Abaqus jobs: 6 TRAIN, 3 VALIDATION, 3 TEST per region.
All existing C9 results are historical motivation, NOT training labels.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
OUT=BASE/'energy_interface_pilot01'
PAIRS={'inner_left':(5,6),'inner_right':(14,15)}
# Locked before new FE results; paired perturbations near original converged 65V q.
DESIGN=[
 ('TRAIN',0.00,0.00), ('TRAIN',.04,0.00), ('TRAIN',-.04,0.00),
 ('TRAIN',0.00,.04), ('TRAIN',0.00,-.04), ('TRAIN',.03,.03),
 ('VAL',-.03,-.03), ('VAL',.035,-.025), ('VAL',-.025,.035),
 ('TEST',.02,.04), ('TEST',-.04,.02), ('TEST',.04,-.04)]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def selftest():
 assert len(DESIGN)==12 and [v for v,_,__ in DESIGN].count('TRAIN')==6
 assert [v for v,_,__ in DESIGN].count('VAL')==3
 assert [v for v,_,__ in DESIGN].count('TEST')==3
 assert len(set((x,y) for _,x,y in DESIGN))==12
 print('H5-C9E-A SELFTEST PASS: 24 predefined, split-locked cases')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=['selftest','check','plan']);ap.add_argument('--project',default='.')
 a=ap.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).expanduser().resolve()
 anc=root/'B9_coupled_anchor/B9_65V_anchor.npz';old=root/BASE/'model_structure01/H5C9D_summary.json'
 for p in (anc,old):
  if not p.is_file():raise FileNotFoundError('Required existing project file missing: '+str(p))
 with np.load(anc,allow_pickle=False) as z:
  q=np.array(z['q'],dtype=float);cs=np.array(z['c_scale'],dtype=float);fs=np.array(z['force_scale'],dtype=float)
  mat=np.array(z['material'],dtype=float)
 if q.shape!=(26,) or cs.shape!=(26,) or fs.shape!=(26,) or mat.shape!=(3,):raise RuntimeError('65V anchor changed shapes')
 if (cs<=0).any() or (fs<=0).any():raise RuntimeError('Invalid interface normalization')
 summary=json.loads(old.read_text());assert summary['stage']=='H5-C9D' and summary['tested_FEM_blocks']==2
 cases=[]
 for region,(qi,qj) in PAIRS.items():
  tag='L' if region=='inner_left' else 'R'
  for k,(partition,dqi,dqj) in enumerate(DESIGN,1):
   cases.append(dict(job='C9E_%s_%02d'%(tag,k),region=region,split=partition,
     q_indices_0based=[qi,qj],normalized_shifts=[dqi,dqj]))
 plan=dict(stage='H5-C9E-A-interface-energy-data-plan',experiment='two-mode conservative interface response; fixed material',
  original_65V_anchor_sha256=sha(anc),material_MPa=mat.tolist(),force_scale_N_sha256=hashlib.sha256(fs.tobytes()).hexdigest(),
  q0_anchor_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
  partitions_predeclared=True,untouched_test_count=6,train_count=12,val_count=6,case_count=24,cases=cases,
  note='Not 26x26, not material-conditional, not coupled-solver validation. Do not tune on TEST.')
 print('H5-C9E CHECK PASS | source anchor',plan['original_65V_anchor_sha256'],'| jobs',len(cases))
 if a.stage=='check':return
 dest=root/OUT;jsonfile=dest/'H5C9E_plan.json';hashfile=dest/'H5C9E_plan.sha256'
 if jsonfile.exists() or hashfile.exists():raise RuntimeError('Protected existing H5-C9E plan, do not overwrite')
 dest.mkdir(parents=True,exist_ok=True)
 jsonfile.write_text(json.dumps(plan,indent=2)+'\n');hashfile.write_text(sha(jsonfile)+'\n')
 # Deterministic visualization of the pre-registered sampling design.
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots(figsize=(7,6))
 for part,marker in [('TRAIN','o'),('VAL','s'),('TEST','x')]:
  a=np.array([(x,y) for k,x,y in DESIGN if k==part],float)
  ax.scatter(a[:,0],a[:,1],label=part,marker=marker,s=85)
 ax.set_xlabel('Delta normalized q first mode');ax.set_ylabel('Delta normalized q second mode')
 ax.set_title('H5-C9E: locked 2-mode training / validation / test design')
 ax.axhline(0,c='grey',lw=.5);ax.axvline(0,c='grey',lw=.5)
 ax.legend();ax.grid(alpha=.15);ax.set_aspect('equal')
 fig.tight_layout();fig.savefig(dest/'H5C9E_00_locked_design.png',dpi=180);plt.close(fig)
 print('PLAN CREATED:',jsonfile)
 print('Copy H5C9E_plan.json and H5C9E_plan.sha256 to Windows ODBS\\H5C9E_plan')
if __name__=='__main__':main()
