#!/usr/bin/env python3
"""H5-C9G-B: prospective prelocked orthotropic material + wider-q dataset.
24 new 2-mode Abaqus inputs, 6 TRAIN / 3 VAL / 3 TEST per region.
No test labels inspected, no model modified. Check original anchor SHA.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
OUT=BASE/'material_q_plan01'
PAIRS={'inner_left':(5,6),'inner_right':(14,15)}
# Relative to frozen middle-material E1,E2,G12. Combinations fixed BEFORE FEM.
DESIGN=[
 ('TRAIN',(.05,0,0),(.08,0)),('TRAIN',(-.05,0,0),(-.08,0)),
 ('TRAIN',(0,.05,0),(0,.08)),('TRAIN',(0,-.05,0),(0,-.08)),
 ('TRAIN',(0,0,.05),(.06,.04)),('TRAIN',(0,0,-.05),(-.06,-.04)),
 ('VAL',(.03,-.03,0),(-.07,.03)),('VAL',(0,.03,.03),(.06,-.05)),
 ('VAL',(-.03,0,-.03),(-.03,-.07)),
 ('TEST',(.07,-.04,.02),(.09,.04)),('TEST',(-.06,.04,-.04),(-.085,.03)),
 ('TEST',(.04,.05,-.05),(.04,-.095)),
]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def selftest():
 assert len(DESIGN)==12 and [x[0] for x in DESIGN].count('TRAIN')==6
 assert [x[0] for x in DESIGN].count('VAL')==3 and [x[0] for x in DESIGN].count('TEST')==3
 assert len(set((a,b) for _,a,b in DESIGN))==12
 assert max(abs(v) for _,_,q in DESIGN for v in q)<=.1
 assert max(abs(v) for _,m,_ in DESIGN for v in m)<=.08
 print('SELFTEST PASS: 24 prospective split-locked material/q simulations')
def main():
 p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['selftest','check','plan']);p.add_argument('--project',default='.')
 a=p.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).resolve()
 anchor=root/'B9_coupled_anchor/B9_65V_anchor.npz';learned=root/BASE/'energy_interface_fit01/H5C9E_learned_models.json'
 prior=root/BASE/'baseline_gate01/H5C9G_frozen_models.json'
 for f in (anchor,learned,prior):
  if not f.is_file():raise FileNotFoundError('Required original input missing: '+str(f))
 with np.load(anchor,allow_pickle=False) as z:
  m=np.asarray(z['material'],float);q=np.asarray(z['q'],float);cs=np.asarray(z['c_scale'],float)
 if m.shape!=(3,) or not np.allclose(m,[46500,12500,4750],rtol=0,atol=1e-7):raise RuntimeError('Changed healthy material anchor')
 if q.shape!=(26,) or cs.shape!=(26,) or min(cs)<=0:raise RuntimeError('Changed q/scales')
 models=json.loads(learned.read_text());frozen=json.loads(prior.read_text())
 if sorted(models)!=sorted(PAIRS) or sorted(frozen['models'])!=sorted(PAIRS):raise RuntimeError('Missing fit from either region')
 cases=[]
 for reg,ids in PAIRS.items():
  for j,(split,dm,dq) in enumerate(DESIGN,1):
   job='C9G_%s_%02d'%('L' if reg=='inner_left' else 'R',j)
   cases.append({'job':job,'region':reg,'split':split,'q_indices_0based':list(ids),'normalized_shifts':list(dq),
         'material_delta_fraction':dict(zip(['E1','E2','G12'],dm)),'material_MPa':(m*(1+np.array(dm))).tolist()})
 plan={'stage':'H5-C9G-B','anchor_sha256':sha(anchor),'material_reference_MPa':m.tolist(),
       'cases':cases,'counts':{'TRAIN':12,'VAL':6,'TEST':6},'locked_before_new_Abaqus':True,
       'purpose':'Material and wider q generalization, initial 2-mode proof of concept',
       'no_seven_region_coupling':True,'no_damaged_material_or_interface':True,
       'note':'H5-C9E models remain frozen for assessment; TRAIN/VAL may be reused only for subsequent prospective material-conditioned training, not TEST.'}
 print('CHECK PASS: new jobs',len(cases),'material E1,E2,G12 only; no original source changes')
 if a.stage=='check':return
 dest=root/OUT
 if dest.exists() and any(dest.iterdir()):raise RuntimeError('Protected prospective output already exists: '+str(dest))
 dest.mkdir(parents=True,exist_ok=True)
 fn=dest/'H5C9G_plan.json';fn.write_text(json.dumps(plan,indent=2)+'\n')
 (dest/'H5C9G_plan.sha256').write_text(sha(fn)+'\n')
 fig,ax=plt.subplots(figsize=(7.5,6))
 for s,mark in [('TRAIN','o'),('VAL','s'),('TEST','x')]:
  arr=np.array([d for s0,m,d in DESIGN if s0==s]);ax.scatter(arr[:,0],arr[:,1],marker=mark,s=90,label=s)
 ax.set_xlabel('Delta normalized q first mode');ax.set_ylabel('Delta normalized q second mode')
 ax.set_title('H5-C9G: prospective wider-q states (each region)')
 ax.axhline(0,color='gray',lw=.5);ax.axvline(0,color='gray',lw=.5);ax.grid(alpha=.2);ax.legend();ax.set_aspect('equal')
 fig.tight_layout();fig.savefig(dest/'H5C9G_00_locked_q.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,5))
 for i,n in enumerate(['E1','E2','G12']):
  ax.scatter(range(1,13),[m[i]*100 for _,m,q in DESIGN],label=n,s=50)
 ax.axhline(0,color='gray',lw=.7);ax.axvspan(9.5,12.5,alpha=.08);ax.set_xticks(range(1,13));ax.set(xlabel='Case per region (10–12 reserved TEST)',ylabel='Material perturbation (%)',title='H5-C9G: locked orthotropic material changes')
 ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(dest/'H5C9G_00_locked_materials.png',dpi=180);plt.close(fig)
 print('PLAN:',fn);print('COPY: H5C9G_plan.json and H5C9G_plan.sha256 into Windows ODBS\\H5C9G_plan')
if __name__=='__main__':main()
