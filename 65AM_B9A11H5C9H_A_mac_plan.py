#!/usr/bin/env python3
"""H5-C9H A: predeclare material-only, q-only, mixed experiment (24 independent Abaqus cases)."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
OUT=BASE/'h_factorial_plan01'
PAIRS={'inner_left':(5,6),'inner_right':(14,15)}
# Same design on both regions. TEST never used for training/hyperparameters.
# 6 train, 3 validation, 3 untouched test cases per region.
DESIGN=[
 ('TRAIN','material_only',(.05,0,0),(0,0)),
 ('TRAIN','material_only',(0,-.05,0),(0,0)),
 ('TRAIN','q_only',(0,0,0),(.04,0)),
 ('TRAIN','q_only',(0,0,0),(0,-.04)),
 ('TRAIN','mixed',(-.05,0,.05),(.06,.06)),
 ('TRAIN','mixed',(0,.05,0),(-.08,.02)),
 ('VAL','material_only',(0,0,.05),(0,0)),
 ('VAL','q_only',(0,0,0),(.07,-.03)),
 ('VAL','mixed',(.04,0,-.04),(.03,.06)),
 ('TEST','material_only',(0,0,-.05),(0,0)),
 ('TEST','q_only',(0,0,0),(-.09,.02)),
 ('TEST','mixed',(0,-.04,.04),(-.06,-.08)),
]
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def selftest():
 assert len(DESIGN)==12
 for split in ['TRAIN','VAL','TEST']:
  for typ in ['material_only','q_only','mixed']:
   assert any(s==split and t==typ for s,t,_,_ in DESIGN)
 for split,typ,m,q in DESIGN:
  assert len(m)==3 and len(q)==2 and max(map(abs,m))<=.08 and max(map(abs,q))<=.1
  assert (np.linalg.norm(m)==0)==(typ=='q_only') if typ=='q_only' else True
  assert (np.linalg.norm(q)==0)==(typ=='material_only') if typ=='material_only' else True
 print('SELFTEST PASS: 24 locked cases, material-only/q-only/mixed each represented in TRAIN, VAL, TEST')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=['selftest','check','plan']);ap.add_argument('--project',default='.')
 a=ap.parse_args()
 if a.stage=='selftest':return selftest()
 root=Path(a.project).resolve();anchor=root/'B9_coupled_anchor/B9_65V_anchor.npz'
 g=root/BASE/'material_q_plan01/H5C9G_plan.json'
 models=root/BASE/'baseline_gate01/H5C9G_frozen_models.json'
 energy=root/BASE/'energy_interface_fit01/H5C9E_learned_models.json'
 for f in [anchor,g,models,energy]:
  if not f.is_file():raise FileNotFoundError('Required earlier input missing: '+str(f))
 with np.load(anchor,allow_pickle=False) as z:
  mat=np.asarray(z['material'],float);q=np.asarray(z['q'],float);sc=np.asarray(z['c_scale'],float)
 if mat.shape!=(3,) or not np.allclose(mat,[46500,12500,4750],rtol=0,atol=1e-7):raise RuntimeError('Changed material anchor')
 if q.shape!=(26,) or sc.shape!=(26,) or np.min(sc)<=0:raise RuntimeError('Invalid 65V q or c scale')
 old=json.loads(g.read_text());assert old['stage']=='H5-C9G-B'
 cases=[]
 for reg,ids in PAIRS.items():
  for idx,(split,typ,dm,dq) in enumerate(DESIGN,1):
   cases.append(dict(job='C9H_%s_%02d'%('L' if reg=='inner_left' else 'R',idx),region=reg,split=split,
    experiment_type=typ,q_indices_0based=list(ids),normalized_shifts=list(dq),
    material_delta_fraction=dict(zip(['E1','E2','G12'],dm)),material_MPa=(mat*(1+np.asarray(dm))).tolist()))
 plan=dict(stage='H5-C9H-A',cases=cases,anchor_sha256=sha(anchor),nominal_material_MPa=mat.tolist(),
  G_plan_sha256=sha(g),counts={'TRAIN':12,'VAL':6,'TEST':6},locked_before_Abaqus=True,
  warning='H5C9G old TEST already inspected; only H5C9H TEST is untouched for this new learning experiment.')
 print('CHECK PASS: H plan has',len(cases),'cases, q pairs locked, all existing models protected')
 if a.stage=='check':return
 dest=root/OUT
 if dest.exists() and any(dest.iterdir()):raise RuntimeError('Protected plan output exists; preserve prior files: '+str(dest))
 dest.mkdir(parents=True,exist_ok=True)
 pf=dest/'H5C9H_plan.json';pf.write_text(json.dumps(plan,indent=2)+'\n')
 (dest/'H5C9H_plan.sha256').write_text(sha(pf)+'\n')
 fig,ax=plt.subplots(figsize=(9,5))
 symbols={'material_only':'o','q_only':'s','mixed':'^'}
 for typ in symbols:
  jj=[i for i,z in enumerate(DESIGN) if z[1]==typ]
  ax.scatter([DESIGN[i][3][0] for i in jj],[DESIGN[i][3][1] for i in jj],marker=symbols[typ],s=85,label=typ)
 ax.set(xlabel='q_a displacement shift (normalized)',ylabel='q_b displacement shift (normalized)',title='H5-C9H: factor-separated states, each region')
 ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(dest/'H5C9H_00_locked_q_design.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,4.8))
 x=np.arange(len(DESIGN))
 for j,name in enumerate(['E1','E2','G12']):ax.plot(x+1,[z[2][j]*100 for z in DESIGN],marker=['o','s','^'][j],label=name)
 ax.axvspan(9.5,12.5,color='gray',alpha=.1);ax.axhline(0,color='black',lw=.5)
 ax.set(xlabel='Case number per region (10–12 reserved TEST)',ylabel='Material fractional perturbation (%)',title='H5-C9H locked material changes');ax.legend();ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(dest/'H5C9H_00_locked_material_design.png',dpi=180);plt.close(fig)
 print('COPY to Windows ODBS\\H5C9H_plan: H5C9H_plan.json AND H5C9H_plan.sha256')
if __name__=='__main__':main()
