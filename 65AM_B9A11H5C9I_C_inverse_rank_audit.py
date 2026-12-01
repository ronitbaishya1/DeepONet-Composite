#!/usr/bin/env python3
"""H5-C9I-C: structural identifiability of existing two-mode material-offset SPD only.

Not a full 9-property or seven-region material inverse.  No synthetic 'correct'
parameter recovery is claimed.  Sensitivity columns are w.r.t. fractional E1,E2,G12.
"""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
PARAMETERS=['E1','E2','G12']

def audit(doc):
    mats=[]
    for reg in ['inner_left','inner_right']:
        p=np.asarray(doc['candidate_parameters'][reg]['Material-offset SPD'],float)
        if p.shape!=(20,):raise ValueError('Missing / invalid 20-parameter C9H model')
        J=np.column_stack([p[2+2*j:4+2*j]/.05 for j in range(3)])
        mats.append(J)
    J=np.vstack(mats)
    ss=np.linalg.svd(J,compute_uv=False)
    tol=max(J.shape)*np.finfo(float).eps*max(ss)
    rank=int((ss>tol).sum())
    return J,ss,rank

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=('selftest','check','run'));ap.add_argument('--project',default='.')
    a=ap.parse_args()
    if a.stage=='selftest':
        p=np.zeros(20);p[2:8]=[.01,.03,-.01,.02,.01,-.02]
        doc={'candidate_parameters':{r:{'Material-offset SPD':p.tolist()} for r in ['inner_left','inner_right']}}
        J,s,k=audit(doc);assert J.shape==(4,3) and k<=2
        print('SELFTEST PASS: four force measurements, three-property Jacobian rank audit');return
    root=Path(a.project).resolve();src=root/BASE/'h_conditioned_interface01/H5C9H_models_and_selector.json'
    if not src.is_file():raise FileNotFoundError('Missing '+str(src))
    J,s,k=audit(json.loads(src.read_text()))
    print('CHECK PASS: sensitivity matrix shape',J.shape,'rank',k,'singular values',s)
    print('IMPORTANT: other six orthotropic parameters are absent from this local surrogate')
    if a.stage=='check':return
    out=root/BASE/'i_inverse_rank_audit01'
    if out.exists() and any(out.iterdir()):raise RuntimeError('Protected output exists: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(7,4));im=ax.imshow(J,cmap='coolwarm',aspect='auto');fig.colorbar(im,ax=ax,label='N mm per unit fractional property')
    ax.set_xticks(range(3),PARAMETERS);ax.set_yticks(range(4),['L q5','L q6','R q14','R q15'])
    ax.set_title('Local 2-mode interface force sensitivity (NOT full-beam)');fig.tight_layout();fig.savefig(out/'H5C9I_C_01_material_sensitivity.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.semilogy(range(1,len(s)+1),s,'o-')
    ax.set(xlabel='Singular-value index',ylabel='Singular value (N mm)',title='Three-property local identifiability audit');ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'H5C9I_C_02_singular_values.png',dpi=180);plt.close(fig)
    (out/'H5C9I_C_summary.json').write_text(json.dumps({'stage':'H5-C9I-C','current_parameter_columns':PARAMETERS,
       'measurement_rows':['left q5','left q6','right q14','right q15'],
       'local_jacobian':J.tolist(),'rank_three':k,'singular_values':s.tolist(),
       'nine_property_identification_supported':False,
       'reason':'Current reduced model varies only E1, E2, G12 and observes four selected generalized forces; needs full hybrid multi-load data and nine-parameter FEM sensitivities.'},indent=2)+'\n')
    print('Saved '+str(out))
if __name__=='__main__':main()
