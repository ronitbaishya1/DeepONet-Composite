#!/usr/bin/env python3
"""H5-C9I-A2: reference safeguarded equilibrium solver for two-mode interfaces.

The REAL FE-side callback MUST be wired into the seven-region solver before claiming
real hybrid convergence. The `run` demonstration uses a synthetic conservative FE
side for algorithm self-verification; it is NOT Abaqus or seven-region evidence.
Use the learned C9H material-offset interface model without retraining.
"""
import argparse, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path('results/65AM_B9_coupled_feasibility/B9A11H5C9')
QREF=.08

def learned_material_offset(p,m):
    p=np.asarray(p,float)
    if p.shape!=(20,):raise ValueError('Expected H5C9H 20-parameter model')
    m=np.asarray(m,float)
    if m.shape!=(3,):raise ValueError('m = fractional E1 E2 G12 changes')
    b=p[:2].copy()
    for j in range(3): b+=p[2+2*j:4+2*j]*m[j]/.05
    k=p[8:11]/QREF
    K=np.array([[k[0],k[1]],[k[1],k[2]]],dtype=float)
    eig=np.linalg.eigvalsh(K)
    if eig.min()<=0 or not np.allclose(K,K.T,atol=1e-12):raise ValueError('Learned physical tangent is not SPD')
    return b,K

def safeguarded_solve(fe_callback,b,K,q_start,tol=1e-10,max_iter=50,min_alpha=1/4096):
    """Solve FE_force(q) + b + K@q = 0; callback returns FE_force and FE_tangent.

    This does not silently switch physical models. Backtracking checks the SAME
    coupled residual; a failed search signals need for an external FE correction.
    """
    q=np.array(q_start,dtype=float)
    if q.shape!=(2,):raise ValueError('Two-mode q required')
    hist=[];norm0=None
    for iteration in range(max_iter):
        gf,Kf=fe_callback(q)
        gf=np.asarray(gf,float);Kf=np.asarray(Kf,float)
        if gf.shape!=(2,) or Kf.shape!=(2,2):raise ValueError('Bad FE callback shapes')
        r=gf+b+K@q;nr=float(np.linalg.norm(r))
        if norm0 is None:norm0=max(nr,1.e-30)
        if nr <= tol*max(1.,norm0):
            hist.append(dict(iter=iteration,residual=nr,alpha=0.,min_symmetric_eig=float(np.linalg.eigvalsh(.5*(Kf+Kf.T)+K).min())))
            return q,hist
        A=Kf+K
        sym=.5*(A+A.T)
        eig=np.linalg.eigvalsh(sym)
        # Quasi-Newton correction: regularize negative/near-zero directions.
        lam=max(0.,1.e-10-float(eig.min()))
        step=np.linalg.solve(A+lam*np.eye(2),-r)
        if not np.isfinite(step).all():raise RuntimeError('Nonfinite coupling step')
        alpha=1.
        while alpha >= min_alpha:
            trial=q+alpha*step
            gtrial,_=fe_callback(trial)
            rt=np.asarray(gtrial)+b+K@trial
            if float(np.linalg.norm(rt)) <= (1.-1.e-4*alpha)*nr:
                hist.append(dict(iter=iteration,residual=nr,alpha=alpha,min_symmetric_eig=float(eig.min())))
                q=trial;break
            alpha*=.5
        else:
            raise RuntimeError('Rejected all steps: request full FE interface correction; do not silently switch the force law')
    raise RuntimeError('Coupling did not converge under iteration limit; request FE correction')

def synthetic_fe_factory(reg,b):
    # Algorithm test ONLY: an illustrative nonlinear convex outer structure.
    Kfe=np.diag([.004,.0008]) if reg=='inner_left' else np.diag([.012,.0014])
    desired=np.array([.018,-.012])
    alpha=.015
    external=b+Kfe@desired+alpha*desired**3
    def evaluate(q):
        q=np.asarray(q)
        return Kfe@q+alpha*q**3-external, Kfe+np.diag(3*alpha*q**2)
    return evaluate

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',required=True,choices=('selftest','check','run'));ap.add_argument('--project',default='.')
    a=ap.parse_args()
    if a.stage=='selftest':
        b=np.array([-0.2,-0.01]);K=np.diag([.005,.001]);f=synthetic_fe_factory('inner_left',b)
        q,h=safeguarded_solve(f,b,K,[0,0])
        assert np.linalg.norm(f(q)[0]+b+K@q)<1e-9
        print('SELFTEST PASS: residual-based safeguarded solve on synthetic conservative FE callback')
        return
    root=Path(a.project).resolve();p=root/BASE/'h_conditioned_interface01/H5C9H_models_and_selector.json'
    if not p.is_file():raise FileNotFoundError('Need existing H5C9H output: '+str(p))
    data=json.loads(p.read_text());model=data['candidate_parameters']
    for reg in ['inner_left','inner_right']:
        if 'Material-offset SPD' not in model[reg]:raise ValueError('H5C9H material-offset model missing '+reg)
        b,K=learned_material_offset(model[reg]['Material-offset SPD'],[0.,0.,0.])
        print(reg,': nominal local interface K eigenvalues =',np.linalg.eigvalsh(K))
    print('CHECK PASS: two measured-interface modes per region. FE callback is NOT connected to 65V.')
    if a.stage=='check':return
    out=root/BASE/'i_safeguarded_solver_demo01'
    if out.exists() and any(out.iterdir()):raise RuntimeError('Protected output exists: '+str(out))
    out.mkdir(parents=True,exist_ok=True)
    results={}
    fig,ax=plt.subplots(figsize=(8,5))
    for reg in ['inner_left','inner_right']:
        b,K=learned_material_offset(model[reg]['Material-offset SPD'],[0,0,0])
        callback=synthetic_fe_factory(reg,b)
        q,h=safeguarded_solve(callback,b,K,[0,0]);results[reg]={'q_final':q.tolist(),'iterations':len(h)-1,'residual_final':h[-1]['residual']}
        ax.semilogy([z['iter'] for z in h],[max(z['residual'],1e-16) for z in h],'o-',label=reg)
    ax.set(xlabel='Iteration',ylabel='Total interface-force residual (N mm)',title='Algorithm check only: synthetic outer FE callback (NOT real Abaqus)')
    ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(out/'H5C9I_A2_01_synthetic_residual.png',dpi=180);plt.close(fig)
    (out/'H5C9I_A2_summary.json').write_text(json.dumps({'scope':'SYNTHETIC coupling algorithm test, NOT seven-region FEM-NO convergence', 'results':results},indent=2)+'\n')
    print('Saved '+str(out))
if __name__=='__main__':main()
