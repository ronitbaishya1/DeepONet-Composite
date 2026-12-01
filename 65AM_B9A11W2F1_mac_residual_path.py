#!/usr/bin/env python3
"""B9A11W2-F1: OFFLINE fixed-q B5->FEM path and modal correction diagnostic.

Read-only: existing 24 B9A9 H fields, saved original/trained B5 models,
B9A10L/K approximate force. FEM truth is used ONLY for offline diagnosis.
No modifications of checkpoints, boundary states, or training data.
"""
from __future__ import annotations
import argparse, csv, importlib, json, sys
from pathlib import Path
import numpy as np

REGIONS=(('inner_left','L'),('inner_right','R'))
BASE='65AM_B9A11W2F1_residual_path'

def cosine(a,b):
    a=np.asarray(a,float).reshape(-1); b=np.asarray(b,float).reshape(-1)
    n=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/n) if n>1e-25 else None

def rms(a): return float(np.sqrt(np.mean(np.asarray(a,float)**2)))

def csv_write(path,rows):
    if not rows: raise RuntimeError('Empty data: '+str(path))
    keys=list(rows[0]);
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def oracle(u, ref, V, boundary, cap):
    target=np.asarray(ref-u,float)
    M=V[:,~boundary,:].reshape(len(V),-1).T
    alpha=np.linalg.lstsq(M,target[~boundary].reshape(-1),rcond=None)[0]
    delta=np.einsum('k,kij->ij',alpha,V)
    delta[boundary]=0
    if rms(delta)>cap: delta*=cap/rms(delta)
    return delta

def loss(f,bc,scale): return .5*(np.linalg.norm(f[~bc])/scale)**2

def selftest():
    n=10;bc=np.zeros(n,bool);bc[[0,-1]]=True
    V=np.zeros((2,n,3));V[0,1:-1,0]=1.;V[1,1:-1,1]=2.
    e=.5*V[0]*1e-5+.2*V[1]*1e-5
    a=oracle(np.zeros_like(e),e,V,bc,1e-4)
    assert np.linalg.norm(a-e)<1e-18
    assert cosine(a,e)>.99999999
    assert cosine(-a,e)<-.99999999
    b=oracle(np.zeros_like(e),e,V,bc,1e-6)
    assert rms(b)<=1e-6*(1+1e-10) and np.all(b[bc]==0)
    def simple_f(u):return 2*(u-e)
    assert loss(simple_f(e),bc,1.)<loss(simple_f(np.zeros_like(e)),bc,1.)
    print('B9A11W2F1 SELFTEST PASS | oracle cap | cosine | residual path')

def run(args,write):
    root=Path(args.project).expanduser().resolve()
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    W0=importlib.import_module('65AM_B9A11W0_weak_form_gate')
    W2=importlib.import_module('65AM_B9A11W2_guarded_equilibrium_refinement')
    ctx=W0.context(root,args);ctx['root']=root;H=ctx['H']
    paths=[];cases=[];mode_rows=[]
    with np.load(root/W0.H_PATH,allow_pickle=False) as z:
        for region,letter in REGIONS:
            d=ctx['data'][region];kdt=d['cKDTree'](d['coords'])
            for i in range(args.cases):
                job=f'B9A9_{letter}{i+1:02d}'
                a=H.make_case(z,job)
                dist,mapping=kdt.query(a['X'],k=1)
                if float(np.max(dist))>2e-5 or len(np.unique(mapping))!=len(mapping):
                    raise RuntimeError('Node map mismatch '+job)
                bc=H.boundary(a['X']);uref=np.asarray(a['U'],float)
                if np.max(np.abs(d['lift'][i][mapping][bc]-uref[bc]))>args.bc_tolerance_mm:
                    raise RuntimeError('Interface q mismatch '+job)
                f=W2.force_model_fem_and_b5(ctx,a,d['branch'][i,:3])
                check=W0.metrics(f(uref),a['RF'],bc)
                if check['force_gap_pct']>args.max_reference_force_pct or check['force_free_gap_pct']>args.max_reference_free_pct:
                    raise RuntimeError('FEM force-control gate FAILED '+job)
                scale=float(np.linalg.norm(np.asarray(a['RF'])[bc]))
                if scale<1e-10:raise RuntimeError('No FEM reaction scale')
                group=('material' if i<4 else 'interface' if i<8 else 'combined')
                for name,pred in [('original_B5',d['u0']),('trained_B5',d['u1'])]:
                    u=np.asarray(pred[i][mapping],float);e=uref-u
                    if np.max(np.abs(e[bc]))>args.bc_tolerance_mm:raise RuntimeError('B5 q mismatch')
                    V=W2.make_basis(d['d']['basis'],mapping,bc,args.modes)
                    fdirection=oracle(u,uref,V,bc,args.cap_rms_mm)
                    corrected,info=W2.refinement(u,V,bc,f,cap_mm=args.cap_rms_mm,
                        fd_mm=args.fd_mm,ridge=args.ridge,steps=1,min_rel_decrease=1e-4)
                    dp=corrected-u;ds=rms(u-uref)
                    # All paths below use TRUE FEM displacement and are OFFLINE ONLY.
                    samples=[]
                    for lam in np.linspace(0,1,args.path_points):
                        ff=f(u+float(lam)*e)
                        val=loss(ff,bc,scale)
                        samples.append(val)
                        paths.append(dict(job=job,region=region,group=group,model=name,
                            lam=float(lam),free_force_pct=100*np.linalg.norm(ff[~bc])/scale,
                            residual_energy=val,displacement_RMSE_to_FEM_mm=rms((1-lam)*e)))
                    h=1e-3
                    path_derivative=(loss(f(u+h*e),bc,scale)-loss(f(u-h*e),bc,scale))/(2*h)
                    # Project residual-gradient onto the EXACT SAME W2 mode basis.
                    J=W2.numerical_force_jacobian(f,u,V,bc,args.fd_mm)
                    grad=J.T@f(u)[~bc].reshape(-1)/scale**2
                    # Use a Euclidean-norm-corrected modal steepest-descent direction.
                    A=V[:,~bc].reshape(len(V),-1).T
                    metric=A.T@A
                    alpha=-np.linalg.solve(metric+1e-8*np.trace(metric)/len(V)*np.eye(len(V)),grad)
                    descent=np.einsum('k,kij->ij',alpha,V)
                    descent[bc]=0
                    path_improv=100*(samples[-1]/samples[0]-1) if samples[0]>0 else 0
                    cases.append(dict(job=job,region=region,group=group,model=name,
                        path_start_free_pct=100*np.sqrt(2*samples[0]),path_end_free_pct=100*np.sqrt(2*samples[-1]),
                        path_residual_change_pct=path_improv,path_initial_d_energy_d_lambda=path_derivative,
                        path_monotone_decreasing=bool(all(np.diff(samples)<1e-12)),
                        true_U_error_RMSE_mm=ds,modal_span_error_fraction=float(
                            np.linalg.norm((oracle(u,uref,V,bc,1e9))[~bc]) /
                            max(np.linalg.norm(e[~bc]),1e-20)),
                        physics_cosine=cosine(dp,e),descent_cosine=cosine(descent,e),
                        oracle_cosine=cosine(fdirection,e),
                        physics_U_change_pct=100*(rms(corrected-uref)/ds-1),
                        oracle_U_change_pct=100*(rms(u+fdirection-uref)/ds-1),
                        physics_correction_rms_mm=rms(dp),oracle_correction_rms_mm=rms(fdirection),
                        physics_accepted_steps=int(info['accepted_steps'])))
                    mode_rows.append(dict(job=job,region=region,group=group,model=name,
                        gradient_norm=float(np.linalg.norm(grad)),modal_gram_condition=float(np.linalg.cond(metric)),
                        modal_gradient_dot_oracle=float(np.dot(grad,np.linalg.lstsq(A,e[~bc].reshape(-1),rcond=None)[0]))))
                print('F1',job,'complete',flush=True)
    if not write:
        print('B9A11W2F1 CHECK PASS | reference gate, B5 mapping, two models')
        return
    out=root/'results'/BASE/args.tag
    if out.exists():raise FileExistsError('Use new --tag; refusing overwrite '+str(out))
    out.mkdir(parents=True)
    csv_write(out/'B9A11W2F1_path_samples.csv',paths)
    csv_write(out/'B9A11W2F1_case_diagnostics.csv',cases)
    csv_write(out/'B9A11W2F1_modal_gradients.csv',mode_rows)
    summary={'stage':'B9A11W2-F1','off_line_FEM_oracle_only':True,
        'candidate_force':'B9A10L/K approximate NOT Abaqus exact',
        'fixed_prescribed_q':True,'cases_per_region':args.cases,'models':2,
        'n_case_model_combinations':len(cases),'path_points':args.path_points,
        'n_path_residual_decreases':int(sum(q['path_residual_change_pct']<0 for q in cases)),
        'n_wrong_physics_direction':int(sum(q['physics_cosine'] is not None and q['physics_cosine']<0 for q in cases)),
        'regions':{}}
    for region,_ in REGIONS:
        summary['regions'][region]={}
        for group in ['material','interface','combined']:
            rr=[q for q in cases if q['region']==region and q['group']==group]
            if rr:
                summary['regions'][region][group]={
                    'n':len(rr),'mean_path_residual_change_pct':float(np.mean([v['path_residual_change_pct'] for v in rr])),
                    'median_physics_cosine':float(np.median([v['physics_cosine'] for v in rr if v['physics_cosine'] is not None])),
                    'median_descent_cosine':float(np.median([v['descent_cosine'] for v in rr if v['descent_cosine'] is not None])),
                    'mean_physics_U_change_pct':float(np.mean([v['physics_U_change_pct'] for v in rr])),
                    'mean_oracle_U_change_pct':float(np.mean([v['oracle_U_change_pct'] for v in rr]))}
    (out/'B9A11W2F1_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for ax,(region,_) in zip(axs,REGIONS):
        rr=[r for r in paths if r['region']==region]
        for group in ('material','interface','combined'):
            vals=[]
            for lam in np.linspace(0,1,args.path_points):
                ss=[r['free_force_pct'] for r in rr if r['lam']==float(lam) and (('material' if int(r['job'][-2:])<=4 else 'interface' if int(r['job'][-2:])<=8 else 'combined')==group)]
                vals.append(float(np.median(ss)) if ss else np.nan)
            if np.isfinite(vals).any():ax.plot(np.linspace(0,1,args.path_points),vals,marker='.',label=group)
        ax.set_title(region);ax.set_xlabel('lambda: B5 (0) -> FEM (1)');ax.set_ylabel('Free-node residual / FEM reaction norm (%)');ax.legend()
    fig.suptitle('W2F1 OFFLINE FEM-truth residual path | approximate force law')
    fig.tight_layout();fig.savefig(out/'B9A11W2F1_residual_path.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for ax,(region,_) in zip(axs,REGIONS):
        for group,marker in [('material','o'),('interface','s'),('combined','^')]:
            ss=[r for r in cases if r['region']==region and r['group']==group]
            ax.scatter([r['oracle_U_change_pct'] for r in ss],
                       [r['physics_U_change_pct'] for r in ss],label=group,alpha=.72,marker=marker)
        ax.axhline(0,color='gray',lw=.8);ax.axvline(0,color='gray',lw=.8)
        ax.set_title(region);ax.set_xlabel('FEM oracle displacement error change (%)');ax.set_ylabel('Physics correction error change (%)');ax.legend()
    fig.suptitle('W2F1 fixed-mode / fixed-cap comparison | oracle is NOT deployable')
    fig.tight_layout();fig.savefig(out/'B9A11W2F1_oracle_physics.png',dpi=170);plt.close(fig)
    print('F1 DONE',out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['selftest','check','run'],required=True)
    p.add_argument('--project',default='.')
    p.add_argument('--candidate-tag',default='pilot01')
    p.add_argument('--tag',default='audit01')
    p.add_argument('--cases',type=int,default=12)
    p.add_argument('--modes',type=int,default=6)
    p.add_argument('--cap-rms-mm',type=float,default=5e-6)
    p.add_argument('--fd-mm',type=float,default=1e-6)
    p.add_argument('--ridge',type=float,default=1e-4)
    p.add_argument('--path-points',type=int,default=9)
    p.add_argument('--bc-tolerance-mm',type=float,default=2e-6)
    p.add_argument('--max-reference-force-pct',type=float,default=.5)
    p.add_argument('--max-reference-free-pct',type=float,default=.5)
    a=p.parse_args()
    if a.stage=='selftest':selftest();return
    if not(1<=a.cases<=12 and 1<=a.modes<=12 and a.path_points>=3 and a.cap_rms_mm>0):p.error('Invalid settings')
    run(a, a.stage=='run')
if __name__=='__main__':main()
