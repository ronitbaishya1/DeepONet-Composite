#!/usr/bin/env python3
"""B9A11W2-H1/H2: Galerkin robustness sweep on ORIGINAL B9A9 DEVELOPMENT cases.

No new FEM runs, no checkpoint edits, no GitHub writes. FEM truth is used only
AFTER computing corrections for evaluation. NOT an independent validation or
permission to deploy the approximated B9A10L/K C3D8R force law in coupled solves.

H1 varies correction RMS cap with fd and ridge held fixed.
H2 separately varies central-FD step or dimensionless ridge coefficient.
The same six B5 displacement modes and fixed interface q are used throughout.
"""
from __future__ import annotations
import argparse, csv, importlib, json, math, sys
from pathlib import Path
import numpy as np

REGIONS=(('inner_left','L'),('inner_right','R'))
MODELS=(('original_B5','u0'),('trained_B5','u1'))
ROOT_OUTPUT='65AM_B9A11W2H_galerkin_robustness'


def rms(a):
    a=np.asarray(a,float)
    return float(np.sqrt(np.mean(a*a)))


def rel(after,before):
    return 100.*(float(after)/float(before)-1.) if before>1e-30 else None


def csv_save(p,rows):
    if not rows: raise RuntimeError('Refusing empty CSV '+str(p))
    with p.open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def distinct_configs(a):
    """One factor at a time; baseline appears only once."""
    nominal=(a.cap_rms_mm,a.fd_mm,a.ridge)
    vals=[('reference',*nominal)]
    for var,options in [('cap',a.caps),('fd',a.fds),('ridge',a.ridges)]:
        for v in options:
            p=list(nominal)
            p[{'cap':0,'fd':1,'ridge':2}[var]]=v
            if (p[0],p[1],p[2])==nominal:continue
            vals.append((var,*p))
    seen=set();out=[]
    for group,cap,fd,ridge in vals:
        key=(cap,fd,ridge)
        if key in seen:continue
        seen.add(key);out.append(dict(sweep=group,cap_rms_mm=cap,fd_mm=fd,ridge=ridge,
                                    config_id=f'cap{cap:.2e}_fd{fd:.2e}_r{ridge:.2e}'))
    return out


def orthobasis(V,bc):
    V=np.asarray(V,float)
    A=V[:,~bc,:].reshape(len(V),-1).T
    Q,R=np.linalg.qr(A,mode='reduced')
    singular=np.linalg.svd(R,compute_uv=False)
    if singular[-1]<max(singular[0],1.)*1e-10:
        raise RuntimeError('Linearly dependent correction modes')
    return Q,R


def fixed_q_delta(Q,bc,shape,coeff,cap):
    d=np.zeros(shape,float)
    d[~bc]=(Q@coeff).reshape((-1,3))
    size=rms(d)
    if size>cap:d*=cap/size
    return d


def galerkin(r,J,V,bc,cap,ridge):
    """No FEM truth allowed here; one linearized Galerkin update with RMS cap."""
    Q,R=orthobasis(V,bc)
    KQ=np.linalg.solve(R.T,J.T).T
    Kg=Q.T@KQ
    s=np.linalg.svd(Kg,compute_uv=False)
    if s[-1]<1e-14 or not np.isfinite(s).all():
        raise RuntimeError('Bad reduced stiffness spectrum')
    reg=ridge*max(np.linalg.norm(Kg,2),1e-20)
    coef=np.linalg.solve(Kg+reg*np.eye(len(V)),-Q.T@r)
    d=fixed_q_delta(Q,bc,(len(bc),3),coef,cap)
    sym=(Kg+Kg.T)*.5
    eig=np.linalg.eigvalsh(sym)
    info=dict(reduced_condition=float(s[0]/s[-1]),
              reduced_skew=float(np.linalg.norm(Kg-Kg.T)/max(np.linalg.norm(Kg),1e-30)),
              sym_eig_min=float(eig[0]),sym_eig_max=float(eig[-1]),
              correction_cap_active=bool(rms(d)>=cap*(1.-1e-5)),
              correction_rms_mm=rms(d))
    return d,info


def finite_difference(force,u,V,bc,step):
    cols=[]
    for mode in V:
        up=force(u+step*mode)
        um=force(u-step*mode)
        cols.append(((up-um)/(2.*step))[~bc].reshape(-1))
    J=np.stack(cols,axis=1)
    if not np.isfinite(J).all():raise RuntimeError('Nonfinite finite-difference Jacobian')
    return J


def parse_floats(s,label):
    try:nums=[float(x.strip()) for x in s.split(',')]
    except ValueError as exc:raise argparse.ArgumentTypeError(label+' requires comma-separated floats') from exc
    if not nums or any(not np.isfinite(v) or v<=0 for v in nums):
        raise argparse.ArgumentTypeError(label+' expects positive finite floats')
    return nums


def selftest():
    rng=np.random.default_rng(2210)
    n=8;bc=np.zeros(n,bool);bc[[0,-1]]=True
    V=np.zeros((3,n,3))
    V[0,1:-1,0]=1
    V[1,1:-1,1]=1
    V[2,1:-1,2]=1
    K=np.diag(np.linspace(2.,8.,n*3))
    target=V[0]*3e-6-V[1]*4e-6+V[2]*1e-6
    def force(u):return (K@(u-target).reshape(-1)).reshape(n,3)
    u=np.zeros_like(target)
    J=finite_difference(force,u,V,bc,1e-6)
    r=force(u)[~bc].reshape(-1)
    d,info=galerkin(r,J,V,bc,1e-4,1e-9)
    assert rms(target-d)<rms(target)*1e-6
    assert info['sym_eig_min']>0 and not info['correction_cap_active']
    d2,i2=galerkin(r,J,V,bc,1e-7,1e-9)
    assert rms(d2)<=1.000001e-7 and i2['correction_cap_active']
    assert np.all(d2[bc]==0)
    class Test:pass
    a=Test();a.cap_rms_mm=5e-6;a.fd_mm=1e-6;a.ridge=1e-4
    a.caps=[2.5e-6,5e-6,1e-5];a.fds=[5e-7,1e-6,2e-6];a.ridges=[1e-6,1e-4,1e-2]
    cfg=distinct_configs(a)
    assert len(cfg)==7
    assert np.allclose(finite_difference(force,u,V,bc,5e-7),J,rtol=1e-8,atol=1e-6)
    print('B9A11W2H SELFTEST PASS | fixed q | Galerkin | cap | FD cache | 7 OAT configs')


def run(args,write):
    root=Path(args.project).expanduser().resolve()
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    W0=importlib.import_module('65AM_B9A11W0_weak_form_gate')
    W2=importlib.import_module('65AM_B9A11W2_guarded_equilibrium_refinement')
    cfgs=distinct_configs(args)
    ctx=W0.context(root,args);ctx['root']=root
    H=ctx['H']
    rows=[];tangent=[];settings=[]
    with np.load(root/W0.H_PATH,allow_pickle=False) as z:
        for region,letter in REGIONS:
            d=ctx['data'][region]
            tree=d['cKDTree'](d['coords'])
            for i in range(args.cases):
                job=f'B9A9_{letter}{i+1:02d}'
                group='material' if i<4 else 'interface' if i<8 else 'combined'
                fem=H.make_case(z,job)
                dist,mapping=tree.query(fem['X'],k=1)
                if np.max(dist)>2e-5 or len(np.unique(mapping))!=len(mapping):
                    raise RuntimeError('Bad FEM/B5 node match '+job)
                bc=H.boundary(fem['X']);uf=np.asarray(fem['U'],float)
                if np.max(np.abs(d['lift'][i][mapping][bc]-uf[bc]))>args.bc_tolerance_mm:
                    raise RuntimeError('Mismatch between FEM and B5 prescribed q '+job)
                force=W2.force_model_fem_and_b5(ctx,fem,d['branch'][i,:3])
                screen=W0.metrics(force(uf),fem['RF'],bc)
                if (screen['force_gap_pct']>args.max_reference_force_pct or
                    screen['force_free_gap_pct']>args.max_reference_free_pct):
                    raise RuntimeError('Failed FEM force reference control '+job)
                ref=[];scales=[]
                for face in W0.FACES[letter]:
                    fv,fs=H.pca_force(fem,fem['RF'],ctx['anchor'],face)
                    ref.extend(np.asarray(fv).reshape(-1));scales.extend(np.broadcast_to(fs,np.asarray(fv).shape).reshape(-1))
                ref=np.asarray(ref,float)/np.asarray(scales,float)
                for model,key in MODELS:
                    u=np.asarray(d[key][i][mapping],float)
                    if np.max(np.abs(u[bc]-uf[bc]))>args.bc_tolerance_mm:
                        raise RuntimeError('B5 changed fixed q '+job+' '+model)
                    V=W2.make_basis(d['d']['basis'],mapping,bc,args.modes)
                    Q,R=orthobasis(V,bc)
                    f0=force(u);r=f0[~bc].reshape(-1)
                    before_U=rms(u-uf)
                    before_force=float(np.linalg.norm(r))
                    before_int=[]
                    for face in W0.FACES[letter]:
                        fv,fs=H.pca_force(fem,f0,ctx['anchor'],face)
                        before_int.extend((np.asarray(fv)/np.asarray(fs)).reshape(-1))
                    before_int=rms(np.asarray(before_int)-ref)
                    jacobians={}
                    for fd in sorted(set(float(c['fd_mm']) for c in cfgs)):
                        jacobians[fd]=finite_difference(force,u,V,bc,fd)
                    J0=jacobians[float(args.fd_mm)]
                    for fd,J in jacobians.items():
                        tangent.append(dict(job=job,region=region,group=group,model=model,fd_mm=fd,
                            relative_J_change_from_reference=float(np.linalg.norm(J-J0)/max(np.linalg.norm(J0),1e-30)),
                            reference_fd_mm=args.fd_mm))
                    for config in cfgs:
                        J=jacobians[float(config['fd_mm'])]
                        delta,info=galerkin(r,J,V,bc,config['cap_rms_mm'],config['ridge'])
                        if np.max(abs(delta[bc]))>args.q_tolerance_mm:
                            raise RuntimeError('Correction altered prescribed q')
                        pred=u+delta
                        fc=force(pred)
                        afterint=[]
                        for face in W0.FACES[letter]:
                            fv,fs=H.pca_force(fem,fc,ctx['anchor'],face)
                            afterint.extend((np.asarray(fv)/np.asarray(fs)).reshape(-1))
                        after_U=rms(pred-uf)
                        after_force=float(np.linalg.norm(fc[~bc]))
                        after_int=rms(np.asarray(afterint)-ref)
                        rows.append(dict(job=job,region=region,group=group,model=model,
                            config_id=config['config_id'],sweep=config['sweep'],
                            cap_rms_mm=config['cap_rms_mm'],fd_mm=config['fd_mm'],ridge=config['ridge'],
                            reference_free_force_pct=screen['force_free_gap_pct'],
                            baseline_U_RMSE_mm=before_U,after_U_RMSE_mm=after_U,
                            U_error_change_pct=rel(after_U,before_U),
                            baseline_interface_RMS=before_int,after_interface_RMS=after_int,
                            interface_error_change_pct=rel(after_int,before_int),
                            force_residual_change_pct=rel(after_force,before_force),
                            fixed_interface_preserved=True,correction_rms_mm=info['correction_rms_mm'],
                            cap_active=info['correction_cap_active'],
                            reduced_condition=info['reduced_condition'],
                            reduced_skew=info['reduced_skew'],
                            reduced_sym_eigen_min=info['sym_eig_min'],
                            both_improve=bool(after_U<before_U and after_int<before_int),
                            worse_U=bool(after_U>before_U),worse_interface=bool(after_int>before_int)))
                    print('W2H',job,model,'done',flush=True)
    if not write:
        print('B9A11W2H CHECK PASS | local checkpoints, FEM controls, both regions, fixed q')
        return
    dest=root/'results'/ROOT_OUTPUT/args.tag
    if dest.exists():raise FileExistsError('Output exists: use a new --tag: '+str(dest))
    dest.mkdir(parents=True)
    csv_save(dest/'B9A11W2H_case_sweep.csv',rows)
    csv_save(dest/'B9A11W2H_FD_jacobian_stability.csv',tangent)
    for config in cfgs:
        for region,_ in REGIONS:
            for group in ('material','interface','combined'):
                sel=[r for r in rows if r['config_id']==config['config_id'] and r['region']==region and r['group']==group]
                if not sel:continue
                settings.append(dict(**config,region=region,group=group,n=len(sel),
                    mean_U_error_change_pct=float(np.mean([r['U_error_change_pct'] for r in sel])),
                    median_U_error_change_pct=float(np.median([r['U_error_change_pct'] for r in sel])),
                    mean_interface_error_change_pct=float(np.mean([r['interface_error_change_pct'] for r in sel])),
                    mean_residual_change_pct=float(np.mean([r['force_residual_change_pct'] for r in sel])),
                    n_worse_U=sum(r['worse_U'] for r in sel),
                    n_worse_interface=sum(r['worse_interface'] for r in sel),
                    n_better_both=sum(r['both_improve'] for r in sel),
                    n_cap_active=sum(r['cap_active'] for r in sel)))
    csv_save(dest/'B9A11W2H_group_summary.csv',settings)
    summary=dict(stage='B9A11W2-H1/H2',status='DEVELOPMENT ONLY, NOT HOLDOUT',fixed_q=True,
                 force_law='B9A10L/K approximate; not Abaqus-exact',
                 no_model_or_GitHub_changes=True,
                 run_settings=dict(cases_per_region=args.cases,models=list(dict(MODELS)),modes=args.modes,
                    configs=cfgs,candidate_tag=args.candidate_tag),
                 n_unique_fem_cases=2*args.cases,n_case_model=2*args.cases*2,
                 n_configs=len(cfgs),n_rows=len(rows),
                 independent_validation_performed=False,
                 reference_config=cfgs[0],
                 warning='Pick a future candidate only after reviewing development results. Freeze BEFORE new independent FEM cases. Do not call current cases holdout.')
    (dest/'B9A11W2H_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for xvar,which,filelabel in [('cap_rms_mm','cap','caps'),('fd_mm','fd','finite_difference'),('ridge','ridge','regularization')]:
        selection=[c for c in cfgs if c['sweep'] in ('reference',which)]
        fig,ax=plt.subplots(figsize=(9,5))
        for region,_ in REGIONS:
            for group in ('material','interface','combined'):
                xx=[];yy=[]
                for c in selection:
                    matches=[r for r in settings if r['region']==region and r['group']==group and r['config_id']==c['config_id']]
                    if matches:
                        xx.append(float(c[xvar]));yy.append(matches[0]['mean_U_error_change_pct'])
                if xx:ax.plot(xx,yy,marker='o',label=region+' '+group)
        ax.axhline(0,lw=.9,color='gray');ax.set_xscale('log')
        ax.set_xlabel(xvar);ax.set_ylabel('Mean FEM displacement RMSE change (%) | negative improves')
        ax.set_title('W2H | one-factor-at-a-time '+filelabel+' sensitivity (development)')
        ax.legend(fontsize=8,ncol=2);fig.tight_layout()
        fig.savefig(dest/f'B9A11W2H_{filelabel}_U.png',dpi=170);plt.close(fig)
    # case-level delta versus FEM reference: checks interface force regressions, not only average U
    fig,ax=plt.subplots(figsize=(8,6))
    for region,_ in REGIONS:
        subset=[r for r in rows if r['region']==region and r['sweep']=='reference']
        ax.scatter([r['U_error_change_pct'] for r in subset],
                   [r['interface_error_change_pct'] for r in subset],alpha=.8,s=26,label=region)
    ax.axhline(0,color='gray',lw=.9);ax.axvline(0,color='gray',lw=.9)
    ax.set_xlabel('FEM displacement RMSE change (%)');ax.set_ylabel('Abaqus interface-force error change (%)')
    ax.set_title('W2H reference Galerkin | lower-left better | development only')
    ax.legend();fig.tight_layout();fig.savefig(dest/'B9A11W2H_reference_tradeoff.png',dpi=170);plt.close(fig)
    print('B9A11W2H DONE:',dest)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('selftest','check','run'),required=True)
    p.add_argument('--project',default='.')
    p.add_argument('--tag',default='pilot01')
    p.add_argument('--candidate-tag',default='pilot01')
    p.add_argument('--cases',type=int,default=4)
    p.add_argument('--modes',type=int,default=6)
    p.add_argument('--cap-rms-mm',type=float,default=5e-6)
    p.add_argument('--fd-mm',type=float,default=1e-6)
    p.add_argument('--ridge',type=float,default=1e-4)
    p.add_argument('--caps',type=lambda s:parse_floats(s,'--caps'),default=[2.5e-6,5e-6,1e-5])
    p.add_argument('--fds',type=lambda s:parse_floats(s,'--fds'),default=[5e-7,1e-6,2e-6])
    p.add_argument('--ridges',type=lambda s:parse_floats(s,'--ridges'),default=[1e-6,1e-4,1e-2])
    p.add_argument('--bc-tolerance-mm',type=float,default=2e-4)
    p.add_argument('--q-tolerance-mm',type=float,default=1e-8)
    p.add_argument('--max-reference-force-pct',type=float,default=.5)
    p.add_argument('--max-reference-free-pct',type=float,default=.5)
    a=p.parse_args()
    if a.stage=='selftest':selftest();return
    nums=[a.cap_rms_mm,a.fd_mm,a.ridge,a.bc_tolerance_mm,a.q_tolerance_mm]
    if not 1<=a.cases<=12 or not 1<=a.modes<=24 or any(not np.isfinite(x) or x<=0 for x in nums):
        p.error('Invalid cases/modes/numerical settings')
    if min(a.caps)<=0 or min(a.fds)<=0 or min(a.ridges)<=0:p.error('Nonpositive sweep parameter')
    run(a,a.stage=='run')

if __name__=='__main__':main()
