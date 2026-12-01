#!/usr/bin/env python3
"""Step 02A: aligned orthotropic plane-stress DCB; synthetic interface unchanged.
K11 ply constants from R5F_B2B_nx144_K11_080.inp; local axes (X,-Z,Y).
No K11 fracture calibration, no Abaqus execution, no mixed-mode or NO coupling.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
import PF_CZM_01C_refinement as r
import PF_CZM_01_DCB as b
import matplotlib.pyplot as plt

# Abaqus engineering constants ordering; local material axes, not global axes.
K11=dict(E1=22506.9,E2=10810.,E3=10810.,nu12=.3,nu13=.3,nu23=.4,G12=6130.,G13=3239.5,G23=3100.)
E=b.P['E'];nu=b.P['nu'];G=E/(2*(1+nu))
ISO=dict(E1=E,E2=E,E3=E,nu12=nu,nu13=nu,nu23=nu,G12=G,G13=G,G23=G)
P=r.P.copy(); PEAK=r.PEAK

def compliance(p):
    # strain order [11,22,33,23,13,12], engineering shear
    e=np.array([p['E1'],p['E2'],p['E3']]); g=np.array([p['G23'],p['G13'],p['G12']])
    if min(e.min(),g.min())<=0:raise ValueError('Nonpositive moduli')
    S=np.diag(np.r_[1/e,1/g]);
    for i,j,key in ((0,1,'nu12'),(0,2,'nu13'),(1,2,'nu23')):S[i,j]=S[j,i]=-p[key]/e[i]
    if np.linalg.eigvalsh(S).min()<=0:raise ValueError('Non-SPD compliance')
    return S

def matrices(p):
    S=compliance(p); C=np.linalg.inv(S)
    # Global x = local 1, global y = local 3, global z = -local 2.
    # Plane stress: sigma_22=sigma_23=sigma_12=0 in material axes.
    a=[0,2,4]; o=[1,3,5]; C2=np.linalg.inv(S[np.ix_(a,a)])
    schur=C[np.ix_(a,a)]-C[np.ix_(a,o)]@np.linalg.solve(C[np.ix_(o,o)],C[np.ix_(o,a)])
    assert np.allclose(C2,schur,rtol=1e-12,atol=1e-9)
    return S,C,C2

def mesh(x,y,p,C):
    # Same mesh, interface and boundary conditions as 01C. Only bulk stiffness replaced.
    m=r.mesh(x,y,p);dx=np.diff(x);dy=np.diff(y);nx=len(dx);ny=len(dy)
    dofs=(2*m['cells'][...,None]+np.arange(2)).reshape(-1,8)
    sizes=np.c_[np.tile(dx,ny),np.repeat(dy,nx)];unique,inv=np.unique(np.round(sizes,12),axis=0,return_inverse=True)
    kes=[];sx=np.array([-1,1,1,-1]);sy=np.array([-1,-1,1,1])
    for a,c in unique:
        ke=np.zeros((8,8))
        for q in r.G:
            for s in r.G:
                gx=.25*sx*(1+sy*s)*2/a;gy=.25*sy*(1+sx*q)*2/c
                B=np.zeros((3,8));B[0,::2]=gx;B[1,1::2]=gy;B[2,::2]=gy;B[2,1::2]=gx
                ke+=B.T@C@B*a*c/4
        kes.append(2*p['width']*ke)
    m['kb']=coo_matrix((np.array(kes)[inv].reshape(-1),(np.repeat(dofs,8,axis=1).ravel(),np.tile(dofs,(1,8)).ravel())),shape=(m['nd'],m['nd'])).tocsr()
    return m

def verify():
    S,C,C2=matrices(ISO); target=E/(1-nu**2)*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
    assert np.allclose(C2,target,rtol=1e-12,atol=1e-9)
    x,y=r.axes(.125,False); old=r.mesh(x,y,P); new=mesh(x,y,P,C2)
    err=float(np.max(abs((old['kb']-new['kb']).data),initial=0));assert err<1e-8
    reports={}
    for name,p in [('ISO',ISO),('K11',K11)]:
        S,C,C2=matrices(p); rng=np.random.default_rng(11)
        stress=rng.normal(size=(10,6)); strain=stress@S.T
        inverse_error=float(np.max(abs(strain@C.T-stress)));assert inverse_error<1e-10
        # Constant strain patch energy: no interface; doubled half-domain.
        m=mesh(x,y,P,C2); eps=np.array([1e-4,-2e-4,3e-4]); X,Y=m['xy'].T
        u=np.column_stack((eps[0]*X+.5*eps[2]*Y,eps[1]*Y+.5*eps[2]*X)).ravel()
        exact=P['width']*P['L']*P['H']*(eps@C2@eps); actual=.5*u@(m['kb']@u)
        patch_error=abs(actual/exact-1);assert patch_error<1e-9
        reports[name]=dict(constants=p,S=S.tolist(),C3D=C.tolist(),C_plane_stress=C2.tolist(),min_eigenvalue_S=float(np.linalg.eigvalsh(S).min()),min_eigenvalue_C2=float(np.linalg.eigvalsh(C2).min()),stress_recovery_max_error=inverse_error,affine_patch_energy_relative_error=float(patch_error))
    return dict(isotropic_matrix_recovery_max_abs=err,materials=reports)

def run_el(p,h):
    t=time.perf_counter();x,y=r.axes(h,True);m=mesh(x,y,P,matrices(p)[2]);u,el,op=r.elastic(m,P)
    el.update(h_mm=h,elements_per_arm=len(m['cells']),elastic_time_s=time.perf_counter()-t)
    return m,u,el,op

def write_json(path,x):path.write_text(json.dumps(x,indent=2,allow_nan=False))
def run_nl(out,name,p,h,peak,steps):
    folder=out/'cases'/name;folder.mkdir(parents=True,exist_ok=True)
    ident=dict(material=p,h=h,peak=peak,steps=steps,interface=P,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),refine_sha256=hashlib.sha256(Path(r.__file__).read_bytes()).hexdigest(),base_sha256=hashlib.sha256(Path(b.__file__).read_bytes()).hexdigest())
    if (folder/'summary.json').exists():
        report=json.loads((folder/'summary.json').read_text());assert report['identity']==ident,'Use new output folder: changed case identity';assert (folder/'fields.npz').exists() and (folder/'history.csv').exists();print('REUSE',name,flush=True);return report
    m,u,el,op=run_el(p,h);loads=np.r_[np.linspace(0,peak,steps+1),np.linspace(peak,peak*.5,steps//6+1)[1:]]
    print(name,'onset',el['onset_mm'],'peak',peak,flush=True);t=time.perf_counter()
    rows,loss,state,up=r.nonlinear(m,P,loads,u,el,steps)
    f=np.array([v['force_N'] for v in rows]); w=np.array([v['external_work_Nmm'] for v in rows]);stored=np.array([v['stored_energy_Nmm'] for v in rows]);frac=np.array([v['fracture_energy_Nmm'] for v in rows]);idx=np.flatnonzero(loss[:steps+1].max(axis=1)>1e-4)
    report=dict(case=name,identity=ident,**el,first_loss_mm=float(loads[idx[0]]) if len(idx) else None,peak_force_N=float(f[:steps+1].max()),peak_loss=float(loss[steps].max()),max_d=float(state[steps].max()),hotspot_x_mm=float(m['qp'][np.argmax(loss[steps])]) if loss[steps].max()>0 else None,fracture_energy_Nmm=float(frac[steps]),min_damage_increment=float(np.diff(state,axis=0).min()),max_unloading_damage_change=float(np.max(abs(state[steps:]-state[steps]))),max_eq_N=max(v['equilibrium_residual_N'] for v in rows),max_damage_residual=max(v['damage_residual'] for v in rows),energy_error_fraction=float(np.max(abs(w-stored-frac))/max(np.max(abs(w)),1e-20)),runtime_s=time.perf_counter()-t)
    report['checks_pass']=bool(report['min_damage_increment']>=-1e-10 and report['max_eq_N']<2e-8 and report['max_damage_residual']<3e-6 and report['energy_error_fraction']<.005)
    b.csvout(folder/'history.csv',rows);np.savez_compressed(folder/'fields.npz',opening=loads,force=f,loss=loss,state=state,qp=m['qp'],interface_x=m['x'],xy=m['xy'],cells=m['cells'],u_peak=up,work=w,stored=stored,fracture=frac);write_json(folder/'summary.json',report);print('DONE',name,report['checks_pass'],flush=True);return report

def plots(out,checks,elastic,sensitivity,nls):
    d=out/'plots';d.mkdir(exist_ok=True)
    def save(fig,name):fig.tight_layout();fig.savefig(d/name,dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(9,4));
    for a,(k,v) in zip(ax,checks['materials'].items()):
        C=np.array(v['C_plane_stress'])/1000; im=a.imshow(C,vmin=0,vmax=25,cmap='viridis');a.set(xticks=range(3),yticks=range(3),xticklabels=['xx','yy','xy'],yticklabels=['xx','yy','xy'],title=k+' (GPa)');
        for i in range(3):
            for j in range(3):a.text(j,i,f'{C[i,j]:.2f}',ha='center',va='center',color='white' if C[i,j]<13 else 'black')
    save(fig,'01_constitutive_matrix.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for name in ['ISO','K11']:
        rows=[z for z in elastic if z['material']==name];ax[0].plot([z['h_mm'] for z in rows],[z['onset_mm'] for z in rows],'o-',label=name);ax[1].plot([z['h_mm'] for z in rows],[z['unit_force_N_per_mm'] for z in rows],'o-',label=name)
    for a,y in zip(ax,['Discrete PF onset (mm)','Intact stiffness (N/mm)']):a.set(xscale='log',xlabel='Minimum mesh size (mm)',ylabel=y);a.legend()
    save(fig,'02_elastic_mesh.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4)); keys=[z['parameter'] for z in sensitivity];ax[0].bar(keys,[z['onset_log_sensitivity'] for z in sensitivity]);ax[1].bar(keys,[z['stiffness_log_sensitivity'] for z in sensitivity]);ax[0].set_ylabel('d ln(onset)/d ln(parameter)');ax[1].set_ylabel('d ln(stiffness)/d ln(parameter)');save(fig,'03_material_sensitivity.png')
    if not nls:return
    fig,ax=plt.subplots(1,3,figsize=(13,4));
    for z in nls:
        with np.load(out/'cases'/z['case']/'fields.npz') as f:
            i=z['identity']['steps']; ax[0].plot(f['opening'],f['force'],label=z['case']);ax[1].plot(f['qp'],f['loss'][i],label=z['case']);ax[2].plot(f['interface_x'],f['state'][i],label=z['case'])
    for a,x,y in zip(ax,['Opening (mm)','Interface x (mm)','Interface x (mm)'],['Reaction (N)','Stiffness loss','Phase field d']):a.set(xlabel=x,ylabel=y);a.legend(fontsize=7)
    for a in ax[1:]:a.set_xlim(4,4.5)
    save(fig,'04_nonlinear_comparison.png')
    fig,ax=plt.subplots(1,2,figsize=(10,4));
    for z in nls:
        with np.load(out/'cases'/z['case']/'fields.npz') as f:
            x=f['interface_x'];i=z['identity']['steps'];ax[0].plot((x[:-1]+x[1:])/2,abs(np.diff(f['state'][i])/np.diff(x)),label=z['case']);ax[1].plot(np.arange(len(f['opening'])),f['work']-f['stored']-f['fracture'],label=z['case'])
    ax[0].set(xlim=(4,4.5),xlabel='Interface x (mm)',ylabel='|grad d| (1/mm)');ax[1].set(xlabel='Increment',ylabel='Work minus energy (N mm)')
    for a in ax:a.legend(fontsize=7)
    save(fig,'05_gradient_energy.png')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--study',choices=['check','elastic','all','fine'],default='all');ap.add_argument('--out',default='Results/PF_CZM_02A_orthotropic/demo01');ap.add_argument('--steps',type=int,default=120);a=ap.parse_args();assert a.steps>=20
    checks=verify();print('Isotropic recovery, SPD, stress recovery and patch energy: PASS',flush=True)
    if a.study=='check':return
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);write_json(out/'constitutive_checks.json',checks)
    elastic=[]; fine={}
    for name,p in [('ISO',ISO),('K11',K11)]:
        for h in (.03125,.015625,.0078125):
            m,u,el,op=run_el(p,h);el['material']=name;elastic.append(el);print(name,h,el['onset_mm'],el['unit_force_N_per_mm'],flush=True)
            if h==.015625:fine[name]=el
    sensitivity=[]
    for key in ('E1','E3','G13','nu13'):
        p1=K11.copy();p2=K11.copy();p1[key]*=.9;p2[key]*=1.1
        _,_,lo,_=run_el(p1,.015625);_,_,hi,_=run_el(p2,.015625);den=np.log(1.1/.9)
        sensitivity.append(dict(parameter=key,onset_minus_mm=lo['onset_mm'],onset_plus_mm=hi['onset_mm'],stiffness_minus_N_per_mm=lo['unit_force_N_per_mm'],stiffness_plus_N_per_mm=hi['unit_force_N_per_mm'],onset_log_sensitivity=float(np.log(hi['onset_mm']/lo['onset_mm'])/den),stiffness_log_sensitivity=float(np.log(hi['unit_force_N_per_mm']/lo['unit_force_N_per_mm'])/den)))
    b.csvout(out/'elastic_summary.csv',elastic);b.csvout(out/'sensitivity.csv',sensitivity);nls=[]
    if a.study in ('all','fine'):
        # Same physical loading for all materials, not the same onset-relative opening.
        cases=[('ISO',ISO,.015625),('K11',K11,.015625)]
        if a.study=='fine' or (out/'cases/K11_FINE_fixed/summary.json').exists():cases.append(('K11_FINE',K11,.0078125))
        for name,p,h in cases:
            nls.append(run_nl(out,name+'_fixed',p,h,PEAK,a.steps))
    write_json(out/'summary.json',dict(scope=__doc__,interface=P,peak_mm=PEAK,elastic=elastic,sensitivity=sensitivity,nonlinear=nls,elastic_K11_finest_change_pct=100*abs(elastic[-2]['onset_mm']/elastic[-1]['onset_mm']-1),warning='Mode I symmetric half model; synthetic cohesive properties; no independent validation. Sensitivities are local finite differences of elastic quantities.'))
    if nls:b.csvout(out/'nonlinear_summary.csv',[{k:v for k,v in z.items() if k!='identity'} for z in nls])
    plots(out,checks,elastic,sensitivity,nls);print('Outputs',out.resolve(),flush=True)
if __name__=='__main__':main()
