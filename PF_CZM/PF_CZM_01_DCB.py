#!/usr/bin/env python3
"""Synthetic symmetric 2D plane-stress Mode-I DCB onset pilot. N, mm, MPa.
JAX differentiates the interface damage energy; SciPy solves FE equilibrium
and constrained minimization. No end-to-end solution differentiation.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
P=dict(E=12000.,nu=.30,K=24000.,ft=40.,Gc=.30,ell=.25,L=12.,H=1.,a0=4.,width=1.)
G=np.array([-1.,1.])/np.sqrt(3.)
N=np.stack([(1-G)/2,(1+G)/2],axis=1)

def interp(d): return d[:-1,None]*N[:,0]+d[1:,None]*N[:,1]
def law(q,A): return (1-q)/(1+(A-1)*q)
@jax.jit
def energy(d,op,dx,K,Gc,ell,A):
    z=interp(d); q=z*(2-z)
    return jnp.sum(.5*(.5*K*jnp.maximum(op,0.)**2*law(q,A)/Gc+q))+(ell/dx)**2*jnp.sum(jnp.diff(d)**2)
vg=jax.jit(jax.value_and_grad(energy))

def mesh(h,p):
    nx,ny=round(p['L']/h),round(p['H']/h); dx=p['L']/nx;dy=p['H']/ny;ia=round(p['a0']/dx)
    assert abs(ia*dx-p['a0'])<1e-10
    X,Y=np.meshgrid(np.linspace(0,p['L'],nx+1),np.linspace(0,p['H'],ny+1));xy=np.c_[X.ravel(),Y.ravel()]; ids=np.arange(len(xy)).reshape(ny+1,nx+1)
    cells=np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]],-1).reshape(-1,4)
    dofs=(2*cells[...,None]+np.arange(2)).reshape(-1,8)
    C=p['E']/(1-p['nu']**2)*np.array([[1,p['nu'],0],[p['nu'],1,0],[0,0,(1-p['nu'])/2]])
    ke=np.zeros((8,8));sx=np.array([-1,1,1,-1]);sy=np.array([-1,-1,1,1])
    for r in G:
        for s in G:
            gx=.25*sx*(1+sy*s)*2/dx;gy=.25*sy*(1+sx*r)*2/dy
            B=np.zeros((3,8));B[0,::2]=gx;B[1,1::2]=gy;B[2,::2]=gy;B[2,1::2]=gx
            ke+=B.T@C@B*dx*dy/4
    nd=2*len(xy)
    kb=coo_matrix((np.tile((2*p['width']*ke).ravel(),len(cells)),(np.repeat(dofs,8,axis=1).ravel(),np.tile(dofs,(1,8)).ravel())),shape=(nd,nd)).tocsr()
    inter=2*ids[0,ia:]+1;ed=np.stack([inter[:-1],inter[1:]],1)
    B=coo_matrix((np.tile((2*N).ravel(),len(ed)),(np.repeat(np.arange(2*len(ed)),2),np.repeat(ed,2,axis=0).ravel())),shape=(2*len(ed),nd)).tocsr()
    driven=2*ids[:,0]+1;free=np.setdiff1d(np.arange(nd),np.r_[0,driven])
    return dict(xy=xy,cells=cells,kb=kb,B=B,dx=dx,nd=nd,driven=driven,free=free,x=xy[ids[0,ia:],0],n=len(ed),wt=p['width']*dx/2)

def mechanics(m,p,g,D,u=None):
    u=np.zeros(m['nd']) if u is None else u.copy();u[m['driven']]=D/2
    B,kb,free=m['B'],m['kb'],m['free'];wt=m['wt'];K=p['K'];g=np.asarray(g).ravel()
    def potential(v):
        op=B@v;return .5*v@(kb@v)+.5*wt*K*np.sum(g*np.maximum(op,0)**2+np.minimum(op,0)**2)
    for i in range(40):
        op=B@u;k=np.where(op>=0,g,1.)*K*wt;r=kb@u+B.T@(k*op)
        if np.max(np.abs(r[free]))<2e-8: break
        H=kb+B.T@B.multiply(k[:,None]);du=spsolve(H[free][:,free],-r[free]);e=potential(u);s=r[free]@du
        for j in range(25):
            v=u.copy();v[free]+=2.**(-j)*du
            if potential(v)<=e+1e-4*2.**(-j)*s+1e-12:break
        else:raise RuntimeError('Mechanical line search failed')
        u=v
    else:raise RuntimeError('Mechanical equilibrium failed')
    return u,float(.5*np.sum(r[m['driven']])),float(np.max(np.abs(r[free])))

def phase_update(d,lower,op,m,p,A):
    args=(op,m['dx'],p['K'],p['Gc'],p['ell'],A)
    def fun(z):
        e,r=vg(z,*args);return float(e),np.asarray(r)
    e,r=fun(d);pg=np.max(np.abs(d-np.clip(d-r,lower,1)))
    if pg<2e-7:return d.copy()
    opt=minimize(fun,d,jac=True,method='L-BFGS-B',bounds=list(zip(lower,np.ones_like(lower))),options=dict(maxiter=600,gtol=1e-9,ftol=1e-15,maxls=40,maxcor=20))
    z=opt.x;_,r=fun(z);pg=np.max(np.abs(z-np.clip(z-r,lower,1)))
    if pg>2e-6:raise RuntimeError(f'Damage residual {pg:.3g}: {opt.message}')
    return z

def simulate(m,p,loads,kind):
    A=2*p['Gc']*p['K']/p['ft']**2;d0=p['ft']/p['K'];assert A>1
    phase=kind=='phase';state=np.zeros(m['n']+1 if phase else (m['n'],2));u=np.zeros(m['nd'])
    rows=[];fields=[];disps=[];states=[];work=prevF=prevD=0.
    def getq(s):
        if not phase:return s
        z=interp(s);return z*(2-z)
    def local(op,lower):return np.maximum(lower,np.clip((np.maximum(op,0)/d0-1)/(A-1),0,1))
    for step,D in enumerate(loads):
        lower=state.copy()
        for it in range(350):
            g=law(getq(state),A);u,F,eq=mechanics(m,p,g,D,u);op=(m['B']@u).reshape(-1,2)
            new=phase_update(state,lower,op,m,p,A) if phase else local(op,lower)
            change=np.max(np.abs(new-state));state=new
            if change<2e-7:
                q=getq(state);g=law(q,A);u,F,eq=mechanics(m,p,g,D,u);op=(m['B']@u).reshape(-1,2)
                if phase:
                    _,r=vg(state,op,m['dx'],p['K'],p['Gc'],p['ell'],A);pg=float(np.max(np.abs(state-np.clip(state-np.asarray(r),lower,1))))
                else:pg=float(np.max(np.abs(state-local(op,lower))))
                if pg<3e-6:break
        else:raise RuntimeError(f'{kind} step {step}, D={D}: staggered solve failed')
        if np.min(state-lower)<-1e-10 or state.max()>1+1e-10:raise RuntimeError('Damage constraint failed')
        loss=1-g;elastic=.5*u@(m['kb']@u)+.5*m['wt']*p['K']*np.sum(g*np.maximum(op,0)**2+np.minimum(op,0)**2)
        frac=m['wt']*p['Gc']*np.sum(q)
        if phase:frac+=p['width']*p['Gc']*p['ell']**2/m['dx']*np.sum(np.diff(state)**2)
        work+=.5*(F+prevF)*(D-prevD);prevF,prevD=F,D
        rows.append(dict(step=step,opening_mm=float(D),force_N=F,max_stiffness_loss=float(loss.max()),max_state=float(state.max()),equilibrium_residual_N=eq,damage_residual=pg,iterations=it+1,stored_energy_Nmm=float(elastic),fracture_energy_Nmm=float(frac),external_work_Nmm=float(work)))
        fields.append(loss.copy());disps.append(u.copy());states.append(state.copy())
        if step%10==0:print(kind,'h',m['dx'],'step',step,'D',round(D,6),'max loss',round(float(loss.max()),6),flush=True)
    return rows,np.array(fields),np.array(disps),np.array(states)

def csvout(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='Results/PF_CZM_01_DCB/demo01');ap.add_argument('--steps',type=int,default=60);ap.add_argument('--peak-factor',type=float,default=1.25);a=ap.parse_args()
    if a.steps<20 or not 1<a.peak_factor<=1.25:raise ValueError('Use >=20 steps, peak-factor in (1,1.25]')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise FileExistsError('Choose a new empty output directory: '+str(out))
    p=P.copy();A=2*p['Gc']*p['K']/p['ft']**2;d0=p['ft']/p['K'];df=2*p['Gc']/p['ft']
    delta=np.linspace(0,df*1.1,20001);q=np.clip((delta/d0-1)/(A-1),0,1);t=p['K']*delta*law(q,A)
    tref=np.where(delta<=d0,p['K']*delta,p['ft']*np.maximum(df-delta,0)/(df-d0))
    err=float(np.max(np.abs(t-tref)));area=float((np.trapezoid if hasattr(np,'trapezoid') else np.trapz)(t,delta));assert err<1e-9 and abs(area/p['Gc']-1)<1e-5
    meshes=[mesh(h,p) for h in (.125,.0625)];onset=[];phase_onset=[]
    for m in meshes:
        u,_,_=mechanics(m,p,np.ones((m['n'],2)),1.);op=np.maximum((m['B']@u).reshape(-1,2),0.);onset.append(float(d0/np.max(op)))
        w=np.zeros(m['n']+1);v=w.copy()
        for j in (0,1):
            w[j:j+m['n']]+=N[:,j].sum();v[j:j+m['n']]+=op**2@N[:,j]
        phase_onset.append(float(d0/np.sqrt(np.max(v/w))))
    peak=onset[-1]*a.peak_factor;loads=np.r_[np.linspace(0,peak,a.steps+1),np.linspace(peak,peak*.5,11)[1:]]
    results={};summaries=[]
    for m,threshold,threshold_phase in zip(meshes,onset,phase_onset):
        for kind in ('phase','local'):
            start=time.perf_counter();r,f,u,s=simulate(m,p,loads,kind);key=f'{kind}_h{m["dx"]:g}';results[key]=(m,r,f,u)
            csvout(out/(key+'.csv'),r);np.savez_compressed(out/(key+'.npz'),opening=loads,loss=f,U_upper=u,xy=m['xy'],cells=m['cells'],interface_x=m['x'],state=s)
            idx=next((i for i,row in enumerate(r) if row['max_stiffness_loss']>1e-4),None)
            summaries.append(dict(case=key,h_mm=m['dx'],intact_QP_threshold_mm=threshold,discrete_onset_mm=threshold_phase if kind=='phase' else threshold,peak_damage_x_mm=float((m['x'][:-1,None]+m['dx']*(G+1)/2).ravel()[np.argmax(f[a.steps])]) if f[a.steps].max()>0 else None,first_loss_gt_1e4_mm=None if idx is None else r[idx]['opening_mm'],initiation_previous_mm=None if idx is None or idx==0 else r[idx-1]['opening_mm'],peak_force_N=max(v['force_N'] for v in r),max_loss=max(v['max_stiffness_loss'] for v in r),min_loss_increment=float(np.min(np.diff(f,axis=0))),max_equilibrium_residual_N=max(v['equilibrium_residual_N'] for v in r),max_damage_residual=max(v['damage_residual'] for v in r),max_energy_balance_error_Nmm=max(abs(v['external_work_Nmm']-v['stored_energy_Nmm']-v['fracture_energy_Nmm']) for v in r),runtime_s=time.perf_counter()-start))
    csvout(out/'summary.csv',summaries);report=dict(parameters=p,local_calibration=dict(delta0_mm=d0,deltaf_mm=df,A=A,local_work_N_per_mm=area,max_traction_error_MPa=err),loading_peak_mm=peak,scope='Symmetric plane-stress isotropic Mode I pilot, synthetic, precrack excluded from damage domain. Same FE mesh for both models; no experimental or Abaqus validation. JAX energy derivatives only.',cases=summaries)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False));plots=out/'plots';plots.mkdir()
    def finish(fig,ax,name,x,y):
        ax.set(xlabel=x,ylabel=y);ax.legend();fig.tight_layout();fig.savefig(plots/name,dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.plot(delta,t,label='Phase-law local limit');ax.plot(delta,tref,'--',label='Bilinear CZM');finish(fig,ax,'01_local_calibration.png','Opening (mm)','Traction (MPa)')
    fig,ax=plt.subplots(figsize=(7,4))
    for key,(m,r,f,u) in results.items():ax.plot(loads,[v['force_N'] for v in r],label=key)
    finish(fig,ax,'02_load_opening.png','Imposed DCB opening (mm)','Force per arm (N)')
    fig,ax=plt.subplots(figsize=(7,4))
    for key,(m,r,f,u) in results.items():ax.plot((m['x'][:-1,None]+m['dx']*(G+1)/2).ravel(),f[a.steps].ravel(),label=key)
    ax.axvline(p['a0'],ls=':',color='k',label='Starter crack tip');finish(fig,ax,'03_damage_localization.png','Interface x (mm)','Stiffness loss 1-g at peak')
    fig,ax=plt.subplots(figsize=(7,4))
    for key,(m,r,f,u) in results.items():ax.plot(np.arange(len(loads)),f.max(axis=(1,2)),label=key)
    ax.axvline(a.steps,ls=':',color='k');finish(fig,ax,'04_irreversibility.png','Increment (unload after dotted line)','Maximum stiffness loss 1-g')
    print(json.dumps(report,indent=2));print('Outputs:',out.resolve())
if __name__=='__main__':main()
