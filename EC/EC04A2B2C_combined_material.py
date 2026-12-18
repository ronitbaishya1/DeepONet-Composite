#!/usr/bin/env python3
"""EC04A2B2C: combined stiffness/orientation heterogeneity; exact DtN preflight.

Fixed geometric Hodge, incidence, mortar-adjoint transfer and FE physics.
Five frozen enrichment controls plus Schur diagonal; no parameter selection.
Export native and canonical energy/reaction operators for future B3A data.
Synthetic elastic benchmark only, not trained NO or PF-CZM.
"""
import argparse, hashlib, json, os, time, zipfile
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(var,'1')
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import solve,eigh,block_diag
from numpy.polynomial.legendre import leggauss
import EC04A2B2B_orientation_material as B2B
B2A,R,A2,A,F=B2B.B2A,B2B.R,B2B.A2,B2B.A,B2B.F
ROOT=Path(__file__).resolve().parents[1]
STAGE='EC04A2B2C'
BT=B2B.BT
FLOOR=1e-12
METRICS=R.METRICS
E_REF=float(np.linalg.norm(F.C,2))
# A pair of existing analytic fields; distinct spatial patterns rather than
# a claim of statistical independence.
COMPONENTS={
    'uniform':('uniform','uniform'),
    'correlated':('scalar_wave','twist_plus'),
    'different_pattern':('graded','twist_minus'),
    'localized_combined':('soft_band','localized_turn'),
    'remote_combined':('remote','remote_turn'),
    'correlated_shift':('scalar_wave_shift','twist_shift_plus'),
    'different_pattern_shift':('graded_reverse','twist_shift_minus'),
    'localized_combined_shift':('soft_band_shift','localized_turn_shift'),
    'remote_combined_shift':('remote_shift','remote_turn_shift')
}
PILOT_FIELDS=('uniform','correlated','different_pattern','localized_combined','remote_combined')
STANDARD_FIELDS=('uniform','correlated_shift','different_pattern_shift','localized_combined_shift','remote_combined_shift')
GEO=R.geom()['method']
SCALAR=R.spec('scalar_contrast',.08,1.)['method']
DIAG=R.spec('global_diagonal',.08,.25)['method']
TENSOR=R.spec('global_tensor',.08,.25)['method']
FEATURES=('E1_over_ref','E3_over_ref','G13_over_ref','cos_2phi','sin_2phi','nu13')
C_COMPONENTS=('C11','C22','C66','C12','C16','C26')

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def rel(x,y):
    return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),FLOOR))

def sr(a,b):
    return float(sp.linalg.norm(a-b)/max(sp.linalg.norm(b),FLOOR))

def material(x,z,field):
    mod,ori=COMPONENTS[field]
    return B2B.rotate(B2A.material(x,z,mod),B2B.angle(x,z,ori))

def features(x,z,field):
    mod,ori=COMPONENTS[field]
    e1,e3,g=B2A.scales(x,z,mod)
    angle_deg=B2B.angle(x,z,ori)
    a=np.deg2rad(angle_deg)
    q=np.stack((e1,e3,g,np.cos(2*a),np.sin(2*a),np.full_like(a,F.NU13)),axis=-1)
    C=material(x,z,field)
    # Independent input variants: engineering Voigt six unique entries,
    # scaled by the fixed reference modulus; not a learned Hodge.
    c6=np.stack((C[...,0,0],C[...,1,1],C[...,2,2],C[...,0,1],C[...,0,2],C[...,1,2]),axis=-1)/E_REF
    return q,c6,angle_deg

def specs():
    return [R.geom(),R.lumped(),R.schur(),
            R.spec('scalar_contrast',.08,1.),R.spec('global_diagonal',.08,.25),
            R.spec('global_tensor',.08,.25)]

def assemble(x,y,ids,N,field,order=3):
    """Q4 assembly on a rectangular subdomain using actual global coordinates."""
    a=ids
    nodes=np.stack((a[:-1,:-1],a[:-1,1:],a[1:,1:],a[1:,:-1]),axis=-1).reshape(-1,4)
    dof=(2*nodes[:,:,None]+np.arange(2)).reshape(-1,8)
    X,Y=np.meshgrid((x[:-1]+x[1:])/2,(y[:-1]+y[1:])/2)
    DX,DY=np.meshgrid(np.diff(x),np.diff(y))
    X,Y,dx,dy=(r.ravel() for r in (X,Y,DX,DY))
    sx=np.array([-1,1,1,-1]);sy=np.array([-1,-1,1,1])
    K=np.zeros((len(dx),8,8))
    points,weights=leggauss(order)
    for xi,wx in zip(points,weights):
        for eta,wy in zip(points,weights):
            gx=sx[None,:]*(1+sy[None,:]*eta)/(2*dx[:,None])
            gy=sy[None,:]*(1+sx[None,:]*xi)/(2*dy[:,None])
            B=np.zeros((len(dx),3,8));B[:,0,::2]=gx;B[:,1,1::2]=gy
            B[:,2,::2]=gy;B[:,2,1::2]=gx
            C=material(X+xi*dx/2,Y+eta*dy/2,field) if isinstance(field,str) else field(X+xi*dx/2,Y+eta*dy/2)
            K+=np.einsum('eai,eab,ebj->eij',B,C,B,optimize=True)*(dx*dy*wx*wy/4)[:,None,None]
    return sp.coo_matrix((K.ravel(),(np.repeat(dof,8,axis=1).ravel(),
                           np.tile(dof,(1,8)).ravel())),shape=(N,N)).tocsc()

def build(y,left,nx,field):
    x=np.linspace(0 if left else 1,1 if left else 2,nx+1)
    ids=np.arange(len(y)*len(x)).reshape(len(y),len(x))
    N=2*ids.size;K=assemble(x,y,ids,N,field)
    inter=(2*ids[:,-1 if left else 0,None]+np.arange(2)).ravel()
    ext=(2*ids[:,0 if left else -1,None]+np.arange(2)).ravel()
    free=np.setdiff1d(np.arange(N),np.r_[inter,ext])
    lu=splu(K[free][:,free])
    H=-lu.solve(K[free][:,inter].toarray());J=-lu.solve(K[free][:,ext].toarray())
    S=K[inter][:,inter].toarray()+K[inter][:,free]@H
    C=K[inter][:,ext].toarray()+K[inter][:,free]@J
    return dict(K=K,I=inter,E=ext,free=free,H=H,J=J,S=(S+S.T)/2,C=C,y=y)

def reference(ny,nx,kinds,field):
    """Conforming monolithic solve, independent of reduced/mortar basis."""
    y=A.grid(ny,False);x=np.linspace(0,2,2*nx+1)
    ids=np.arange(len(y)*len(x)).reshape(len(y),len(x));N=2*ids.size
    Kl=assemble(x[:nx+1],y,ids[:,:nx+1],N,field)
    Kr=assemble(x[nx:],y,ids[:,nx:],N,field);K=Kl+Kr
    def dof(i):return (2*ids[:,i,None]+np.arange(2)).ravel()
    left,right,mid=dof(0),dof(-1),dof(nx);ext=np.r_[left,right]
    free=np.setdiff1d(np.arange(N),ext);lu=splu(K[free][:,free])
    M=np.kron(A.mass(y),np.eye(2));out={}
    for k in kinds:
        u=np.zeros(N);u[ext]=np.r_[A.load(y,0,k),A.load(y,2,k)]
        u[free]=lu.solve(-K[free][:,ext]@u[ext]);r=K@u
        fl=(Kl@u)[mid];fr=(Kr@u)[mid]
        out[k]=dict(y=y,v=u[mid],fl=fl,fr=fr,energy=float(.5*u@r),
                    eq=float(np.max(abs(r[free]))),M=M,
                    traction_left=solve(M,fl,assume_a='pos'))
    return out

def edge_data(s,field):
    # Average A_Gamma(z)=BT^T C(1,z) BT on each source edge using 3-pt Gauss.
    h=np.diff(s);q,w=leggauss(3)
    z=(s[:-1]+s[1:])[:,None]/2+h[:,None]*q[None,:]/2
    C=material(np.ones_like(z),z,field)
    Ae=np.einsum('q,aqij->aij',w,np.einsum('ij,aqik,kl->aqjl',BT,C,BT))/2
    te=np.trace(Ae,axis1=1,axis2=2)/2
    Emean=float(h@te/h.sum())
    return Ae,te,Emean


def material_audit(field):
    x,z=np.meshgrid(np.linspace(0,2,129),np.linspace(0,1,129))
    C=material(x,z,field);e=np.linalg.eigvalsh(C);q,_,a=features(x,z,field)
    y=np.linspace(0,1,257);trace=material(np.ones_like(y),y,field)
    ce=rel(trace,np.broadcast_to(F.C,trace.shape))
    power=np.max(abs(q[...,3]**2+q[...,4]**2-1))
    sy=rel(C,np.swapaxes(C,-1,-2))
    var=float(np.max(np.ptp(q[...,:3].reshape(-1,3),axis=0)))
    angle_range=float(a.max()-a.min())
    ok=bool(np.isfinite(C).all() and e.min()>0 and sy<1e-12 and power<1e-12
        and (field=='uniform' or (var>1e-3 and angle_range>1.))
        and (not field.startswith('remote') or ce<1e-12))
    return dict(material=field,stiffness_field=COMPONENTS[field][0],orientation_field=COMPONENTS[field][1],
        E1_multiplier_min=float(q[...,0].min()),E1_multiplier_max=float(q[...,0].max()),
        E3_multiplier_min=float(q[...,1].min()),E3_multiplier_max=float(q[...,1].max()),
        G13_multiplier_min=float(q[...,2].min()),G13_multiplier_max=float(q[...,2].max()),
        phi_min_deg=float(a.min()),phi_max_deg=float(a.max()),
        min_C_eig_MPa=float(e.min()),max_C_eig_MPa=float(e.max()),
        symmetry_error=sy,periodic_feature_norm_error=float(power),interface_C_delta_from_uniform=ce,
        field_pass=ok)

def regression():
    rows=[]
    def record(name,err,tol=1e-9):
        rows.append(dict(test=name,relative_error=float(err),tolerance=tol,pass_=bool(err<tol)))
    for ny,nx,left in [(6,6,True),(11,11,False)]:
        y=A.grid(ny,True)
        b=build(y,left,nx,'uniform');base=B2B.build(y,left,nx,'uniform')
        record(f'uniform_bulk_{ny}',sr(b['K'],base['K']))
        for key in ('S','C','H','J'):record(f'uniform_{key}_{ny}',rel(b[key],base[key]))
        # Isolate each of the two material mechanisms and repeat against the
        # corresponding audited B2A and B2B assembly, not just uniform.
        b=build(y,left,nx,lambda x,z:B2A.material(x,z,'soft_band'))
        ref=B2A.build(y,left,nx,'soft_band')
        record(f'B2A_bulk_{ny}',sr(b['K'],ref['K']))
        record(f'B2A_S_{ny}',rel(b['S'],ref['S']))
        b=build(y,left,nx,lambda x,z:B2B.rotate(F.C,B2B.angle(x,z,'twist_plus')))
        ref=B2B.build(y,left,nx,'twist_plus')
        record(f'B2B_bulk_{ny}',sr(b['K'],ref['K']))
        record(f'B2B_S_{ny}',rel(b['S'],ref['S']))
    a=reference(32,16,['localized'],'uniform')['localized']
    b=B2B.reference(32,16,['localized'],'uniform')['localized']
    for k in ('v','fl','fr','energy'):record('uniform_reference_'+k,rel(np.asarray(a[k]),np.asarray(b[k])))
    return rows

def rigid_modes(y,x):
    return np.column_stack((np.tile([1.,0.],len(y)),np.tile([0.,1.],len(y)),
        np.c_[-y,np.full(len(y),x)].ravel()))

def operator_snapshot(m,field,side,mesh,o,canonical_nodes=5):
    """Exact, mesh-dependent generalized forces under common trace DOFs.

    With exterior prescribed, S is SPD. Complete two-boundary block is PSD
    with 3 rigid modes. No SPD claim for unconstrained whole boundary matrix.
    Separate projection for displacements and its adjoint for reaction forces.
    """
    K,I,E,free,y=(m[k] for k in ('K','I','E','free','y'))
    yi=np.linspace(0,1,canonical_nodes)
    P=A.mortar(yi,y);V=np.kron(P,np.eye(2))
    # Boundary order: interface then exterior, two components per node.
    S=m['S'];Rge=m['C']
    S_ee=K[E][:,E].toarray()+K[E][:,free]@m['J']
    R_eg=K[E][:,I].toarray()+K[E][:,free]@m['H']
    E_sym=(S_ee+S_ee.T)/2
    block=np.block([[S,Rge],[R_eg,S_ee]])
    block_sym=(block+block.T)/2
    U=block_diag(V,V)
    Sc=V.T@S@V;Rc=V.T@Rge@V;Ec=V.T@E_sym@V
    Cblock=np.block([[Sc,Rc],[Rc.T,Ec]])
    n=2*canonical_nodes
    native_rigid=np.vstack((rigid_modes(y,1.),rigid_modes(y,0. if side=='left' else 2.)))
    can_rigid=np.vstack((rigid_modes(yi,1.),rigid_modes(yi,0. if side=='left' else 2.)))
    eb=eigh(block_sym,eigvals_only=True);ec=eigh(Cblock,eigvals_only=True)
    es=eigh(S,eigvals_only=True);esc=eigh(Sc,eigvals_only=True)
    rigid_native=float(np.linalg.norm(block@native_rigid)/max(np.linalg.norm(block)*np.linalg.norm(native_rigid),FLOOR))
    rigid_c=float(np.linalg.norm(Cblock@can_rigid)/max(np.linalg.norm(Cblock)*np.linalg.norm(can_rigid),FLOOR))
    rigids_native=int(np.sum(abs(eb)<1e-9*max(abs(eb[-1]),1.)))
    rigids_c=int(np.sum(abs(ec)<1e-9*max(abs(ec[-1]),1.)))
    sym=rel(block,block.T);recip=rel(R_eg,Rge.T)
    c_assembly=rel(Cblock,U.T@block_sym@U)
    canonical_mass=np.kron(A.mass(yi),np.eye(2))
    native_mass=np.kron(A.mass(y),np.eye(2))
    # Fixed canonical-mass coordinates useful for later ML conditioning.
    Mchol=np.linalg.cholesky(canonical_mass)
    L_inv=solve(Mchol,np.eye(n))
    S_mass=L_inv@Sc@L_inv.T
    R_mass=L_inv@Rc@L_inv.T
    E_mass=L_inv@Ec@L_inv.T
    eig_mass=eigh(S_mass,eigvals_only=True)

    # Independently solve the full FE equilibrium for arbitrary prescribed
    # traces; avoid testing only the same condensed expression twice.
    lu=splu(K[free][:,free])
    rng=np.random.default_rng(4949)
    samples=[];forces=[];energies=[];max_reaction=max_energy=max_work=max_eq=0.
    for j in range(8):
        b=1e-3*rng.normal(size=2*n)
        native=U@b
        d=np.zeros(K.shape[0]);d[I]=native[:len(I)];d[E]=native[len(I):]
        rhs=-(K[free][:,I]@d[I]+K[free][:,E]@d[E])
        d[free]=lu.solve(rhs);r=K@d
        native_reaction=np.r_[r[I],r[E]]
        f=U.T@native_reaction;f_hat=Cblock@b
        en=float(.5*d@r);en_hat=float(.5*b@f_hat)
        max_reaction=max(max_reaction,rel(f_hat,f))
        max_energy=max(max_energy,abs(en_hat-en)/max(abs(en),FLOOR))
        max_work=max(max_work,abs(float(b@f)-float(native@native_reaction))/max(abs(float(native@native_reaction)),FLOOR))
        max_eq=max(max_eq,float(np.max(abs(r[free]),initial=0.)))
        samples.append(b);forces.append(f);energies.append(en)
    rank=int(np.linalg.matrix_rank(V))
    proj_constant=float(np.max(abs(P@np.ones(len(yi))-1)))
    proj_affine=float(np.max(abs(P@yi-y)))
    ok=bool(rank==n and es[0]>0 and esc[0]>0 and eig_mass[0]>0
        and eb[0]>=-1e-9*max(abs(eb[-1]),1.) and ec[0]>=-1e-9*max(abs(ec[-1]),1.)
        and rigids_native==3 and rigids_c==3
        and max(rigid_native,rigid_c,sym,recip,c_assembly,proj_constant,proj_affine)<1e-9
        and max(max_reaction,max_energy,max_work)<1e-8 and max_eq<1e-7)
    x,z=np.meshgrid(np.linspace(0 if side=='left' else 1,1 if side=='left' else 2,17),
                    np.linspace(0,1,17))
    feat,c6,theta=features(x,z,field)
    key=f'{field}_{mesh}_{side}'
    name=f'operator_samples/{key}.npz'
    np.savez_compressed(o/name,
        grid_x_mm=x,grid_z_mm=z,features=feat,constitutive_six=c6,theta_deg=theta,
        feature_names=np.array(FEATURES),constitutive_component_names=np.array(C_COMPONENTS),
        reference_modulus_MPa=E_REF,
        native_trace_z_mm=y,canonical_trace_z_mm=yi,P_scalar=P,P_vector=V,
        native_trace_mass=native_mass,canonical_trace_mass=canonical_mass,
        S_native_N_per_mm=S,R_native_N_per_mm=Rge,E_native_N_per_mm=E_sym,
        S_canonical_N_per_mm=Sc,R_canonical_N_per_mm=Rc,E_canonical_N_per_mm=Ec,
        boundary_canonical_N_per_mm=Cblock,S_mass=S_mass,R_mass=R_mass,E_mass=E_mass,
        probe_boundary_mm=np.asarray(samples),probe_generalized_reaction_N=np.asarray(forces),
        probe_energy_Nmm=np.asarray(energies))
    res=dict(sample=key,material=field,mesh=mesh,side=side,path=name,
        native_dofs=len(S),canonical_dofs=n,trace_map_rank=rank,
        native_S_min_eig=float(es[0]),canonical_S_min_eig=float(esc[0]),
        canonical_S_condition=float(esc[-1]/esc[0]),mass_S_condition=float(eig_mass[-1]/eig_mass[0]),
        native_boundary_rigid_modes=rigids_native,canonical_boundary_rigid_modes=rigids_c,
        native_boundary_min_eig=float(eb[0]),canonical_boundary_min_eig=float(ec[0]),
        native_rigid_residual=rigid_native,canonical_rigid_residual=rigid_c,
        reciprocity_error=recip,symmetry_error=sym,canonical_assembly_error=c_assembly,
        projection_constant_error=proj_constant,projection_affine_error=proj_affine,
        max_probe_reaction_relative_error=max_reaction,max_probe_energy_relative_error=max_energy,
        max_virtual_work_relative_error=max_work,max_interior_equilibrium_N=max_eq,operator_pass=ok)
    return res,Sc,Rc,Ec

def aggregate(rows):
    ics=sorted({r['method'] for r in rows});out=[]
    for field in ['all_combined']+sorted({r['material'] for r in rows if r['material']!='uniform'}):
        filtered=[r for r in rows if r['material']!='uniform' and r['load']!='affine'
                  and (field=='all_combined' or r['material']==field)]
        for name in ics:
            g=[r for r in filtered if r['method']==name]
            q=dict(material_group=field,method=name,matched_cases=len(g))
            base=[r for r in filtered if r['method']==GEO]
            require(len(g)==len(base) and len(g)>0,'unmatched aggregation')
            for m in METRICS:
                a=float(np.mean([r[m] for r in g]));b=float(np.mean([r[m] for r in base]))
                q[m+'_mean']=a;q[m+'_ratio_to_geometric']=a/max(b,FLOOR)
            out.append(q)
    return out

def paired(rows):
    key=lambda r:(r['material'],r['mesh'],r['load'],r['rank'])
    index={(key(r),r['method']):r for r in rows};out=[]
    for r in rows:
        controls=[GEO]
        if r['method']==TENSOR:controls+=[SCALAR,DIAG]
        for name in controls:
            if name==r['method']:continue
            b=index[key(r),name]
            out.append(dict(material=r['material'],mesh=r['mesh'],load=r['load'],rank=r['rank'],
                candidate=r['method'],baseline=name,**{m+'_delta':r[m]-b[m] for m in METRICS}))
    return out

def plots(o,rows,fields,aggs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x,z=np.meshgrid(np.linspace(0,2,151),np.linspace(0,1,81))
    fig,axs=plt.subplots(len(fields),2,figsize=(9,2.15*len(fields)),squeeze=False)
    for i,f in enumerate(fields):
        q,_,a=features(x,z,f)
        # Stiffness magnitude of the actual rotated C (Frobenius norm ratio).
        v=np.linalg.norm(material(x,z,f),axis=(-2,-1))/np.linalg.norm(F.C)
        for ax,val,title,cm,vr in [(axs[i,0],v,'stiffness norm ratio','viridis',(.3,1.8)),
                                 (axs[i,1],a,'fiber angle (degrees)','coolwarm',(-55,55))]:
            im=ax.pcolormesh(x,z,val,vmin=vr[0],vmax=vr[1],cmap=cm,shading='auto')
            ax.axvline(1.,color='white',ls='--');ax.set(title=f+' : '+title,aspect='equal',xlabel='x (mm)',ylabel='z (mm)')
            fig.colorbar(im,ax=ax,shrink=.75)
    fig.tight_layout();fig.savefig(o/'plots'/'01_combined_fields.png',dpi=130);plt.close(fig)
    g=[r for r in aggs if r['material_group']=='all_combined']
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,k in zip(axs,('strong_traction_relative','full_weak_relative')):
        ax.bar(range(len(g)),[100*r[k+'_mean'] for r in g])
        ax.set_xticks(range(len(g)),[r['method'] for r in g],rotation=60,ha='right',fontsize=8)
        ax.set_ylabel('%');ax.set_title(k.replace('_',' '))
    fig.tight_layout();fig.savefig(o/'plots'/'02_fixed_control_comparison.png',dpi=140);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',choices=('check','pilot','standard'),required=True)
    p.add_argument('--previous',type=Path,default=ROOT/'Results'/'EC04A2B2B_orientation_standard')
    p.add_argument('--pilot',type=Path,help='B2C pilot folder or ZIP, required for standard')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    old=R.get_json(a.previous,'EC04A2B2B_summary.json');lock=R.get_json(a.previous,'source_hashes.json')
    require(old['stage']=='EC04A2B2B' and old['study']=='standard' and old['numerical_pass'],
            'Need numerically accepted B2B standard; directional advantage need not pass')
    hashes=dict(script=R.sha(__file__),EC04A2B2B_script=R.sha(B2B.__file__),
                EC04A2B2A_script=R.sha(B2A.__file__),EC04A2B1R_script=R.sha(R.__file__),
                EC04A2_script=R.sha(A2.__file__),EC04A1_script=R.sha(A.__file__),mechanical_script=R.sha(F.__file__))
    require(hashes['EC04A2B2B_script']==lock['script'],'B2B script hash mismatch')
    for n in ('EC04A2B2A_script','EC04A2B1R_script','EC04A2_script','EC04A1_script','mechanical_script'):
        require(hashes[n]==lock[n],f'{n}: B2B provenance mismatch')
    if a.study=='standard':
        require(a.pilot is not None,'--pilot required for standard')
        ps=R.get_json(a.pilot,STAGE+'_summary.json');pl=R.get_json(a.pilot,'source_hashes.json')
        require(ps['study']=='pilot' and ps['numerical_pass'] and ps['operator_preflight_pass'],
                'B2C pilot must pass numerical and operator audits')
        require(all(pl[n]==hashes[n] for n in hashes),'Pilot provenance mismatch')
    fields=PILOT_FIELDS if a.study!='standard' else STANDARD_FIELDS
    pairs={'check':[(12,23,True)],'pilot':[(6,11,True),(11,6,True)],
           'standard':[(8,15,False),(12,23,False),(19,10,True)]}[a.study]
    kinds=['affine','localized'] if a.study=='check' else ['affine','smooth','localized','bending']
    ranks=[6] if a.study=='check' else ([6,10] if a.study=='pilot' else [6,10,12])
    methods=specs()
    o=a.out or ROOT/'Results'/f'{STAGE}_combined_{a.study}'
    require(not o.exists() or (o.is_dir() and not any(o.iterdir())),f'Protected output: {o}')
    for d in ('plots','interfaces','operator_samples'):(o/d).mkdir(parents=True,exist_ok=True)
    R.dump(o/'source_hashes.json',{**hashes,'previous_summary_sha256':hashlib.sha256(
        R.read_archive(a.previous,'EC04A2B2B_summary.json')).hexdigest()})
    R.dump(o/'experiment_plan.json',dict(stage=STAGE,study=a.study,pairs=pairs,materials=list(fields),
        material_components={f:COMPONENTS[f] for f in fields},loads=kinds,ranks=ranks,methods=methods,
        reference_levels=[[64,32],[128,64]],canonical_trace_nodes=5,canonical_vector_dofs=10,
        field_sensors_per_subdomain=[17,17],feature_names=FEATURES,constitutive_components=C_COMPONENTS,
        tensor_convention='engineering shear [eps_xx,eps_zz,gamma_xz], stress [sigma_xx,sigma_zz,tau_xz]',
        output_contract='fGamma=S uGamma + R b; fExterior=R^T uGamma + E b; generalized reactions; boundary block PSD with rigid modes',
        study_policy='fixed controls, no candidate selection; canonical targets are mesh-dependent and preflight-only'))
    reg=regression();R.table(o/'mechanics_regression.csv',reg)
    rot=B2B.rotation_audit();R.table(o/'rotation_audit.csv',rot)
    require(all(r['pass_'] for r in reg+rot),'Regression or rotation error')
    rows=[];full=[];refs=[];faud=[];aud=[];transfer=[];ops=[];nonlocal_rows=[];responses=[]
    uniform={};uniform_responses={};operator_cache={}
    for f in fields:
        print('Building references for',f,flush=True)
        faud.append(material_audit(f))
        fine=reference(128,64,kinds,f);coarse=reference(64,32,kinds,f)
        refs.extend(dict(material=f,**r) for r in R.reference_rows(coarse,fine,kinds))
        for ns,nt,graded in pairs:
            s,t=A.grid(ns,graded),A.grid(nt,graded);mesh=f'S{ns}_T{nt}_G{int(graded)}'
            l=build(s,True,ns,f);r=build(t,False,nt,f)
            m=A2.model(l,r);K,M,V=m['K'],m['M'],m['V']
            edges=edge_data(s,f)
            transfer.append(dict(material=f,**R.transfer_audit(m,mesh)))
            if f=='uniform':
                uniform[mesh]=(K.copy(),M.copy(),m['H'].copy(),V.copy(),edges[0].copy())
            K0,M0,H0,V0,E0=uniform[mesh]
            kd,md,hd,vd,ed=rel(K,K0),rel(M,M0),rel(m['H'],H0),rel(V,V0),rel(edges[0],E0)
            nonlocal_pass=bool(max(md,hd,vd)<1e-12 and
                (not f.startswith('remote') or (ed<1e-12 and kd>1e-5)))
            nonlocal_rows.append(dict(material=f,mesh=mesh,interface_A_delta=ed,condensed_K_delta=kd,
                geometric_mass_delta=md,geometric_H_delta=hd,mortar_map_delta=vd,
                same_interface_different_condensed_response=bool(ed<1e-12 and kd>1e-5),nonlocal_pass=nonlocal_pass))
            for side,sub in [('left',l),('right',r)]:
                op,sc,rc,ec=operator_snapshot(sub,f,side,mesh,o)
                ops.append(op);operator_cache[f,side,mesh]=(sc,rc,ec,op['native_dofs'])
            G={}
            for ss in methods:
                G[ss['method']],ar=B2B.metric(m,ss,f,edges)
                aud.append(dict(material=f,mesh=mesh,**ss,**ar))
            for load in kinds:
                al,ar=A.load(s,0,load),A.load(t,2,load)
                g=l['C']@al+V.T@(r['C']@ar);vf=solve(K,-g,assume_a='pos')
                _,el,_,_,_=A.state(l,vf,al);_,er,_,_,_=A.state(r,V@vf,ar);fe=el+er
                Zf=A2.extend(np.empty((len(K),0)),np.eye(len(K)),M,len(K))
                fr,arr=A2.diagnostics(m,load,vf,g,Zf,fine[load],vf,fe)
                full.append(dict(material=f,mesh=mesh,load=load,rank=len(K),numerical_pass=R.numerical_pass(fr),**fr))
                if f=='uniform':
                    uniform_responses[mesh,load]=(vf.copy(),l['S']@vf+l['C']@al,r['S']@(V@vf)+r['C']@ar)
                v0,fl0,fr0=uniform_responses[mesh,load]
                fl_fixed=l['S']@v0+l['C']@al;fr_fixed=r['S']@(V@v0)+r['C']@ar
                responses.append(dict(material=f,mesh=mesh,load=load,interface_A_delta=ed,
                    same_prescribed_trace=True,left_reaction_relative_delta=rel(fl_fixed,fl0),
                    right_reaction_relative_delta=rel(fr_fixed,fr0),re_equilibrated_trace_delta=rel(vf,v0)))
                if a.study=='check':
                    np.savez_compressed(o/'interfaces'/f'{f}_{mesh}_{load}_full.npz',s=s,t=t,P=m['P'],**arr)
                for rank in ranks:
                    for ss in methods:
                        st=time.perf_counter();Z,solves,fallback=R.basis(m,G[ss['method']],rank,g)
                        v=A2.reduced(K,g,Z);rr,arr=A2.diagnostics(m,load,v,g,Z,fine[load],vf,fe)
                        rows.append(dict(material=f,mesh=mesh,load=load,rank=rank,full_rank=len(K),**ss,**rr,
                            numerical_pass=R.numerical_pass(rr),runtime_s=time.perf_counter()-st,
                            enrichment_reduced_solves=solves,rank_fill_fallbacks=fallback))
                        if a.study=='check':
                            np.savez_compressed(o/'interfaces'/f"{f}_{mesh}_{load}_{ss['method']}_R{rank}.npz",s=s,t=t,P=m['P'],**arr)
            print(f,mesh,'completed',len(rows),flush=True)
        R.table(o/'case_metrics.csv',rows)
    for n,data in [('full_mortar_controls',full),('reference_refinement',refs),('material_field_audit',faud),
        ('material_operator_audit',aud),('transfer_audit',transfer),('operator_preflight_audit',ops),
        ('nonlocal_interface_audit',nonlocal_rows),('fixed_trace_response_audit',responses),('paired_comparisons',paired(rows))]:
        R.table(o/(n+'.csv'),data)
    # Compare mesh-dependent canonical targets for the same physical field.
    # Geometry must be represented in B3A; this is not a resolution-invariance gate.
    cross=[]
    for f in fields:
        for side in ('left','right'):
            keys=[k for k in operator_cache if k[:2]==(f,side)]
            k0=max(keys,key=lambda k:operator_cache[k][3])
            S0,R0,E0,_=operator_cache[k0]
            for k in keys:
                if k==k0:continue
                sc,rc,ec,nd=operator_cache[k]
                cross.append(dict(material=f,side=side,mesh=k[2],comparison_mesh=k0[2],
                    S_canonical_relative_delta=rel(sc,S0),R_canonical_relative_delta=rel(rc,R0),
                    E_canonical_relative_delta=rel(ec,E0)))
    if cross:R.table(o/'canonical_resolution_sensitivity.csv',cross)
    aggs=aggregate(rows);R.table(o/'fixed_control_scores.csv',aggs)
    expected=len(fields)*len(pairs)*len(kinds)*len(ranks)*len(methods)
    op_ok=bool(len(ops)==2*len(fields)*len(pairs) and all(r['operator_pass'] for r in ops))
    numerical_ok=bool(len(rows)==expected and all(r['numerical_pass'] for r in rows+full)
        and all(r['field_pass'] for r in faud) and all(r['metric_pass'] for r in aud)
        and all(r['transfer_pass'] for r in transfer) and all(r['nonlocal_pass'] for r in nonlocal_rows)
        and op_ok)
    summary=dict(stage=STAGE,study=a.study,expected_cases=expected,cases=len(rows),
        numerical_passes=sum(r['numerical_pass'] for r in rows),numerical_pass=numerical_ok,
        mechanics_regression_checks=len(reg),mechanics_regression_passes=sum(r['pass_'] for r in reg),
        rotation_checks=len(rot),rotation_passes=sum(r['pass_'] for r in rot),
        material_fields=len(faud),material_fields_passed=sum(r['field_pass'] for r in faud),
        metric_audits=len(aud),metric_audits_passed=sum(r['metric_pass'] for r in aud),
        transfer_audits=len(transfer),transfer_audits_passed=sum(r['transfer_pass'] for r in transfer),
        operator_samples=len(ops),operator_samples_passed=sum(r['operator_pass'] for r in ops),
        operator_preflight_pass=op_ok,canonical_trace_dofs=10,
        remote_counterexamples=sum(r['same_interface_different_condensed_response'] for r in nonlocal_rows),
        geometric_hodge_changed=False,learned_operator_trained=False,hybrid_FE_NO_validated=False,
        reference_convergence_certified=False,physical_validation=False,
        training_dataset_ready=False,scope='combined smooth synthetic elastic fields; fixed controls and operator export preflight')
    plots(o,rows,fields,aggs);R.dump(o/(STAGE+'_summary.json'),summary)
    with zipfile.ZipFile(o/(STAGE+'_results.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=3) as zz:
        for file in sorted(o.rglob('*')):
            if file.is_file() and file.suffix!='.zip':zz.write(file,file.relative_to(o))
    print(json.dumps(summary,indent=2),flush=True);require(numerical_ok,'Numerical or operator preflight failure')

if __name__=='__main__':
    main()
