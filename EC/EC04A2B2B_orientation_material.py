#!/usr/bin/env python3
"""EC04A2B2B: spatial fiber-orientation elastic FE-FE benchmark.

Physical C(x,z) is integrated at quadrature points in both bulk FE subdomains
and independent conforming references. Geometry, P1 Hodge, incidence,
mortar-adjoint transfer and reduced Galerkin mechanics are kept fixed.
Material weighting changes the enrichment metric ONLY, not the physical law.
Synthetic smooth in-plane orientations with fixed local moduli; no fracture or NO.
"""
import argparse, json, time, zipfile, hashlib, os
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(var,'1')
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import solve, eigh, block_diag
from numpy.polynomial.legendre import leggauss
import EC04A2B1R_scale_matched_operator as R
import EC04A2B2A_heterogeneous_material as B2A
A2,A,F=R.A2,R.A,R.F
STAGE='EC04A2B2B'
ROOT=Path(__file__).resolve().parents[1]
ELL=.08
BT=np.array([[0.,0.],[0.,1.],[1.,0.]])
E1,E3,G13,NU=float(F.E1),float(F.E3),float(F.G13),float(F.NU13)
Ebulk=float(np.linalg.norm(F.C,2))
METRICS=R.METRICS
FLOOR=1e-12
GAIN=.02
TOL=.05
TRAIN_FIELDS=('twist_plus','twist_minus','localized_turn','remote_turn')
TEST_FIELDS=('twist_shift_plus','twist_shift_minus','localized_turn_shift','remote_turn_shift')
SCALAR=R.spec('scalar_contrast',ELL,1.)['method']
DIRECTIONAL=('local_anisotropy','global_tensor','local_diagonal','global_diagonal')
FIELDS=('uniform',)+TRAIN_FIELDS+TEST_FIELDS

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),FLOOR))

def sparse_rel(a,b):
    return float(sp.linalg.norm(a-b)/max(sp.linalg.norm(b),FLOOR))

def angle(x,z,name):
    """Fiber angle in degrees, measured from global +x to material axis 1."""
    x,z=np.broadcast_arrays(np.asarray(x,float),np.asarray(z,float))
    if name=='uniform':return np.zeros_like(x)
    if name.startswith('twist'):
        phase=.10 if 'shift' not in name else .33
        a=44*np.sin(2*np.pi*(z-phase))*(.86+.14*np.cos(np.pi*(x-1)))+9*np.sin(np.pi*(x-1))
        return a if name.endswith('plus') else -a
    if name.startswith('localized_turn'):
        center,width=(.40,.15) if 'shift' not in name else (.68,.11)
        return 55*np.exp(-((z-center)/width)**2-((x-1)/.55)**2)
    if name.startswith('remote_turn'):
        phase=.16 if 'shift' not in name else .39
        return 52*np.sin(np.pi*(x-1)/2)**2*np.cos(np.pi*(z-phase))
    raise ValueError(name)

def strain_transform(theta):
    """Engineering-strain vector in material axes = T @ global strain.
    theta in radians, axes e1=(cos,sin), e3=(-sin,cos).
    Stress uses dual transformation, hence C_global=T^T C_local T.
    """
    c=np.cos(theta);s=np.sin(theta);cc=c*c;ss=s*s;cs=c*s
    T=np.empty(np.shape(c)+(3,3))
    T[...,0,0]=cc;T[...,0,1]=ss;T[...,0,2]=cs
    T[...,1,0]=ss;T[...,1,1]=cc;T[...,1,2]=-cs
    T[...,2,0]=-2*cs;T[...,2,1]=2*cs;T[...,2,2]=cc-ss
    return T

def rotate(C,deg):
    T=strain_transform(np.deg2rad(deg))
    # Congruence (work conjugacy), NOT spatial 3x3 vector similarity.
    return np.swapaxes(T,-1,-2)@C@T

def material(x,z,name):
    return rotate(F.C,angle(x,z,name))

def rotation_audit():
    rows=[]
    def add(name,error,tol=1e-11):
        rows.append(dict(test=name,error=float(error),tolerance=tol,pass_=bool(error<tol)))
    C=np.asarray(F.C);Q=np.eye(3)[[1,0,2]]
    add('zero_angle',rel(rotate(C,0),C))
    add('90_degree_normal_axis_swap',rel(rotate(C,90),Q.T@C@Q))
    theta=np.array([-55.,-29.,0.,17.,45.,71.])
    add('180_degree_periodicity',rel(rotate(C,theta+180),rotate(C,theta)))
    J=np.diag([1.,1.,-1.])
    add('signed_angle_parity',rel(rotate(C,-theta),J@rotate(C,theta)@J))
    E=17000.;nu=.28
    iso=E/(1-nu**2)*np.array([[1,nu,0],[nu,1,0],[0,0,(1-nu)/2]])
    add('isotropic_orientation_invariance',rel(rotate(iso,theta),np.broadcast_to(iso,(len(theta),3,3))))
    add('symmetry',rel(rotate(C,theta),np.swapaxes(rotate(C,theta),-1,-2)))
    eig=np.linalg.eigvalsh(rotate(C,theta));add('positive_definiteness',0. if np.min(eig)>0 else 1.,.5)
    rng=np.random.default_rng(2718)
    for i in range(12):
        th=rng.uniform(-90,90);r=np.deg2rad(th)
        e=rng.normal(size=3);eps=np.array([[e[0],e[2]/2],[e[2]/2,e[1]]])
        c,si=np.cos(r),np.sin(r);P=np.array([[c,-si],[si,c]])
        el=P.T@eps@P;ev=np.array([el[0,0],el[1,1],2*el[0,1]])
        # Independent tensor rotation tests engineering shear factor and energy.
        add(f'strain_tensor_rotation_{i}',rel(strain_transform(r)@e,ev))
        wg=float(e@rotate(C,th)@e);wl=float(ev@C@ev)
        add(f'energy_invariance_{i}',abs(wg-wl)/max(abs(wl),FLOOR))
        sl=C@ev;sig=P@np.array([[sl[0],sl[2]],[sl[2],sl[1]]])@P.T
        sv=np.array([sig[0,0],sig[1,1],sig[0,1]])
        add(f'stress_tensor_rotation_{i}',rel(rotate(C,th)@e,sv))
    return rows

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
            C=material(X+xi*dx/2,Y+eta*dy/2,field)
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

def homogeneous_regression():
    rows=[]
    def record(name,error,tol=1e-8):
        rows.append(dict(test=name,relative_error=error,tolerance=tol,pass_=bool(error<tol)))
    record('constitutive_tensor',rel(material(0,0,'uniform'),F.C),1e-12)
    for ny,nx,left in [(6,6,True),(11,11,False)]:
        y=A.grid(ny,True);b=build(y,left,nx,'uniform');a=A.build(y,left,nx)
        record(f'bulk_K_{ny}',sparse_rel(b['K'],a['K']),1e-12)
        record(f'B2A_bulk_K_{ny}',sparse_rel(b['K'],B2A.build(y,left,nx,'uniform')['K']),1e-12)
        for k in ('H','J','S','C'):
            record(f'{k}_{ny}',rel(b[k],a[k]))
    k=['smooth','localized'];a=A2.reference(32,16,k);b=reference(32,16,k,'uniform')
    for load in k:
        for field in ('v','fl','fr','energy'):
            record(f'monolithic_{load}_{field}',rel(np.asarray(b[load][field]),np.asarray(a[load][field])))
    return rows

def specs():
    return [R.geom(.04),R.geom(.08),R.geom(.16),R.lumped(),R.schur(),
            R.spec('raw_tensor',ELL),
            *(R.spec(k,ELL,a) for k in ('scalar_contrast','local_diagonal','global_diagonal','local_anisotropy','global_tensor')
              for a in (.25,1.))]

def edge_data(s,field):
    # Average A_Gamma(z)=BT^T C(1,z) BT on each source edge using 3-pt Gauss.
    h=np.diff(s);q,w=leggauss(3)
    z=(s[:-1]+s[1:])[:,None]/2+h[:,None]*q[None,:]/2
    C=material(np.ones_like(z),z,field)
    Ae=np.einsum('q,aqij->aij',w,np.einsum('ij,aqik,kl->aqjl',BT,C,BT))/2
    te=np.trace(Ae,axis1=1,axis2=2)/2
    Emean=float(h@te/h.sum())
    return Ae,te,Emean

def metric(m,spec,field,edges):
    Ae,te,Emean=edges;h=np.diff(m['s']);M=m['M']
    I=np.broadcast_to(np.eye(2),Ae.shape)
    k=spec['kind'];ell=spec['ell_mm'];a=spec['alpha']
    if k=='schur_diagonal':
        G=np.diag(np.diag(m['K'])); W=None;H=None
    else:
        if k in ('geometric','lumped'):W=I
        elif k=='raw_tensor':W=Ae/Ebulk
        elif k=='scalar_contrast':W=(1-a)*I+a*(te/Emean)[:,None,None]*I
        elif k in ('local_anisotropy','local_diagonal'):
            T=Ae if k=='local_anisotropy' else Ae*I
            W=(1-a)*I+a*T/te[:,None,None]
        elif k in ('global_tensor','global_diagonal'):
            T=Ae if k=='global_tensor' else Ae*I
            W=(1-a)*I+a*T/Emean
        else:raise ValueError(k)
        Dv=np.kron(A.inc(len(m['s'])),np.eye(2))
        H=Dv.T@block_diag(*(W/h[:,None,None]))@Dv
        mass=np.diag(M.sum(1)) if k=='lumped' else M
        G=mass+ell**2*H
    eig=eigh(G,eigvals_only=True);sym=rel(G,G.T)
    null=geom_error=trace_error=0.;min_w=None;mean_w=None
    if W is not None:
        const=np.kron(np.ones((len(m['s']),1)),np.eye(2))
        null=float(np.linalg.norm(H@const)/max(np.linalg.norm(H),FLOOR))
        if k in ('geometric','lumped'):geom_error=rel(H,m['H'])
        wt=np.trace(W,axis1=1,axis2=2)/2;mean_w=float(h@wt/h.sum())
        expected=Emean/Ebulk if k=='raw_tensor' else 1.
        trace_error=abs(mean_w-expected)
        if k in ('local_anisotropy','local_diagonal'):trace_error=max(trace_error,float(np.max(abs(wt-1))))
        min_w=float(np.min(np.linalg.eigvalsh(W)))
    ok=bool(eig[0]>0 and max(sym,null,geom_error,trace_error)<1e-10 and (min_w is None or min_w>0))
    return G,dict(metric_pass=ok,min_eigenvalue=float(eig[0]),condition=float(eig[-1]/eig[0]),
                  symmetry_error=sym,constant_nullspace_error=null,geometry_error=geom_error,
                  expected_mean_weight_error=trace_error,min_edge_weight_eig=min_w,
                  mean_edge_weight=mean_w,mean_interface_modulus_MPa=Emean,
                  H_norm_ratio=None if H is None else float(np.linalg.norm(H)/np.linalg.norm(m['H'])))

def field_audit(field):
    x,z=np.meshgrid(np.linspace(0,2,129),np.linspace(0,1,129))
    C=material(x,z,field);eig=np.linalg.eigvalsh(C)
    th=angle(x,z,field);u=np.linspace(0,1,257)
    trace=material(np.ones_like(u),u,field)
    base=np.broadcast_to(F.C,trace.shape)
    sym=rel(C,np.swapaxes(C,-1,-2))
    return dict(material=field,angle_min_deg=float(th.min()),angle_max_deg=float(th.max()),
        E1_MPa=E1,E3_MPa=E3,G13_MPa=G13,nu13=NU,
        min_C_eig_MPa=float(eig.min()),max_C_eig_MPa=float(eig.max()),
        max_C16_abs_MPa=float(np.max(abs(C[...,0,2]))),max_C26_abs_MPa=float(np.max(abs(C[...,1,2]))),
        tensor_symmetry_error=sym,interface_C_delta_from_uniform=rel(trace,base),
        bulk_C_delta_from_uniform=rel(C,np.broadcast_to(F.C,C.shape)),
        field_pass=bool(eig.min()>0 and np.isfinite(C).all() and sym<1e-12))

def mirror_audit(positive,negative,mesh):
    # Local scalar and diagonal weights cannot distinguish angle sign,
    # but the off-diagonal orientation contribution reverses.
    Ap,tp,ep=positive;An,tn,en=negative
    J=np.diag([-1.,1.])
    diag_p=np.diagonal(Ap,axis1=1,axis2=2);diag_n=np.diagonal(An,axis1=1,axis2=2)
    scalar_delta=rel(tp/ep,tn/en)
    diag_delta=rel(diag_p/ep,diag_n/en)
    parity=rel(An,J@Ap@J)
    tensor_delta=rel(An/en,Ap/ep)
    return dict(mesh=mesh,scalar_weight_delta=scalar_delta,diagonal_weight_delta=diag_delta,
      tensor_sign_parity_error=parity,full_tensor_weight_delta=tensor_delta,
      mirror_pass=bool(max(scalar_delta,diag_delta,parity)<1e-11 and tensor_delta>1e-5))

def matched_key(r):return (r['material'],r['mesh'],r['load'],r['rank'])
def means(rows,method,materials=None):
    sub=[r for r in rows if r['method']==method and r['material']!='uniform'
         and r['load']!='affine' and (materials is None or r['material'] in materials)]
    require(sub,'No matched nonaffine heterogeneous cases')
    return {m:float(np.mean([r[m] for r in sub])) for m in METRICS}

def score(rows,spec,geo_best,materials=None):
    x=means(rows,spec['method'],materials)
    ms=[('fixed_geo',R.geom()['method']),('best_geo',geo_best)]
    if spec['method']!=SCALAR:ms.append(('frozen_scalar',SCALAR))
    if spec['kind'] in ('global_tensor','local_anisotropy'):
        diag_kind='global_diagonal' if spec['kind']=='global_tensor' else 'local_diagonal'
        ms.append(('matched_diagonal',R.spec(diag_kind,ELL,spec['alpha'])['method']))
    out=dict(**spec,material_group='all_rotated' if materials is None else materials[0])
    gate=True
    for metric_name,val in x.items():out[metric_name+'_mean']=val
    for name,baseline in ms:
        y=means(rows,baseline,materials);out[name+'_method']=baseline
        for m in METRICS:
            ratio=x[m]/max(y[m],FLOOR)
            out[name+'_'+m+'_ratio']=ratio
            gate &= ratio <= (1-GAIN if m=='strong_traction_relative' else 1+TOL)
    out['advantage_gate']=bool(gate)
    return out

def paired(rows):
    ix={(matched_key(r),r['method']):r for r in rows};out=[]
    for r in rows:
        controls=[('fixed_geo',R.geom()['method']),('frozen_scalar',SCALAR)]
        if r['kind'] in ('global_tensor','local_anisotropy'):
            dk='global_diagonal' if r['kind']=='global_tensor' else 'local_diagonal'
            controls.append(('matched_diagonal',R.spec(dk,ELL,r['alpha'])['method']))
        for role,name in controls:
            if r['method']==name:continue
            b=ix[matched_key(r),name]
            out.append(dict(material=r['material'],mesh=r['mesh'],load=r['load'],rank=r['rank'],
                candidate=r['method'],baseline=name,comparison=role,
                **{m+'_delta':r[m]-b[m] for m in METRICS}))
    return out

def plots(o,rows,fields,methods):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x,z=np.meshgrid(np.linspace(0,2,151),np.linspace(0,1,81))
    fig,axs=plt.subplots(1,len(fields),figsize=(3.3*len(fields),3.8),squeeze=False)
    for field,ax in zip(fields,axs.ravel()):
        th=angle(x,z,field)
        im=ax.pcolormesh(x,z,th,vmin=-55,vmax=55,cmap='coolwarm',shading='auto')
        xx,zz=np.meshgrid(np.linspace(.06,1.94,14),np.linspace(.08,.92,7))
        t=np.deg2rad(angle(xx,zz,field))
        ax.quiver(xx,zz,np.cos(t),np.sin(t),color='#202020',pivot='mid',scale=19,width=.006,
                  headwidth=0,headlength=0,headaxislength=0)
        ax.axvline(1,c='white',lw=1,ls='--');ax.set(title=field,aspect='equal',xlabel='x (mm)',ylabel='z (mm)')
    fig.colorbar(im,ax=list(axs.ravel()),shrink=.65,label='Fiber angle (degrees)')
    fig.subplots_adjust(wspace=.5,right=.89)
    fig.savefig(o/'plots'/'01_orientation_fields.png',dpi=140);plt.close(fig)
    labels=[m['method'] for m in methods]
    for mi,metric_name in enumerate(METRICS[:2],2):
        mat=np.array([[100*np.mean([r[metric_name] for r in rows if r['material']==f
              and r['method']==m and r['load']!='affine']) for m in labels] for f in fields])
        fig,ax=plt.subplots(figsize=(13,1.1*len(fields)+2.8))
        im=ax.imshow(mat,aspect='auto',cmap='viridis_r')
        ax.set_xticks(range(len(labels)),labels,rotation=60,ha='right',fontsize=8)
        ax.set_yticks(range(len(fields)),fields);ax.set_title(metric_name.replace('_',' ')+' (%)')
        for i in range(len(fields)):
            for j in range(len(labels)):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=7,
                                     color='black' if mat[i,j]<.45*(mat.max()+mat.min()) else 'white')
        fig.colorbar(im,ax=ax,label='%');fig.tight_layout()
        fig.savefig(o/'plots'/f'{mi:02d}_{metric_name}.png',dpi=130);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',required=True,choices=('check','pilot','standard'))
    p.add_argument('--previous',type=Path,default=ROOT/'Results'/'EC04A2B2A_heterogeneous_standard')
    p.add_argument('--pilot',type=Path,help='B2B pilot folder/zip for standard')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    old=R.get_json(a.previous,'EC04A2B2A_summary.json')
    lock=R.get_json(a.previous,'source_hashes.json')
    require(old['stage']=='EC04A2B2A' and old['study']=='standard' and old['numerical_pass']
            and old['standard_advantage_gate'] and old['selected_candidate']['method']==SCALAR,
            'Need accepted B2A standard with frozen scalar baseline')
    hashes=dict(script=R.sha(__file__),EC04A2B2A_script=R.sha(B2A.__file__),EC04A2B1R_script=R.sha(R.__file__),
        EC04A2_script=R.sha(A2.__file__),EC04A1_script=R.sha(A.__file__),mechanical_script=R.sha(F.__file__))
    for n in ('EC04A2B1R_script','EC04A2_script','EC04A1_script','mechanical_script'):
        require(hashes[n]==lock[n],f'{n}: B2A provenance mismatch')
    require(hashes['EC04A2B2A_script']==lock['script'],'B2A script hash mismatch')
    fields=['uniform',*TRAIN_FIELDS] if a.study!='standard' else ['uniform',*TEST_FIELDS]
    pairs={'check':[(12,23,True)],'pilot':[(6,11,False),(6,11,True),(11,6,True)],
           'standard':[(8,15,False),(10,19,True),(12,23,False),(23,12,True)]}[a.study]
    kinds=['affine','localized'] if a.study=='check' else ['affine','smooth','localized','bending']
    ranks=[6] if a.study=='check' else ([6,10] if a.study=='pilot' else [6,10,12])
    methods=specs();selected=None;frozen_geo=None
    if a.study=='standard':
        require(a.pilot is not None,'--pilot required')
        prev=R.get_json(a.pilot,STAGE+'_summary.json')
        pl=R.get_json(a.pilot,'source_hashes.json')
        require(prev['study']=='pilot' and prev['numerical_pass'],
                'B2B pilot numerical/audit checks must pass')
        require(all(pl[n]==hashes[n] for n in hashes),'Pilot source mismatch')
        selected=prev['selected_candidate'];frozen_geo=prev['best_geometric_control']
        require(selected is None or (selected in methods and selected['kind'] in DIRECTIONAL),
                'Invalid frozen directional candidate')
        require(frozen_geo in [R.geom(e)['method'] for e in (.04,.08,.16)],'Invalid frozen geometry')
    o=a.out or ROOT/'Results'/f'{STAGE}_orientation_{a.study}'
    require(not o.exists() or (o.is_dir() and not any(o.iterdir())),f'Protected existing output: {o}')
    (o/'plots').mkdir(parents=True);(o/'interfaces').mkdir()
    R.dump(o/'source_hashes.json',{**hashes,'previous_summary_sha256':
        hashlib.sha256(R.read_archive(a.previous,'EC04A2B2A_summary.json')).hexdigest()})
    R.dump(o/'experiment_plan.json',dict(stage=STAGE,study=a.study,materials=fields,
        pairs=pairs,loads=kinds,ranks=ranks,methods=methods,reference_levels=[[64,32],[128,64]],
        quadrature_order=3,physical_geometry='two unit-square halves in [0,2]x[0,1], unit width',
        metric_gate=dict(traction_relative_gain=GAIN,max_other_metric_increase=TOL,
                         controls='fixed geometry, pilot-best geometry, frozen B2A scalar, same-alpha diagonal for full tensor',
                         aggregation='matched heterogeneous nonaffine cases, ratio of mean metrics'),
        selected_candidate=selected,selection_policy='Pilot may select only an eligible orientation-dependent candidate. Standard always runs fixed controls after numerical pilot pass; if no candidate was selected its directional advantage gate remains false. All other standard comparisons are descriptive, no retuning.',scope='synthetic smooth in-plane orientation; fixed material-axis moduli'))
    reg=homogeneous_regression();R.table(o/'homogeneous_regression.csv',reg)
    require(all(r['pass_'] for r in reg),'Homogeneous regression failure')
    rot=rotation_audit();R.table(o/'rotation_audit.csv',rot)
    require(all(r['pass_'] for r in rot),'Tensor rotation audit failure')
    mirror_edges={};mirror_rows=[];mirror_responses={};mirror_response_rows=[]
    rows=[];refs=[];aud=[];transfer=[];full=[];faud=[];nonlocal_rows=[]
    uniform={};uniform_responses={};response_rows=[]
    for field in fields:
        print('Building references for',field,flush=True)
        fa=field_audit(field);faud.append(fa)
        fine=reference(128,64,kinds,field);coarse=reference(64,32,kinds,field)
        refs.extend(dict(material=field,**r) for r in R.reference_rows(coarse,fine,kinds))
        for ns,nt,graded in pairs:
            s,t=A.grid(ns,graded),A.grid(nt,graded)
            mesh=f'S{ns}_T{nt}_G{int(graded)}'
            m=A2.model(build(s,True,ns,field),build(t,False,nt,field))
            K,M,V=m['K'],m['M'],m['V']
            transfer.append(dict(material=field,**R.transfer_audit(m,mesh)))
            edges=edge_data(s,field)
            if field.startswith('twist'):
                if field.endswith('plus'):mirror_edges[mesh]=(edges,K.copy())
                else:
                    pe,pk=mirror_edges[mesh]
                    ar=mirror_audit(pe,edges,mesh)
                    ar['condensed_operator_relative_delta']=rel(K,pk)
                    ar['mirror_pass']=bool(ar['mirror_pass'] and ar['condensed_operator_relative_delta']>1e-5)
                    mirror_rows.append(ar)
            if field=='uniform':uniform[mesh]=(K.copy(),M.copy(),m['H'].copy(),V.copy(),edges[0].copy())
            K0,M0,H0,V0,Ae0=uniform[mesh]
            kd=rel(K,K0);md=rel(M,M0);hd=rel(m['H'],H0);vd=rel(V,V0);ed=rel(edges[0],Ae0)
            remote_good=(ed<1e-12 and kd>1e-5) if field.startswith('remote') else True
            nonlocal_rows.append(dict(material=field,mesh=mesh,interface_A_delta=ed,
                bulk_condensed_operator_delta=kd,geometric_mass_delta=md,geometric_H_delta=hd,
                mortar_map_delta=vd,same_interface_different_condensed_response=bool(ed<1e-12 and kd>1e-5),
                nonlocal_audit_pass=bool(max(md,hd,vd)<1e-12 and remote_good)))
            G={}
            for ss in methods:
                G[ss['method']],audit=metric(m,ss,field,edges)
                aud.append(dict(material=field,mesh=mesh,**ss,**audit))
            for load in kinds:
                L,Rr=m['L'],m['R'];al,ar=A.load(s,0,load),A.load(t,2,load)
                g=L['C']@al+V.T@(Rr['C']@ar)
                vfull=solve(K,-g,assume_a='pos')
                _,el,_,_,_=A.state(L,vfull,al);_,er,_,_,_=A.state(Rr,V@vfull,ar);fe=el+er
                Zfull=A2.extend(np.empty((len(K),0)),np.eye(len(K)),M,len(K))
                fr,arr=A2.diagnostics(m,load,vfull,g,Zfull,fine[load],vfull,fe)
                # Compare DtN responses at the SAME prescribed interface trace
                # and exterior BC. The remote field has identical local C(1,z).
                response_key=(mesh,load)
                if field=='uniform':
                    uniform_responses[response_key]=(vfull.copy(),
                        (L['S']@vfull+L['C']@al).copy(),
                        (Rr['S']@(V@vfull)+Rr['C']@ar).copy())
                v0,fl0,fr0=uniform_responses[response_key]
                fl_fixed=L['S']@v0+L['C']@al
                fr_fixed=Rr['S']@(V@v0)+Rr['C']@ar
                response_rows.append(dict(material=field,mesh=mesh,load=load,
                    interface_A_delta=ed,prescribed_trace_delta=0.,
                    fixed_trace_left_reaction_relative_delta=rel(fl_fixed,fl0),
                    fixed_trace_right_reaction_relative_delta=rel(fr_fixed,fr0),
                    fixed_trace_left_reaction_delta_N=float(np.linalg.norm(fl_fixed-fl0)),
                    fixed_trace_right_reaction_delta_N=float(np.linalg.norm(fr_fixed-fr0)),
                    full_mortar_trace_delta_from_uniform=rel(vfull,v0)))
                if field.startswith('twist'):
                    if field.endswith('plus'):mirror_responses[response_key]=(fl_fixed.copy(),fr_fixed.copy())
                    else:
                        fp,rp=mirror_responses[response_key]
                        mirror_response_rows.append(dict(mesh=mesh,load=load,
                            prescribed_trace_delta=0.,scalar_weight_delta=0.,
                            left_reaction_relative_delta=rel(fl_fixed,fp),
                            right_reaction_relative_delta=rel(fr_fixed,rp)))
                full.append(dict(material=field,mesh=mesh,load=load,rank=len(K),
                                 numerical_pass=R.numerical_pass(fr),**fr))
                if a.study=='check':
                    np.savez_compressed(o/'interfaces'/f'{field}_{mesh}_{load}_full.npz',
                                        s=s,t=t,P=m['P'],A_interface_edges=edges[0],**arr)
                for rank in ranks:
                    for ss in methods:
                        st=time.perf_counter();Z,solves,fallback=R.basis(m,G[ss['method']],rank,g)
                        v=A2.reduced(K,g,Z);r,arr=A2.diagnostics(m,load,v,g,Z,fine[load],vfull,fe)
                        rows.append(dict(material=field,mesh=mesh,load=load,rank=rank,full_rank=len(K),
                            **ss,**r,numerical_pass=R.numerical_pass(r),
                            runtime_s=time.perf_counter()-st,enrichment_reduced_solves=solves,
                            rank_fill_fallbacks=fallback,
                            traction_delta_from_full_mortar=r['strong_traction_relative']-fr['strong_traction_relative']))
                        if a.study=='check':
                            np.savez_compressed(o/'interfaces'/f"{field}_{mesh}_{load}_{ss['method']}_R{rank}.npz",
                                                s=s,t=t,P=m['P'],A_interface_edges=edges[0],**arr)
            print(field,mesh,'completed',len(rows),flush=True)
        R.table(o/'case_metrics.csv',rows)
    R.table(o/'reference_refinement.csv',refs);R.table(o/'material_field_audit.csv',faud)
    R.table(o/'material_operator_audit.csv',aud);R.table(o/'transfer_audit.csv',transfer)
    R.table(o/'full_mortar_controls.csv',full);R.table(o/'nonlocal_interface_audit.csv',nonlocal_rows)
    R.table(o/'paired_comparisons.csv',paired(rows))
    R.table(o/'fixed_trace_response_audit.csv',response_rows)
    R.table(o/'orientation_sign_audit.csv',mirror_rows)
    R.table(o/'orientation_sign_response.csv',mirror_response_rows)
    expected=len(fields)*len(pairs)*len(kinds)*len(ranks)*len(methods)
    numerical_ok=bool(len(rows)==expected and all(r['numerical_pass'] for r in rows+full)
        and all(r['metric_pass'] for r in aud) and all(r['field_pass'] for r in faud)
        and all(r['transfer_pass'] for r in transfer) and all(r['nonlocal_audit_pass'] for r in nonlocal_rows)
        and len(mirror_rows)==len(pairs) and all(r['mirror_pass'] for r in mirror_rows))
    geo_best=frozen_geo or min([R.geom(e)['method'] for e in (.04,.08,.16)],
                             key=lambda m:means(rows,m)['strong_traction_relative'])
    candidates=[s for s in methods if s['kind'] in DIRECTIONAL or s['method']==SCALAR]
    scores=[score(rows,s,geo_best) for s in candidates]
    byfield=[score(rows,s,geo_best,[f]) for s in candidates for f in fields if f!='uniform']
    R.table(o/'candidate_scores.csv',scores);R.table(o/'per_material_scores.csv',byfield)
    if a.study=='pilot' and numerical_ok:
        eligible=[sc for sc in scores if sc['advantage_gate'] and sc['kind'] in DIRECTIONAL]
        if eligible:
            winner=min(eligible,key=lambda r:(r['strong_traction_relative_mean'],r['method']))
            selected=next(s for s in candidates if s['method']==winner['method'])
    pilot_gate=bool(a.study=='pilot' and selected is not None and numerical_ok)
    standard_gate=bool(a.study=='standard' and numerical_ok and selected is not None and
        next(r['advantage_gate'] for r in scores if r['method']==selected['method']))
    summary=dict(stage=STAGE,study=a.study,expected_cases=expected,cases=len(rows),
        numerical_passes=sum(r['numerical_pass'] for r in rows),numerical_pass=numerical_ok,
        homogeneous_regression_checks=len(reg),homogeneous_regression_passes=sum(r['pass_'] for r in reg),
        material_fields=len(faud),material_fields_passed=sum(r['field_pass'] for r in faud),
        operator_audits=len(aud),operator_audits_passed=sum(r['metric_pass'] for r in aud),
        transfer_audits=len(transfer),transfer_audits_passed=sum(r['transfer_pass'] for r in transfer),
        remote_counterexamples=sum(r['same_interface_different_condensed_response'] for r in nonlocal_rows),
        best_geometric_control=geo_best,selected_candidate=selected,
        pilot_advantage_gate=pilot_gate,standard_advantage_gate=standard_gate,
        rotation_audit_checks=len(rot),rotation_audit_passes=sum(r['pass_'] for r in rot),
        orientation_sign_audits=len(mirror_rows),orientation_sign_audits_passed=sum(r['mirror_pass'] for r in mirror_rows),
        frozen_scalar_advantage_gate=bool(numerical_ok and next(r['advantage_gate'] for r in scores if r['method']==SCALAR)),
        selected_directional_candidate=selected,
        reference_convergence_certified=False,geometric_hodge_changed=False,
        actual_bulk_material_varies=True,learned_operator_trained=False,
        hybrid_FE_NO_validated=False,physical_validation=False,
        scope='Smooth synthetic rotated orthotropic plane stress FE-FE, fixed material-axis moduli, not fracture.')
    plots(o,rows,fields,methods);R.dump(o/(STAGE+'_summary.json'),summary)
    with zipfile.ZipFile(o/(STAGE+'_results.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(o.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
    print(json.dumps(summary,indent=2),flush=True);require(numerical_ok,'Numerical check failure')

if __name__=='__main__':main()
