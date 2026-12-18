#!/usr/bin/env python3
"""EC04A2B2A: heterogeneous aligned-orthotropic elastic FE-FE benchmark.

Physical C(x,z) is integrated at quadrature points in both bulk FE subdomains
and independent conforming references. Geometry, P1 Hodge, incidence,
mortar-adjoint transfer and reduced Galerkin mechanics are kept fixed.
Material weighting changes the enrichment metric ONLY, not the physical law.
Synthetic positive elastic fields; no measured damage, PF-CZM or learned NO.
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
A2,A,F=R.A2,R.A,R.F
STAGE='EC04A2B2A'
ROOT=Path(__file__).resolve().parents[1]
ELL=.08
BT=np.array([[0.,0.],[0.,1.],[1.,0.]])
E1,E3,G13,NU=float(F.E1),float(F.E3),float(F.G13),float(F.NU13)
Ebulk=float(np.linalg.norm(F.C,2))
METRICS=R.METRICS
FLOOR=1e-12
GAIN=.02
TOL=.05
TRAIN_FIELDS=('scalar_wave','graded','soft_band','remote')
TEST_FIELDS=('scalar_wave_shift','graded_reverse','soft_band_shift','remote_shift')
FIELDS=('uniform',)+TRAIN_FIELDS+TEST_FIELDS

def require(ok,msg):
    if not ok:raise RuntimeError(msg)

def rel(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),FLOOR))

def sparse_rel(a,b):
    return float(sp.linalg.norm(a-b)/max(sp.linalg.norm(b),FLOOR))

def scales(x,z,name):
    """Dimensionless multipliers on E1,E3,G13; varying Poisson not assumed."""
    x,z=np.broadcast_arrays(np.asarray(x,float),np.asarray(z,float))
    one=np.ones_like(x)
    if name=='uniform':return one,one,one
    if name.startswith('scalar_wave'):
        phase=.10 if name=='scalar_wave' else .31
        q=1+.55*np.sin(2*np.pi*(z-phase))*(.85+.15*np.cos(np.pi*(x-1)))
        return q,q,q
    if name.startswith('graded'):
        sign=1 if name=='graded' else -1
        return (1+sign*.45*(2*z-1)+.12*np.sin(np.pi*(x-1)),
                1-sign*.40*(2*z-1)+.10*np.cos(np.pi*(x-1)),
                1+.40*np.sin(2*np.pi*(z-(.18 if sign==1 else .36))))
    if name.startswith('soft_band'):
        center,width=(.40,.15) if name=='soft_band' else (.68,.11)
        q=np.exp(-((z-center)/width)**2-((x-1)/.55)**2)
        return 1-.25*q,1-.55*q,1-.70*q
    if name.startswith('remote'):
        # EXACTLY uniform at x=1; physically different inside both subdomains.
        phase=.16 if name=='remote' else .39
        q=np.sin(np.pi*(x-1)/2)**2
        return (1+.48*q*np.sin(2*np.pi*(z-phase)),
                1-.40*q*np.cos(2*np.pi*(z-phase)),
                1-.55*q*(.5+.5*np.sin(2*np.pi*(z-phase))))
    raise ValueError(name)

def material(x,z,name):
    """K11 engineering shear [eps_xx,eps_zz,gamma_xz], plane stress."""
    a,b,c=scales(x,z,name)
    e1,e3,g=E1*a,E3*b,G13*c
    den=1-NU**2*e3/e1
    require(np.min(e1)>0 and np.min(e3)>0 and np.min(g)>0 and np.min(den)>0,'non-SPD parameters')
    C=np.zeros(e1.shape+(3,3))
    C[...,0,0]=e1/den;C[...,1,1]=e3/den
    C[...,0,1]=C[...,1,0]=NU*e3/den
    C[...,2,2]=g
    return C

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
            *(R.spec(k,ELL,a) for k in ('scalar_contrast','local_anisotropy','global_tensor')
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
        elif k=='local_anisotropy':W=(1-a)*I+a*Ae/te[:,None,None]
        elif k=='global_tensor':W=(1-a)*I+a*Ae/Emean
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
        if k=='local_anisotropy':trace_error=max(trace_error,float(np.max(abs(wt-1))))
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
    a,b,c=scales(x,z,field);u=np.linspace(0,1,257)
    trace=material(np.ones_like(u),u,field)
    base=np.broadcast_to(F.C,trace.shape)
    return dict(material=field,E1_min=float(E1*a.min()),E1_max=float(E1*a.max()),
        E3_min=float(E3*b.min()),E3_max=float(E3*b.max()),G13_min=float(G13*c.min()),
        G13_max=float(G13*c.max()),min_C_eig_MPa=float(eig.min()),
        max_C_eig_MPa=float(eig.max()),interface_C_delta_from_uniform=rel(trace,base),
        bulk_C_delta_from_uniform=rel(C,np.broadcast_to(F.C,C.shape)),
        field_pass=bool(eig.min()>0 and np.isfinite(C).all()))

def matched_key(r):return (r['material'],r['mesh'],r['load'],r['rank'])
def means(rows,method,materials=None):
    sub=[r for r in rows if r['method']==method and r['material']!='uniform'
         and r['load']!='affine' and (materials is None or r['material'] in materials)]
    require(sub,'No matched nonaffine heterogeneous cases')
    return {m:float(np.mean([r[m] for r in sub])) for m in METRICS}

def score(rows,spec,geo_best,materials=None):
    x=means(rows,spec['method'],materials)
    ms=[('fixed_geo',R.geom()['method']),('best_geo',geo_best)]
    if spec['kind']=='global_tensor':
        ms.append(('matched_scalar',R.spec('scalar_contrast',ELL,spec['alpha'])['method']))
    out=dict(**spec,material_group='all_heterogeneous' if materials is None else materials[0])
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
        controls=[('fixed_geo',R.geom()['method'])]
        if r['kind']=='global_tensor':
            controls.append(('matched_scalar',R.spec('scalar_contrast',ELL,r['alpha'])['method']))
            controls.append(('matched_local_anisotropy',R.spec('local_anisotropy',ELL,r['alpha'])['method']))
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
    fig,axs=plt.subplots(len(fields),3,figsize=(11,2.6*len(fields)),squeeze=False)
    for i,field in enumerate(fields):
        for ax,a,n in zip(axs[i],scales(x,z,field),('E1/E1_ref','E3/E3_ref','G13/G13_ref')):
            im=ax.pcolormesh(x,z,a,vmin=.3,vmax=1.65,cmap='viridis',shading='auto')
            ax.axvline(1,c='white',lw=1,ls='--');ax.set(title=f'{field}: {n}',aspect='equal',xlabel='x (mm)',ylabel='z (mm)')
    fig.colorbar(im,ax=list(axs.ravel()),shrink=.8,label='Multiplier')
    fig.subplots_adjust(hspace=.65,wspace=.4,right=.90)
    fig.savefig(o/'plots'/'01_material_fields.png',dpi=120);plt.close(fig)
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
    p.add_argument('--previous',type=Path,default=ROOT/'Results'/'EC04A2B1R_scale_matched_pilot')
    p.add_argument('--pilot',type=Path,help='B2A pilot folder/zip for standard')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    old=R.get_json(a.previous,'EC04A2B1R_summary.json')
    lock=R.get_json(a.previous,'source_hashes.json')
    require(old['stage']=='EC04A2B1R' and old['study']=='pilot' and old['numerical_pass'],
            'Need completed B1R pilot numerical checks (advantage need not pass)')
    hashes=dict(script=R.sha(__file__),EC04A2B1R_script=R.sha(R.__file__),
        EC04A2_script=R.sha(A2.__file__),EC04A1_script=R.sha(A.__file__),mechanical_script=R.sha(F.__file__))
    for n in ('EC04A2_script','EC04A1_script','mechanical_script'):
        require(hashes[n]==lock[n],f'{n}: B1R provenance mismatch')
    require(hashes['EC04A2B1R_script']==lock['script'],'B1R script hash mismatch')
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
        require(prev['study']=='pilot' and prev['numerical_pass'] and prev['pilot_advantage_gate'],
                'No eligible material-aware candidate; standard is blocked')
        require(all(pl[n]==hashes[n] for n in hashes),'Pilot source mismatch')
        selected=prev['selected_candidate'];frozen_geo=prev['best_geometric_control']
        require(selected in methods and selected['kind'] in ('scalar_contrast','local_anisotropy','global_tensor'),
                'Invalid frozen candidate')
        require(frozen_geo in [R.geom(e)['method'] for e in (.04,.08,.16)],'Invalid frozen geometry')
    o=a.out or ROOT/'Results'/f'{STAGE}_heterogeneous_{a.study}'
    require(not o.exists() or (o.is_dir() and not any(o.iterdir())),f'Protected existing output: {o}')
    (o/'plots').mkdir(parents=True);(o/'interfaces').mkdir()
    R.dump(o/'source_hashes.json',{**hashes,'previous_summary_sha256':
        hashlib.sha256(R.read_archive(a.previous,'EC04A2B1R_summary.json')).hexdigest()})
    R.dump(o/'experiment_plan.json',dict(stage=STAGE,study=a.study,materials=fields,
        pairs=pairs,loads=kinds,ranks=ranks,methods=methods,reference_levels=[[64,32],[128,64]],
        quadrature_order=3,physical_geometry='two unit-square halves in [0,2]x[0,1], unit width',
        metric_gate=dict(traction_relative_gain=GAIN,max_other_metric_increase=TOL,
                         controls='fixed geometry, best geometry, same-alpha scalar for global tensor',
                         aggregation='matched heterogeneous nonaffine cases, ratio of mean metrics'),
        selected_candidate=selected,selection_policy='Exploratory pilot selects eligible scalar or tensor candidate; standard evaluates only the frozen winner for its primary gate.',scope='synthetic smooth elastic heterogeneity, no new material calibration'))
    reg=homogeneous_regression();R.table(o/'homogeneous_regression.csv',reg)
    require(all(r['pass_'] for r in reg),'Homogeneous regression failure')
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
    expected=len(fields)*len(pairs)*len(kinds)*len(ranks)*len(methods)
    numerical_ok=bool(len(rows)==expected and all(r['numerical_pass'] for r in rows+full)
        and all(r['metric_pass'] for r in aud) and all(r['field_pass'] for r in faud)
        and all(r['transfer_pass'] for r in transfer) and all(r['nonlocal_audit_pass'] for r in nonlocal_rows))
    geo_best=frozen_geo or min([R.geom(e)['method'] for e in (.04,.08,.16)],
                             key=lambda m:means(rows,m)['strong_traction_relative'])
    candidates=[s for s in methods if s['kind'] in ('scalar_contrast','local_anisotropy','global_tensor')]
    scores=[score(rows,s,geo_best) for s in candidates]
    byfield=[score(rows,s,geo_best,[f]) for s in candidates for f in fields if f!='uniform']
    R.table(o/'candidate_scores.csv',scores);R.table(o/'per_material_scores.csv',byfield)
    if a.study=='pilot' and numerical_ok:
        eligible=[sc for sc in scores if sc['advantage_gate']]
        if eligible:
            winner=min(eligible,key=lambda r:(r['strong_traction_relative_mean'],r['method']))
            selected=next(s for s in candidates if s['method']==winner['method'])
    pilot_gate=bool(a.study=='pilot' and selected is not None and numerical_ok)
    standard_gate=bool(a.study=='standard' and numerical_ok and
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
        pilot_scalar_advantage_gate=bool(a.study=='pilot' and numerical_ok and any(r['advantage_gate'] and r['kind']=='scalar_contrast' for r in scores)),
        pilot_tensor_advantage_gate=bool(a.study=='pilot' and numerical_ok and any(r['advantage_gate'] and r['kind'] in ('local_anisotropy','global_tensor') for r in scores)),
        reference_convergence_certified=False,geometric_hodge_changed=False,
        actual_bulk_material_varies=True,learned_operator_trained=False,
        hybrid_FE_NO_validated=False,physical_validation=False,
        scope='Smooth synthetic heterogeneous aligned-orthotropic plane stress FE-FE, not fracture.')
    plots(o,rows,fields,methods);R.dump(o/(STAGE+'_summary.json'),summary)
    with zipfile.ZipFile(o/(STAGE+'_results.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(o.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
    print(json.dumps(summary,indent=2),flush=True);require(numerical_ok,'Numerical check failure')

if __name__=='__main__':main()
