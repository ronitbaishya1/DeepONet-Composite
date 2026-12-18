#!/usr/bin/env python3
"""Nested Q4 elastic operator convergence; no learning or fracture."""
import argparse, csv, json, time, zipfile, hashlib
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
from scipy.linalg import block_diag
from scipy.interpolate import RegularGridInterpolator
from numpy.polynomial.legendre import leggauss
E1,E3,G13,NU=22506.9,10810.,3239.5,.3
def require(ok,msg):
    if not ok:raise RuntimeError(msg)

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

def local_material(x,z,name):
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
FIELDS={'uniform':('uniform','uniform'),'correlated_shift':('scalar_wave_shift','twist_shift_plus'),'different_pattern_shift':('graded_reverse','twist_shift_minus'),'localized_combined_shift':('soft_band_shift','localized_turn_shift'),'remote_combined_shift':('remote_shift','remote_turn_shift')}
REF=np.linalg.norm(local_material(0,0,'uniform'),2)
def material(x,z,field):
    a,b=FIELDS[field];return rotate(local_material(x,z,a),angle(x,z,b))
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30))
def projection(y,c):return np.kron(np.stack([np.interp(y,c,v) for v in np.eye(len(c))],axis=1),np.eye(2))
def csvout(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prior(path):
    if path.is_dir():
        p=path/'EC04A2B2C_summary.json'
        if p.exists():return json.loads(p.read_text())
        path=path/'EC04A2B2C_results.zip'
    with zipfile.ZipFile(path) as z:return json.loads(z.read('EC04A2B2C_summary.json'))
def run_one(field,side,n,counts,out,rows,matrows,order=3):
    t=time.perf_counter();x=np.linspace(side,side+1,n+1);y=np.linspace(0,1,n+1);ids=np.arange((n+1)**2).reshape(n+1,n+1);N=2*ids.size
    K=assemble(x,y,ids,N,field,order);assembly=time.perf_counter()-t
    def edge(j):return (2*ids[:,j,None]+np.arange(2)).ravel()
    b=np.r_[edge(-1 if side==0 else 0),edge(0 if side==0 else -1)];i=np.setdiff1d(np.arange(N),b);t=time.perf_counter();lu=splu(K[i][:,i]);factor=time.perf_counter()-t
    result={};xx,zz=np.meshgrid(x,y);xy=np.c_[xx.ravel(),zz.ravel()];rb=np.zeros((N,3));rb[::2,0]=1;rb[1::2,1]=1;rb[::2,2]=-xy[:,1];rb[1::2,2]=xy[:,0]
    for m in counts:
        if n<m-1:continue
        t=time.perf_counter();c=np.linspace(0,1,m);P=block_diag(projection(y,c),projection(y,c));H=lu.solve(-(K[i][:,b]@P));U=np.zeros((N,4*m));U[b]=P;U[i]=H;F=K@U;D=P.T@F[b];sym=rel(D,D.T);D=(D+D.T)/2
        coords=np.c_[np.repeat([1.,float(2*side)],m),np.tile(c,2)];rig=np.zeros((4*m,3));rig[::2,0]=1;rig[1::2,1]=1;rig[::2,2]=-coords[:,1];rig[1::2,2]=coords[:,0];eig=np.linalg.eigvalsh(D);scale=max(abs(eig));null=int(np.sum(abs(eig)<1e-10*scale));rigerr=np.linalg.norm(D@rig)/(np.linalg.norm(D)*np.linalg.norm(rig));eq=np.linalg.norm(F[i])/max(np.linalg.norm(F[b]),1e-30)
        # Fixed physical probes sampled at canonical nodes; random probes are fixed within each m.
        rng=np.random.default_rng(314159+m);V=rng.normal(size=(4*m,8))*.001
        for j in range(4):
            for k in range(2):
                sl=slice(2*m*k,2*m*(k+1));V[sl,j]=np.c_[.001*(k+1)*np.sin((j+1)*np.pi*c),.0005*np.cos((j+1)*np.pi*c)].ravel()
        f=D@V;energy=.5*np.sum(V*f,axis=0);direct=U@V;fd=K@direct;fr=rel(f,P.T@fd[b]);er=rel(energy,.5*np.sum(direct*fd,axis=0));smin=float(np.linalg.eigvalsh(D[:2*m,:2*m])[0]);passed=bool(sym<1e-10 and rigerr<1e-10 and eq<1e-10 and null==3 and eig[0]>-1e-10*scale and smin>0 and fr<1e-10 and er<1e-10)
        rows.append(dict(field=field,side=side,n=n,trace_nodes=m,order=order,dofs=N,assembly_s=assembly,factor_s=factor,condense_s=time.perf_counter()-t,symmetry=sym,rigid_residual=rigerr,null_modes=null,min_eigenvalue=float(eig[0]),min_S_eigenvalue=smin,interior_residual=eq,reaction_reconstruction=fr,energy_reconstruction=er,numerical_pass=passed))
        result[m]=(D,f,energy)
        np.savez_compressed(out/'operators'/f'{field}_{side}_{n}_{m}_q{order}.npz',K_c=D,S=D[:2*m,:2*m],R=D[:2*m,2*m:],E=D[2*m:,2*m:],trace=c,rigid=rig,probes=V,reactions=f,energy=energy)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',choices=['check','pilot','standard'],required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--pilot',type=Path);a=p.parse_args();s=prior(a.previous);require(s['stage']=='EC04A2B2C' and s['study']=='standard' and s['numerical_pass'] and s['operator_preflight_pass'],'B2C standard must pass')
    if a.study=='standard':
        require(a.pilot is not None,'Provide pilot directory');ps=json.loads((a.pilot/'EC04A2B3A0_summary.json').read_text());require(ps['study']=='pilot' and ps['numerical_pass'],'Pilot numerical gate failed')
    o=a.out;require(not o.exists() or not any(o.iterdir()),'Protected nonempty output');(o/'operators').mkdir(parents=True);(o/'plots').mkdir();rows=[];comp=[];matrows=[];quadrows=[]
    levels={'check':[8,16,32],'pilot':[16,32,64],'standard':[32,64,128]}[a.study];counts=[5,9,17];fields=list(FIELDS) if a.study!='check' else ['uniform','localized_combined_shift'];sides=[0,1] if a.study!='check' else [0]
    for field in fields:
        for side in sides:
            prev={};last={}
            for n in levels:
                cur=run_one(field,side,n,counts,o,rows,matrows)
                for m in cur.keys() & prev.keys():
                    D,f,e=cur[m];A,g,h=prev[m];dk=rel(A,D);dr=max(rel(g[:,j],f[:,j]) for j in range(f.shape[1]));de=max(abs(h-e)/np.maximum(abs(e),1e-30));comp.append(dict(field=field,side=side,coarse=n//2,fine=n,trace_nodes=m,matrix_error=dk,max_reaction_error=dr,max_energy_error=float(de),pass_=bool(dk<=.02 and dr<=.01 and de<=.01)))
                prev=cur;last=cur
            # Quadrature check on intermediate mesh, not confused with mesh convergence.
            n=levels[1];q4=run_one(field,side,n,[5],o,rows,matrows,order=4);q3=np.load(o/'operators'/f'{field}_{side}_{n}_5_q3.npz')['K_c'];quadrows.append(dict(field=field,side=side,n=n,relative_difference=rel(q3,q4[5][0])))
            fine=np.linspace(0,1,129);X,Z=np.meshgrid(fine+side,fine,indexing='ij');truth=material(X,Z,field)/REF
            for m in [17,33]:
                c=np.linspace(0,1,m);Xc,Zc=np.meshgrid(c+side,c,indexing='ij');C=material(Xc,Zc,field)/REF;pred=RegularGridInterpolator((c+side,c),C)(np.stack([X,Z],axis=-1));matrows.append(dict(field=field,side=side,sensors=m,relative_tensor_error=rel(pred,truth),max_point_relative=float(np.max(np.linalg.norm(pred-truth,axis=(-2,-1))/np.linalg.norm(truth,axis=(-2,-1))))));np.savez_compressed(o/'operators'/f'{field}_{side}_sensors{m}.npz',x=Xc,z=Zc,C_over_ref=C,reference_modulus=REF)
            print(field,side,'complete',flush=True)
    for name,data in [('operator_audit',rows),('mesh_convergence',comp),('material_sampling',matrows),('quadrature_audit',quadrows)]:csvout(o/(name+'.csv'),data)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for key in ['matrix_error','max_reaction_error','max_energy_error']:
        fig,ax=plt.subplots();
        for m in counts:
            ns=sorted({r['fine'] for r in comp if r['trace_nodes']==m});ax.plot(ns,[max(r[key] for r in comp if r['trace_nodes']==m and r['fine']==n)*100 for n in ns],'-o',label=f'{m} nodes')
        ax.axhline(2 if key=='matrix_error' else 1,ls='--');ax.set(xlabel='Fine mesh elements per axis',ylabel='Worst discrepancy (%)',yscale='log');ax.legend();fig.tight_layout();fig.savefig(o/'plots'/f'{key}.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots();ax.bar(['17','33'],[100*max(r['relative_tensor_error'] for r in matrows if r['sensors']==m) for m in [17,33]]);ax.set(xlabel='Sensors per axis',ylabel='Worst relative tensor error (%)');fig.tight_layout();fig.savefig(o/'plots'/'material_sampling.png',dpi=160);plt.close(fig)
    gates={str(m):bool(len([r for r in comp if r['trace_nodes']==m])==len(fields)*len(sides)*2 and all(r['pass_'] for r in comp if r['trace_nodes']==m)) for m in counts};summary=dict(stage='EC04A2B3A0',study=a.study,numerical_pass=all(r['numerical_pass'] for r in rows),operator_cases=len(rows),comparisons=len(comp),comparison_passes=sum(r['pass_'] for r in comp),two_successive_refinement_gates=gates,training_dataset_ready=False,levels=levels,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='synthetic linear elastic Q4; nested uniform meshes; fixed canonical P1 traces; no continuum certification')
    (o/'EC04A2B3A0_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));withzip=o/'EC04A2B3A0_results.zip'
    with zipfile.ZipFile(withzip,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(o.rglob('*')):
            if f.is_file() and f!=withzip:z.write(f,f.relative_to(o))
if __name__=='__main__':main()
