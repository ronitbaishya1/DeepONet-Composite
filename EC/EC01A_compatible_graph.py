#!/usr/bin/env python3
"""EC01A: algebraic compatibility and structured manufactured reference.
Radius-graph metrics are exploratory positive weights, NOT MEEC moment-matched metrics.
Optional BASE/Z8 checks are read-only and verify the C10A0B dataset hashes.
"""
import argparse,csv,hashlib,json,zipfile
from pathlib import Path
from itertools import combinations
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from ec_graph_core import GraphCalculus,canonical_edges

LX,LZ=24.,8.

def rect(nx,nz):
    dx,dz=LX/nx,LZ/nz
    x,z=np.meshgrid((np.arange(nx)+.5)*dx,(np.arange(nz)+.5)*dz)
    return np.column_stack((x.ravel(),z.ravel())),np.full(nx*nz,dx*dz)

def rect_edges(nx,nz):
    e=[];w=[];f=[];dx,dz=LX/nx,LZ/nz
    for j in range(nz):
        for i in range(nx):
            k=j*nx+i
            if i+1<nx:e.append((k,k+1));w.append(dz/dx)
            if j+1<nz:e.append((k,k+nx));w.append(dx/dz)
            if i+1<nx and j+1<nz:f.append([k,k+1,k+nx+1,k+nx])
    e,w=canonical_edges(np.array(e),np.array(w));return e,w,f

def triangles(edges,n):
    neigh=[set() for _ in range(n)]
    for i,j in edges:neigh[i].add(j);neigh[j].add(i)
    return [[int(i),int(j),int(k)] for i,j in edges for k in sorted(neigh[i]&neigh[j]) if k>j]

def radius_graph(x,m,h,cut=False):
    e=cKDTree(x).query_pairs(1.8*h,output_type='ndarray')
    if cut: # Two disconnected halves, not a physical delamination model.
        e=e[(x[e[:,0],0]<LX/2)==(x[e[:,1],0]<LX/2)]
    e,_=canonical_edges(e)
    r2=np.sum((x[e[:,0]]-x[e[:,1]])**2,axis=1)
    deg=np.bincount(e.ravel(),minlength=len(x))
    # Symmetric positive heuristic; not exact polynomial reproduction.
    w=4*(m[e[:,0]]+m[e[:,1]])/((deg[e[:,0]]+deg[e[:,1]])*r2)
    return GraphCalculus(x,e,m,w,triangles(e,len(x)))

def manufactured(g,h):
    x,z=g.coords.T
    u=np.cos(np.pi*x/LX)*np.cos(np.pi*z/LZ)
    exact=((np.pi/LX)**2+(np.pi/LZ)**2)*u
    pred=g.L@u
    def norm(v):return float(np.sqrt(np.sum(g.mass*v*v)))
    error=norm(pred-exact)/norm(exact)
    # exact energy for rectangle and this no-flux solution: 1/2 integral |grad u|².
    ee=LX*LZ/8*((np.pi/LX)**2+(np.pi/LZ)**2)
    return dict(h_mm=h,neumann_rel_L2=error,energy=float(g.energy(u)),rectangle_exact_energy=ee,rectangle_energy_rel_error=abs(g.energy(u)-ee)/ee)

def sha(p):
    s=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):s.update(block)
    return s.hexdigest()

def locked_cases(lock):
    info=json.loads((lock/'lock.json').read_text())
    if not info.get('conditional_training_ready'):raise ValueError('Dataset lock not ready')
    for name in ['BASE','Z8']:
        rows=[r for r in info['cases'] if r['case']==name]
        if len(rows)!=1:raise ValueError('Missing/duplicate '+name)
        r=rows[0];p=lock/r['path']
        if sha(p)!=r['sha256']:raise ValueError('Hash mismatch '+name)
        with np.load(p,allow_pickle=False) as a:
            x=a['coords'];m=a['area'];e,w=canonical_edges(a['edge_index'].T,a['edge_weight']);d=a['y'][-1,:,1].astype(float)
        if not np.isfinite(d).all() or np.any((d< -1e-7)|(d>1+1e-7)):raise ValueError('Invalid damage '+name)
        # Existing graph uses ML aggregation weights, not necessarily a physical Hodge star.
        # Recover elementary rectangular faces only if all four boundary edges exist.
        xx=np.unique(np.round(x[:,0],7));zz=np.unique(np.round(x[:,1],7));faces=[]
        lookup={(round(float(a),7),round(float(b),7)):i for i,(a,b) in enumerate(x)}
        eset={tuple(v) for v in e}
        for j in range(len(zz)-1):
            for i in range(len(xx)-1):
                pts=[(xx[i],zz[j]),(xx[i+1],zz[j]),(xx[i+1],zz[j+1]),(xx[i],zz[j+1])]
                if all(k in lookup for k in pts):
                    f=[lookup[k] for k in pts]
                    if all(tuple(sorted((a,b))) in eset for a,b in zip(f,f[1:]+f[:1])):faces.append(f)
        g=GraphCalculus(x,e,m,w,faces)
        yield name,g,d,r['sha256']

def write_csv(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],default='pilot');p.add_argument('--lock',type=Path);a=p.parse_args()
    out=a.out
    if out.exists() and any(out.iterdir()):raise RuntimeError('Protected nonempty output: '+str(out))
    (out/'plots').mkdir(parents=True,exist_ok=True);(out/'operators').mkdir()
    audit=[];accuracy=[];actual=[];examples=[]
    def add(name,g):
        row=dict(case=name,**g.audit());audit.append(row);print(name,'PASS' if row['algebra_pass'] else 'FAIL',flush=True)
        # Store portable CSR structure for B,C, masses and weights. No pickled objects.
        np.savez_compressed(out/'operators'/f'{name}.npz',coords=g.coords,edges=g.edges,mass=g.mass,weights=g.weights,B_indptr=g.B.indptr,B_indices=g.B.indices,B_data=g.B.data,B_shape=g.B.shape,C_indptr=g.C.indptr,C_indices=g.C.indices,C_data=g.C.data,C_shape=g.C.shape)
    # Small oriented triangle, plus multiple disconnected components with nontrivial faces.
    x=np.array([[0.,0.],[1.,0.],[0.,1.]]);e=np.array([[0,1],[0,2],[1,2]])
    add('triangle',GraphCalculus(x,e,np.ones(3),np.array([1.,2.,3.]),[[0,1,2]]))
    x2=np.vstack((x,x+[3,0]));add('disconnected_triangles',GraphCalculus(x2,np.vstack((e,e+3)),np.ones(6),np.tile([1.,2.,3.],2),[[0,1,2],[3,4,5]]))
    levels={'check':[12,24],'pilot':[12,24,48],'standard':[12,24,48,96]}[a.study]
    for nx in levels:
        nz=nx//3;h=LX/nx;x,m=rect(nx,nz);e,w,f=rect_edges(nx,nz);g=GraphCalculus(x,e,m,w,f)
        name=f'cartesian_{nx}x{nz}';add(name,g);accuracy.append(dict(case=name,**manufactured(g,h)))
    if a.study!='check':
        rng=np.random.default_rng(2026)
        for nx in ([24] if a.study=='pilot' else [24,48]):
            nz=nx//3;h=LX/nx;x,m=rect(nx,nz)
            j=x+rng.uniform(-.25*h,.25*h,x.shape)
            g=radius_graph(j,m,h);name=f'jittered_{nx}x{nz}';add(name,g);examples.append((name,g))
            # Anisotropic sampling with nearest local stencil via rectangular connectivity.
            xa,ma=rect(nx,nz//2);ea,wa,fa=rect_edges(nx,nz//2);ga=GraphCalculus(xa,ea,ma,wa,fa);name=f'anisotropic_{nx}x{nz//2}';add(name,ga);accuracy.append(dict(case=name,**manufactured(ga,max(LX/nx,LZ/(nz//2)))));examples.append((name,ga))
            # Hole: remove points and prohibit any edge that intersects the circular hole.
            center=np.array([LX/2,LZ/2]);rad=2.;keep=np.linalg.norm(j-center,axis=1)>rad
            xh=j[keep];mh=m[keep];base=radius_graph(xh,mh,h);ee=base.edges;v=xh[ee[:,1]]-xh[ee[:,0]];t=np.clip(np.sum((center-xh[ee[:,0]])*v,axis=1)/np.sum(v*v,axis=1),0,1);keep_e=np.linalg.norm(xh[ee[:,0]]+t[:,None]*v-center,axis=1)>rad
            ee=ee[keep_e];gg=GraphCalculus(xh,ee,mh,base.weights[keep_e],triangles(ee,len(xh)));name=f'hole_{nx}x{nz}';add(name,gg);examples.append((name,gg))
            # Local extra points near a notional crack front: mass partition per parent cell.
            near=abs(x[:,0]-LX/2)<2*h;xr=np.vstack((x[~near],(x[near,None,:]+np.array([[-.25,-.25],[-.25,.25],[.25,-.25],[.25,.25]])*h).reshape(-1,2)));mr=np.r_[m[~near],np.repeat(m[near]/4,4)]
            gr=radius_graph(xr,mr,h);name=f'local_refinement_{nx}x{nz}';add(name,gr);examples.append((name,gr))
    if a.lock:
        for name,g,d,digest in locked_cases(a.lock):
            add('K11_'+name,g);examples.append(('K11_'+name,g));actual.append(dict(case=name,sha256=digest,nodes=len(d),area_mm2=float(g.mass.sum()),max_damage=float(d.max()),legacy_weight_quadratic_form=float(2*g.energy(d)),metric_physically_validated=False,rectangular_faces=len(g.faces)))
    cart=[r for r in accuracy if r['case'].startswith('cartesian_')]
    orders=[float(np.log(b['neumann_rel_L2']/c['neumann_rel_L2'])/np.log(b['h_mm']/c['h_mm'])) for b,c in zip(cart,cart[1:])]
    convergence=all(o>1.8 for o in orders) and all(c['neumann_rel_L2']<b['neumann_rel_L2'] for b,c in zip(cart,cart[1:]))
    write_csv(out/'algebra_checks.csv',audit);write_csv(out/'manufactured.csv',accuracy);write_csv(out/'K11_legacy_graph.csv',actual)
    fig,ax=plt.subplots(figsize=(6,4));h=np.array([r['h_mm'] for r in cart]);err=np.array([r['neumann_rel_L2'] for r in cart]);ax.loglog(h,err,'o-',label='Cartesian FV');ax.loglog(h,err[0]*(h/h[0])**2,'--',label='Second-order reference');ax.set(xlabel='Cell spacing (mm)',ylabel='Relative L2 error',title='Manufactured homogeneous Neumann test');ax.legend();fig.tight_layout();fig.savefig(out/'plots'/'01_manufactured_convergence.png',dpi=160);plt.close(fig)
    if examples:
        fig,axs=plt.subplots(len(examples),1,figsize=(8,2.6*len(examples)),squeeze=False)
        for ax,(name,g) in zip(axs[:,0],examples):
            ax.add_collection(LineCollection(g.coords[g.edges],linewidths=.35,alpha=.5));ax.scatter(*g.coords.T,s=3);ax.autoscale();ax.set_aspect('equal');ax.set_title(name);ax.set_xlabel('x (mm)');ax.set_ylabel('z (mm)')
        fig.tight_layout();fig.savefig(out/'plots'/'02_graph_topologies.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,max(3,.32*len(audit))));names=[r['case'] for r in audit];v=[max(r['energy_derivative_rel'],1e-17) for r in audit];ax.barh(names,v);ax.set_xscale('log');ax.axvline(1e-7,ls='--',label='Derivative tolerance');ax.set_xlabel('Relative energy derivative discrepancy');ax.legend();fig.tight_layout();fig.savefig(out/'plots'/'03_energy_derivatives.png',dpi=150);plt.close(fig)
    summary=dict(stage='EC01A',study=a.study,cases=len(audit),algebra_pass=all(r['algebra_pass'] for r in audit),cartesian_convergence_pass=bool(convergence),cartesian_observed_orders=orders,K11_cases=len(actual),K11_hashes_verified=bool(actual),meshfree_moment_consistency_verified=False,physical_fracture_validation=False,notes=['Positive graph weights are heuristic on irregular clouds.','Cartesian FV uses homogeneous Neumann boundaries and known rectangular metrics.','Triangular cliques on radius graphs are algebraic faces, not necessarily a nonoverlapping geometric mesh.','No polynomial consistency or PDE convergence claim for irregular clouds.','Legacy K11 weights are ML weights; their quadratic form is not a calibrated physical fracture energy.'])
    summary['EC01A_pass']=bool(summary['algebra_pass'] and convergence)
    (out/'EC01A_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    with zipfile.ZipFile(out/'EC01A_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix in ['.json','.csv','.png','.npz']:z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2));return 0 if summary['EC01A_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
