"""Oriented scalar graph calculus. Positive diagonal metrics; not a MEEC moment fit."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components


def canonical_edges(edges, weights=None):
    edges=np.asarray(edges)
    if edges.ndim!=2 or edges.shape[1]!=2 or edges.dtype.kind not in 'iu':
        raise ValueError('Expected integer (E,2) edges')
    if np.any(edges[:,0]==edges[:,1]): raise ValueError('Self edge')
    e,inv=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True)
    if weights is None: return e,None
    w=np.asarray(weights,dtype=float)
    if w.shape!=(len(edges),) or not np.all(np.isfinite(w)&(w>0)): raise ValueError('Invalid weights')
    # Directed duplicate records may be collapsed only when they agree.
    v=np.bincount(inv,weights=w)/np.bincount(inv)
    if not np.allclose(w,v[inv],rtol=1e-6,atol=1e-12): raise ValueError('Conflicting duplicate weights')
    return e,v


def face_matrix(edges,faces):
    lookup={tuple(e):i for i,e in enumerate(edges)}
    rr=[];cc=[];vv=[]
    for k,face in enumerate(faces):
        if len(face)<3 or len(set(face))!=len(face): raise ValueError('Invalid face')
        for a,b in zip(face,face[1:]+face[:1]):
            key=(min(a,b),max(a,b))
            if key not in lookup: raise ValueError('Missing boundary edge')
            rr.append(k);cc.append(lookup[key]);vv.append(1 if a<b else -1)
    return sp.csr_matrix((np.array(vv,dtype=np.int64),(rr,cc)),shape=(len(faces),len(edges)))


def maxabs(a):
    if sp.issparse(a): return float(np.max(np.abs(a.data))) if a.nnz else 0.
    a=np.asarray(a);return float(np.max(np.abs(a))) if a.size else 0.


class GraphCalculus:
    def __init__(self,coords,edges,mass,weights,faces):
        self.coords=np.asarray(coords,dtype=float);self.edges=np.asarray(edges,dtype=np.int64)
        self.mass=np.asarray(mass,dtype=float);self.weights=np.asarray(weights,dtype=float)
        n=len(self.coords);e=len(self.edges)
        if self.coords.shape!=(n,2) or not np.isfinite(self.coords).all(): raise ValueError('Coordinates')
        if self.mass.shape!=(n,) or self.weights.shape!=(e,) or not np.all(np.isfinite(self.mass)&(self.mass>0)) or not np.all(np.isfinite(self.weights)&(self.weights>0)): raise ValueError('Positive metrics required')
        if e==0 or self.edges.min()<0 or self.edges.max()>=n or np.any(self.edges[:,0]>=self.edges[:,1]) or len(np.unique(self.edges,axis=0))!=e: raise ValueError('Canonical unique edges required')
        self.faces=faces
        self.B=sp.csr_matrix((np.tile([-1,1],e),(np.repeat(np.arange(e),2),self.edges.ravel())),shape=(e,n),dtype=np.int64)
        self.C=face_matrix(self.edges,faces)
        self.M=sp.diags(self.mass,format='csr');self.W=sp.diags(self.weights,format='csr')
        self.K=(self.B.T@self.W@self.B).tocsr();self.L=sp.diags(1/self.mass)@self.K
        self.ncomp,self.labels=connected_components(abs(self.B.T)@abs(self.B),directed=False)
    def energy(self,u):
        v=self.B@u;return .5*float(v@(self.weights*v))
    def audit(self,seed=17):
        r=np.random.default_rng(seed);n=len(self.mass);e=len(self.weights)
        u=r.normal(size=n);v=r.normal(size=n);q=r.normal(size=e);one=np.ones(n)
        def rel(a,b):return abs(float(a-b))/max(1.,abs(float(a)),abs(float(b)))
        def mrel(a,b):return maxabs(a-b)/max(1.,maxabs(a),maxabs(b))
        adj=rel((self.B@u)@(self.weights*q),u@(self.B.T@(self.weights*q)))
        cons=abs(float(one@(self.B.T@q)))/max(1.,np.sum(abs(q)))
        symmetry=mrel(self.M@self.L,self.L.T@self.M)
        energy=rel(u@(self.K@u),2*self.energy(u))
        eps=1e-5
        grad=rel((self.energy(u+eps*v)-self.energy(u-eps*v))/(2*eps),v@(self.K@u))
        # Reverse independently selected edges; transform face orientation consistently.
        signs=r.choice([-1,1],size=e);S=sp.diags(signs,dtype=np.int64)
        Br=S@self.B;Cr=self.C@S;Kr=Br.T@self.W@Br
        # Relabel vertices and reorder edges; weights and face columns follow the edges.
        p=r.permutation(n);pe=r.permutation(e);Bp=self.B[pe,:][:,p];Cp=self.C[:,pe]
        Kp=Bp.T@sp.diags(self.weights[pe])@Bp
        null=max(maxabs(self.K@(self.labels==k).astype(float)) for k in range(self.ncomp))/max(1.,maxabs(self.K))
        # Positivity follows analytically from W>0; randomized quadratic checks are diagnostics.
        min_rayleigh=min(float(z@(self.K@z)/(z@z)) for z in r.normal(size=(8,n)))
        row=dict(nodes=n,edges=e,faces=len(self.faces),components=int(self.ncomp),expected_nullity=int(self.ncomp),
                 constant_gradient=maxabs(self.B@one),boundary_of_boundary=maxabs(self.C@self.B) if len(self.faces) else None,
                 weighted_symmetry_rel=symmetry,adjoint_rel=adj,internal_flux_balance_rel=cons,
                 energy_identity_rel=energy,energy_derivative_rel=grad,component_null_residual_rel=null,
                 orientation_K_rel=mrel(Kr,self.K),orientation_chain=maxabs(Cr@Br) if len(self.faces) else None,
                 permutation_K_rel=mrel(Kp,self.K[p,:][:,p]),permutation_chain=maxabs(Cp@Bp) if len(self.faces) else None,
                 min_sampled_rayleigh=min_rayleigh,min_weight=float(self.weights.min()),max_weight=float(self.weights.max()))
        row['algebra_pass']=bool(row['constant_gradient']==0 and all(row[k] in (0,None) for k in ['boundary_of_boundary','orientation_chain','permutation_chain']) and all(row[k]<1e-10 for k in ['weighted_symmetry_rel','adjoint_rel','internal_flux_balance_rel','energy_identity_rel','component_null_residual_rel','orientation_K_rel','permutation_K_rel']) and grad<1e-7 and min_rayleigh>=-1e-10)
        return row
