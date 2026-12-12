"""EC01B: shared, signed diagonal edge metric via MEEC-inspired moment QP.
Fixed nodal masses, interior collar, optionally elliptical support; not full MEEC reproduction.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.sparse.linalg import spsolve, lsmr, MatrixRankWarning
import warnings


def support(x,h,radius,hole=False):
    e=cKDTree(x/h).query_pairs(radius,output_type='ndarray')
    if hole:
        c=np.array([12.,4.]);v=x[e[:,1]]-x[e[:,0]]
        t=np.clip(np.sum((c-x[e[:,0]])*v,axis=1)/np.sum(v*v,axis=1),0,1)
        e=e[np.linalg.norm(x[e[:,0]]+t[:,None]*v-c,axis=1)>2.]
    e=np.unique(np.sort(e,axis=1),axis=0)
    dist=np.linalg.norm((x[e[:,1]]-x[e[:,0]])/h,axis=1)
    phi=(1-dist/radius)**2
    keep=phi>1e-14
    return e[keep],phi[keep]


def incidence(n,e):
    return sp.csr_matrix((np.tile([-1.,1.],len(e)),(np.repeat(np.arange(len(e)),2),e.ravel())),shape=(len(e),n))


def moments(x,e,m,interior,h):
    # Coordinate scaling changes row conditioning only; physical equations unchanged.
    ids=np.flatnonzero(interior); index=np.full(len(x),-1);index[ids]=np.arange(len(ids))
    eta=(x[e[:,1]]-x[e[:,0]])/h
    rr=[];cc=[];vv=[]
    for end,sign in [(0,1),(1,-1)]:
        use=np.flatnonzero(interior[e[:,end]]); i=index[e[use,end]]; a,b=eta[use].T
        vals=np.column_stack((sign*a,sign*b,a*a,a*b,b*b))
        rr.extend((5*i[:,None]+np.arange(5)).ravel());cc.extend(np.repeat(use,5));vv.extend(vals.ravel())
    A=sp.csr_matrix((vv,(rr,cc)),shape=(5*len(ids),len(e)));A.eliminate_zeros()
    rhs=np.zeros((len(ids),5));rhs[:,2]=2*m[ids]/h[0]**2;rhs[:,4]=2*m[ids]/h[1]**2
    return A,rhs.ravel()


def fit(A,b,phi):
    # a = sqrt(Phi)*z; min ||z||^2 subject to A sqrt(Phi) z=b.
    Q=A@sp.diags(np.sqrt(phi));norm=np.sqrt(np.asarray(Q.power(2).sum(axis=1)).ravel())
    norm=np.where(norm>1e-14,norm,1.);Q=sp.diags(1/norm)@Q;rhs=b/norm
    method='schur';it=0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',MatrixRankWarning)
            lam=spsolve((Q@Q.T).tocsc(),rhs)
        z=Q.T@lam
        if not np.isfinite(z).all() or np.linalg.norm(Q@z-rhs)>1e-9*max(np.linalg.norm(rhs),1):raise ValueError('Schur residual')
    except (ValueError,RuntimeError,MatrixRankWarning):
        method='lsmr';r=lsmr(Q,rhs,atol=1e-12,btol=1e-12,conlim=1e12,maxiter=20000);z=r[0];it=int(r[2])
    w=np.sqrt(phi)*z
    return w,method,it


def operators(n,e,w,m):
    B=incidence(n,e);K=(B.T@sp.diags(w)@B).tocsr();return B,K,sp.diags(1/m)@K
