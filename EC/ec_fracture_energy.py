"""EC02A1: E2 frozen-mode incremental potential, N-mm-MPa. No evolution solve."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
K0=162150.; ST=np.array([20.,8.,8.]); GI=.3; GII=.8; ETA=1.6

def cal(beta):
    y=.5/((1-beta)*K0/ST[0]**2+beta*K0/ST[1]**2)
    G=GI+(GII-GI)*beta**ETA
    return y,G,1-y/G
YR,GR,_=cal(.5); A=GR/YR

def phase(D):
    q=D/(A-(A-1)*D)
    return q/(1+np.sqrt(np.maximum(0.,1-q)))

def mapping(v):
    d=v/A; q=d*(2-d); den=1+(A-1)*q
    return A*q/den,2*(1-d)/den**2,-2/(A*den**2)-8*(A-1)*(1-d)**2/(A*den**3)

def phase_derivatives(D):
    if np.any((D<0)|(D>=1)): raise ValueError('Inverse phase derivatives require 0 <= D < 1')
    d=phase(D); _,p,pp=mapping(A*d)
    return d,1/(A*p),-pp/(A*p**3)

def graph(x,m,e,w):
    n=len(x)
    if x.shape!=(n,2) or m.shape!=(n,) or e.ndim!=2 or e.shape[1]!=2 or w.shape!=(len(e),):raise ValueError('Bad operator shape')
    if not all(np.all(np.isfinite(a)) for a in (x,m,w)) or np.any(m<=0) or np.any(w<0) or np.any(e<0) or np.any(e>=n) or np.any(e[:,0]==e[:,1]):raise ValueError('Invalid operator')
    if len(np.unique(np.sort(e,axis=1),axis=0))!=len(e):raise ValueError('Duplicate edges')
    B=sparse.coo_matrix((np.tile([-1.,1.],len(e)),(np.repeat(np.arange(len(e)),2),e.ravel())),shape=(len(e),n)).tocsr()
    L=(B.T@sparse.diags(w)@B).tocsr(); L.eliminate_zeros()
    if connected_components(L, directed=False,return_labels=False)!=1:raise ValueError('Disconnected stiffness')
    return B,L

def rect(nx,nz):
    dx,dz=24/nx,8/nz; xx,zz=np.meshgrid((np.arange(nx)+.5)*dx,(np.arange(nz)+.5)*dz); ids=np.arange(nx*nz).reshape(nz,nx)
    ex=np.c_[ids[:,:-1].ravel(),ids[:,1:].ravel()]; ez=np.c_[ids[:-1].ravel(),ids[1:].ravel()]
    return np.c_[xx.ravel(),zz.ravel()],np.full(nx*nz,dx*dz),np.vstack((ex,ez)),np.r_[np.full(len(ex),dz/dx),np.full(len(ez),dx/dz)]

class Potential:
    """E2 potential difference at fixed separation/mode, relative to previous state.
    v=A*d for M1_v; D for M0/M2/M1_D. M1_D is exact reparameterization.
    Supports n x nq independent prescribed separation samples with equal subarea.
    """
    def __init__(self,m,L,old,delta,model,ell):
        self.m=m; self.L=L; self.old=old; self.model=model; self.ell=ell
        b=K0*np.asarray(delta).copy(); b[...,0]=np.maximum(b[...,0],0)
        self.Y=np.sum(b*b,axis=-1)/(2*K0)
        beta=np.divide(np.sum(b[...,1:]**2,axis=-1),2*K0*self.Y,out=np.zeros_like(self.Y),where=self.Y>0)
        self.y,_,self.c=cal(np.clip(beta,0,1)); self.den0=1-self.c*old[:,None]; self.area=m[:,None]/b.shape[1]
        self.coef=0. if model=='M0' else GR*ell**2
        self.oldfield=phase(old) if model.startswith('M1') else old
        self.oldgrad=self.coef*(self.oldfield@(L@self.oldfield))
    def evaluate(self,z,need_hessian=True):
        if self.model=='M1_v':
            D,p,pp=mapping(z); f=z/A; fp=np.full_like(z,1/A); fpp=np.zeros_like(z)
        elif self.model=='M1_D':
            D=z;p=np.ones_like(z);pp=np.zeros_like(z);f,fp,fpp=phase_derivatives(D)
        else:
            D=z;p=np.ones_like(z);pp=np.zeros_like(z);f=z;fp=p;fpp=pp
        den=1-self.c*D[:,None]; diff=(D-self.old)[:,None]
        if np.any(den<=0):raise ValueError('Nonpositive local denominator')
        local=float(np.sum(self.area*(self.y*diff/(den*self.den0)-self.Y*diff)))
        r=np.sum(self.area*(self.y/den**2-self.Y),axis=1); rp=np.sum(self.area*(2*self.y*self.c/den**3),axis=1)
        Lf=self.L@f; df=f-self.oldfield
        # Stable energy difference, avoiding cancellation of two large quadratic forms.
        regdiff=self.coef*(df@(self.L@df)+2*df@(self.L@self.oldfield)); energy=self.coef*(f@Lf)
        g=p*r+2*self.coef*fp*Lf
        H=None
        if need_hessian:
            J=sparse.diags(fp); H=(sparse.diags(p*p*rp+pp*r+2*self.coef*fpp*Lf)+2*self.coef*(J@self.L@J)).tocsr()
        return float(local+regdiff),g,H,float(energy)
