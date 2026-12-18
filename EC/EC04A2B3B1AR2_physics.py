"""Reference strain sensitivity and regularized log-SPD correction."""
import numpy as np
from scipy.linalg import block_diag
from scipy.sparse.linalg import splu
from scipy.interpolate import RegularGridInterpolator
import EC04A2B3A0_operator_convergence as fe

def sensitivity(rows,Q,n):
    out=np.zeros((len(rows),17,17)); refs=[]
    for side in (0,1):
        x=np.linspace(side,side+1,n+1); y=np.linspace(0,1,n+1)
        ids=np.arange((n+1)**2).reshape(n+1,n+1); N=2*ids.size
        K=fe.assemble(x,y,ids,N,'uniform',3)
        edge=lambda j:(2*ids[:,j,None]+np.arange(2)).ravel()
        b=np.r_[edge(-1 if side==0 else 0),edge(0 if side==0 else -1)]
        i=np.setdiff1d(np.arange(N),b)
        P=block_diag(fe.projection(y,np.linspace(0,1,5)),fe.projection(y,np.linspace(0,1,5)))
        q=Q[next(j for j,r in enumerate(rows) if r[1]==side)]
        U=np.zeros((N,17)); U[b]=P@q; U[i]=splu(K[i][:,i]).solve(-K[i][:,b]@U[b])
        A0=U.T@(K@U); refs.append(A0)
        nodes=np.stack((ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]),-1).reshape(-1,4)
        ue=U[(2*nodes[:,:,None]+np.arange(2)).reshape(-1,8)]
        X,Z=np.meshgrid((x[:-1]+x[1:])/2,(y[:-1]+y[1:])/2)
        sx=np.array([-1,1,1,-1]); sy=np.array([-1,-1,1,1])
        points,weights=np.polynomial.legendre.leggauss(3)
        for xi,wx in zip(points,weights):
            for eta,wy in zip(points,weights):
                B=np.zeros((3,8)); gx=sx*(1+sy*eta)*n/2; gy=sy*(1+sx*xi)*n/2
                B[0,::2]=gx; B[1,1::2]=gy; B[2,::2]=gy; B[2,1::2]=gx
                E=B@ue; xx=X.ravel()+xi/(2*n); zz=Z.ravel()+eta/(2*n)
                C0=fe.material(xx,zz,'uniform')
                for j,r in enumerate(rows):
                    if r[1]!=side:continue
                    d=r[4]; C=RegularGridInterpolator((d['x'][:,0],d['z'][0,:]),d['C_over_ref'])(np.c_[xx,zz])*float(d['reference_modulus'])
                    out[j]+=np.einsum('eai,eab,ebj->ij',E,C-C0,E,optimize=True)*wx*wy/(4*n*n)
    return out,np.array(refs)

