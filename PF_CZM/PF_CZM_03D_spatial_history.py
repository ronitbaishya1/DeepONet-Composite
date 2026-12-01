#!/usr/bin/env python3
"""Candidate spatial history-dependent cohesive law. N, mm, MPa.
Fixed d-to-D map, instantaneous mode mix in resistance only. Non-associated
coupled residual, not a joint energy minimization. Synthetic properties.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import PF_CZM_03B_two_ply as B
import PF_CZM_03C_history as H
import PF_CZM_01C_refinement as M
import matplotlib.pyplot as plt
P=H.P; N=B.b.N

def cal(beta):
    y0=.5/(P['Kn']/P['tn0']**2*(1-beta)+P['Ks']/P['ts0']**2*beta)
    G=P['GIc']+(P['GIIc']-P['GIc'])*beta**P['eta'];return y0,G,1-y0/G

def mapping(z,A):
    q=z*(2-z); den=1+(A-1)*q
    return A*q/den,2*A*(1-z)/den**2,-2*A/den**2-8*A*(A-1)*(1-z)**2/den**3

def mix(n,s):
    Y=.5*(P['Kn']*np.maximum(n,0)**2+P['Ks']*s*s)
    beta=np.divide(.5*P['Ks']*s*s,Y,out=np.zeros_like(Y),where=Y>1e-30);return Y,beta

def interp(d):return B.b.interp(d).ravel()
def scatter(x,m):
    x=x.reshape(-1,2);a=np.zeros(m['n']+1);a[:-1]+=x@N[:,0];a[1:]+=x@N[:,1];return a

def terms(d,old,n,s,m,A,Gref,ell,hessian=False):
    D,Dp,Dpp=mapping(interp(d),A);D0=mapping(interp(old),A)[0];Y,beta=mix(n,s);y0,_,c=cal(beta);den=1-c*D;den0=1-c*D0;R=y0/den**2
    inc=y0*(D-D0)/(den*den0);k=Gref*ell**2;dif=np.diff(d);dif0=np.diff(old)
    E=np.sum(m['wt']*(inc-Y*(D-D0)))+k*np.sum((dif-dif0)*(dif+dif0)/m['hi'])
    g=scatter(m['wt']*Dp*(R-Y),m);v=2*k*dif/m['hi'];g[:-1]-=v;g[1:]+=v
    if hessian:
        w=(m['wt']*(Dpp*(R-Y)+Dp**2*2*c*y0/den**3)).reshape(-1,2);diag=np.zeros(len(d));diag[:-1]+=w@(N[:,0]**2);diag[1:]+=w@(N[:,1]**2);off=w@(N[:,0]*N[:,1]);v=2*k/m['hi'];diag[:-1]+=v;diag[1:]+=v;off-=v
        mat=np.diag(diag)+np.diag(off,1)+np.diag(off,-1);return E,g,mat
    return E,g

def pg(d,g,old,m,G):return float(np.max(abs(d-np.clip(d-g/(m['lump']*G),old,1))))
def update(d,old,n,s,m,A,G,ell):
    def fun(z):
        e,g=terms(z,old,n,s,m,A,G,ell);scale=G*m['hi'].min();return e/scale,g/scale
    if pg(d,terms(d,old,n,s,m,A,G,ell)[1],old,m,G)<1e-8:return d.copy()
    opt=minimize(fun,d,jac=True,bounds=list(zip(old,np.ones_like(old))),method='L-BFGS-B',options=dict(maxiter=1200,ftol=1e-15,gtol=1e-10,maxls=50,maxcor=30));z=opt.x.copy()
    for _ in range(12):
        e,g,K=terms(z,old,n,s,m,A,G,ell,True);r=pg(z,g,old,m,G)
        if r<1e-8:break
        ix=np.flatnonzero(((z>old+1e-12)|(g<0))&((z<1-1e-12)|(g>0))&(old<1-1e-12))
        if not len(ix):break
        try:
            a=K[np.ix_(ix,ix)];np.linalg.cholesky(a);p=np.linalg.solve(a,-g[ix])
        except np.linalg.LinAlgError:break
        for j in range(20):
            v=z.copy();v[ix]+=2.**(-j)*p;v=np.clip(v,old,1);en,gn=terms(v,old,n,s,m,A,G,ell)
            if en<=e+1e-13 and pg(v,gn,old,m,G)<r:z=v;break
        else:break
    if pg(z,terms(z,old,n,s,m,A,G,ell)[1],old,m,G)>2e-6:raise RuntimeError('Damage solve failed: '+str(opt.message))
    return z

def dump(path,data):path.write_text(json.dumps(data,indent=2,allow_nan=False))
def csvout(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def line_mesh(h):
    x=np.linspace(0,2,round(2/h)+1);hi=np.diff(x);lump=np.zeros(len(x));lump[:-1]+=hi/2;lump[1:]+=hi/2
    return dict(n=len(hi),hi=hi,wt=np.repeat(hi/2,2),lump=lump,x=x,qp=(x[:-1,None]+hi[:,None]*(B.b.G+1)/2).ravel())

def local_limit(ref,out):
    rows=[];m=line_mesh(.5);y0,G,_=cal(.5);A=G/y0
    for file in sorted(ref.glob('*.csv')):
        if file.stem not in H.PATHS and not file.stem.startswith('RECOVERY_'):continue
        with file.open() as f:r=list(csv.DictReader(f))
        Dold=0.;diss=0.;err=terr=kkt=de=0.
        for row in r:
            n,s=[float(row[k]) for k in ('delta_n_mm','delta_s_mm')];v=H.state([n,s],Dold);D=v['D'];diss+=v['diss'];q=D/(A-(A-1)*D);d=q/(1+np.sqrt(max(0,1-q)));q0=Dold/(A-(A-1)*Dold);d0=q0/(1+np.sqrt(max(0,1-q0)))
            z=np.full(m['n']+1,d);old=np.full_like(z,d0);_,g=terms(z,old,np.full(2*m['n'],n),np.full(2*m['n'],s),m,A,G,0.)
            DD=mapping(d,A)[0];t=np.array([(1-DD)*P['Kn']*max(n,0)+P['Kn']*min(n,0),(1-DD)*P['Ks']*s]);err=max(err,abs(DD-float(row['D'])));terr=max(terr,np.max(abs(t-[float(row['tn_MPa']),float(row['ts_MPa'])])));kkt=max(kkt,pg(z,g,old,m,G));de=max(de,abs(diss-float(row['dissipation_N_per_mm'])));Dold=D
        rows.append(dict(case=file.stem,states=len(r),D_error=float(err),traction_error_MPa=float(terr),diss_error=float(de),spatial_KKT=float(kkt),passed=bool(max(err,de,kkt)<1e-8 and terr<1e-7)))
    if len(rows)!=15:raise RuntimeError('Expected all 15 Step 03C histories')
    csvout(out/'local_limit.csv',rows);return rows

def patch_bc(m):
    ids=m['ids'];nd=m['nd'];x=m['axes'][0];vn=np.zeros(m['nr']);vs=vn.copy();fixed=set()
    for j,node in enumerate(ids[-1]):
        for off,sign in ((0,.5),(nd,-.5)):
            ix=m['map'][off+2*node];iy=m['map'][off+2*node+1];fixed.update((ix,iy));vn[iy]=sign;vs[ix]=sign*(1+.22*np.cos(2*np.pi*x[j]/x[-1]))
    fixed=np.array(sorted(fixed));return vn,vs,fixed,np.setdiff1d(np.arange(m['nr']),fixed)

def mech_res(m,u,D):
    n=m['Bn']@u;s=m['Bs']@u;g=1-D
    return m['kb']@u+m['Bn'].T@(m['wt']*P['Kn']*(g*np.maximum(n,0)+np.minimum(n,0)))+m['Bs'].T@(m['wt']*P['Ks']*g*s)

def simulate(out,name,m,loads,A,G,ell,bc=None,reference=None):
    t0=time.perf_counter();d=np.zeros(m['n']+1);u=np.zeros(m['nr']) if bc else None;hist=[];states=[];losses=[];norm=[];shear=[];forces=[];diss=work=0.;previous=np.zeros(2);prevF=np.zeros(2)
    profile=1+.22*np.cos(2*np.pi*m['qp']/2)
    if bc:vn,vs,fixed,free=bc
    for i,load in enumerate(loads):
        old=d.copy()
        if bc:
            v=load[0]*vn+load[1]*vs;bb=(v,fixed,free)
            for it in range(400):
                D=mapping(interp(d),A)[0];u,_,eq,n,s,stored,_=B.mech(m,bb,1-D,1.,u);z=update(d,old,n,s,m,A,G,ell);change=np.max(abs(z-d));d=z
                if change<1e-8:
                    D=mapping(interp(d),A)[0];u,_,eq,n,s,stored,_=B.mech(m,bb,1-D,1.,u);pgr=pg(d,terms(d,old,n,s,m,A,G,ell)[1],old,m,G)
                    if pgr<2e-6:break
            else:raise RuntimeError(f'{name} failed at increment {i}')
            R=mech_res(m,u,D);F=np.array([R@vn,R@vs])
        else:
            n=np.full_like(profile,load[0]);s=load[1]*profile;d=update(d,old,n,s,m,A,G,ell);D=mapping(interp(d),A)[0];pgr=pg(d,terms(d,old,n,s,m,A,G,ell)[1],old,m,G);eq=0.;it=0;Y,_=mix(n,s);stored=float(m['wt']@((1-D)*Y+.5*P['Kn']*np.minimum(n,0)**2));F=np.array([m['wt']@(P['Kn']*((1-D)*np.maximum(n,0)+np.minimum(n,0))),m['wt']@(P['Ks']*(1-D)*s*profile)])
        Y,beta=mix(n,s);y0,_,c=cal(beta);D0=mapping(interp(old),A)[0];inc=y0*(D-D0)/((1-c*D)*(1-c*D0));di=float(m['wt']@inc);diss+=di;grad=float(G*ell**2*np.sum(np.diff(d)**2/m['hi']));work+=float(.5*(F+prevF)@(load-previous));previous=load;prevF=F
        Q=(P['Kn']*np.maximum(n,0)/P['tn0'])**2+(P['Ks']*s/P['ts0'])**2
        hist.append(dict(step=i,opening_mm=float(load[0]),sliding_mm=float(load[1]),Fn_N=float(F[0]),Fs_N=float(F[1]),max_D=float(D.max()),max_d=float(d.max()),max_Q=float(Q.max()),dissipation_Nmm=diss,gradient_Nmm=grad,stored_Nmm=stored,work_Nmm=work,energy_error_Nmm=work-stored-diss-grad,damage_residual=pgr,equilibrium_N=eq,min_damage_increment=float((d-old).min()),dissipation_increment_Nmm=di,iterations=it+1));states.append(d.copy());losses.append(D.copy());norm.append(n.copy());shear.append(s.copy());forces.append(F)
        if i%120==0:print(name,i,'D',round(float(D.max()),5),flush=True)
    states,losses,norm,shear,forces=map(np.asarray,(states,losses,norm,shear,forces));scale=max(max(abs(r['work_Nmm']) for r in hist),1e-20);peak=int(np.argmax(np.linalg.norm(loads,axis=1)));maxerr=max(abs(r['energy_error_Nmm']) for r in hist)/scale
    sm=dict(case=name,scope='coupled_FE' if bc else 'prescribed_interface',A_reference=float(A),G_reference=float(G),ell_mm=ell,states=len(hist),max_D=float(losses.max()),max_d=float(states.max()),dissipation_Nmm=diss,gradient_final_Nmm=grad,energy_error_fraction=maxerr,max_equilibrium_N=max(r['equilibrium_N'] for r in hist) if bc else None,max_damage_residual=max(r['damage_residual'] for r in hist),min_d_increment=float(np.diff(states,axis=0).min()),min_D_increment=float(np.diff(losses,axis=0).min()),min_diss_increment=min(r['dissipation_increment_Nmm'] for r in hist),hotspot_mm=float(m['qp'][np.argmax(losses[peak])]),runtime_s=time.perf_counter()-t0)
    sm['passed']=bool(maxerr<.005 and (not bc or sm['max_equilibrium_N']<2e-8) and sm['max_damage_residual']<3e-6 and min(sm['min_d_increment'],sm['min_D_increment'],sm['min_diss_increment'])>=-1e-10)
    if reference:
        with np.load(reference) as z:
            if not np.allclose(z['qp'],m['qp'],rtol=0,atol=1e-12):raise ValueError('Reference mesh mismatch')
            rel=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30));fr=np.array([r['dissipation_Nmm']+r['gradient_Nmm'] for r in hist]);f=forces[:,0] if name=='DCB' else forces[:,1]
            sm['recovery']={k:rel(a,z[k]) for k,a in [('force',f),('loss',losses),('state',states),('fracture',fr)]};sm['passed'] &= max(sm['recovery'].values())<.01
    folder=out/name;folder.mkdir(exist_ok=True);csvout(folder/'history.csv',hist);np.savez_compressed(folder/'fields.npz',loads=loads,force=forces,state=states,loss=losses,normal=norm,shear=shear,qp=m['qp'],interface_x=m['x'],peak=peak,work=np.array([r['work_Nmm'] for r in hist]),stored=np.array([r['stored_Nmm'] for r in hist]),dissipation=np.array([r['dissipation_Nmm'] for r in hist]),gradient=np.array([r['gradient_Nmm'] for r in hist]));dump(folder/'summary.json',sm);print(name,sm['passed'],flush=True);return sm

def path(vertices,steps):return H.interpolate([(str(i),v) for i,v in enumerate(vertices)],steps)[0]

def tangent(out):
    import jax,jax.numpy as j
    m=B.mesh(np.linspace(0,2,5),np.linspace(0,.25,2),0.,True);vn,vs,fix,free=patch_bc(m);y0,G,_=cal(.5);A=G/y0;ell=.25
    kb=j.array(m['kb'].toarray());bn=j.array(m['Bn'].toarray());bs=j.array(m['Bs'].toarray());wt=j.array(m['wt']);hi=j.array(m['hi']);nn=j.array(N)
    def residual(z):
        u=z[:m['nr']];d=z[m['nr']:];v=(d[:-1,None]*nn[:,0]+d[1:,None]*nn[:,1]).ravel();q=v*(2-v);den=1+(A-1)*q;D=A*q/den;Dp=2*A*(1-v)/den**2;n=bn@u;s=bs@u;Y=.5*(P['Kn']*j.maximum(n,0)**2+P['Ks']*s*s);beta=.5*P['Ks']*s*s/Y;y0=.5/(P['Kn']/P['tn0']**2*(1-beta)+P['Ks']/P['ts0']**2*beta);Gc=P['GIc']+(P['GIIc']-P['GIc'])*beta**P['eta'];c=1-y0/Gc;R=y0/(1-c*D)**2
        ru=kb@u+bn.T@(wt*P['Kn']*((1-D)*j.maximum(n,0)+j.minimum(n,0)))+bs.T@(wt*P['Ks']*(1-D)*s);v=(wt*Dp*(R-Y)).reshape(-1,2);gd=j.zeros_like(d).at[:-1].add(v@nn[:,0]).at[1:].add(v@nn[:,1]);g=2*G*ell**2*j.diff(d)/hi;gd=gd.at[:-1].add(-g).at[1:].add(g);return j.concatenate((ru,gd))
    u,_,_,_,_,_,_=B.mech(m,(.01*vn+.012*vs,fix,free),np.ones(2*m['n']),1.);z=np.r_[u,np.linspace(.01,.025,m['n']+1)];rng=np.random.default_rng(32);v=rng.normal(size=len(z));v/=np.linalg.norm(v);J=np.asarray(jax.jacfwd(residual)(j.array(z)));jv=J@v;rows=[]
    d=z[m['nr']:];n=m['Bn']@u;s=m['Bs']@u;actual=np.r_[mech_res(m,u,mapping(interp(d),A)[0]),terms(d,np.zeros_like(d),n,s,m,A,G,ell)[1]];agreement=float(np.max(abs(actual-np.asarray(residual(j.array(z))))))
    def actual_res(w):
        u1=w[:m['nr']];d1=w[m['nr']:];n1=m['Bn']@u1;s1=m['Bs']@u1
        return np.r_[mech_res(m,u1,mapping(interp(d1),A)[0]),terms(d1,np.zeros_like(d1),n1,s1,m,A,G,ell)[1]]
    for eps in (1e-6,1e-7,1e-8):
        fd=(actual_res(z+eps*v)-actual_res(z-eps*v))/(2*eps);rows.append(dict(eps=eps,relative_error=float(np.linalg.norm(fd-jv)/np.linalg.norm(jv)),relative_asymmetry=float(np.linalg.norm(J-J.T)/np.linalg.norm(J)),implemented_residual_max_error=agreement))
    csvout(out/'tangent.csv',rows);return rows

def plots(out,rows,refs):
    p=out/'plots';p.mkdir(exist_ok=True)
    def save(fig,name):fig.tight_layout();fig.savefig(p/name,dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4));fig2,ay=plt.subplots(1,2,figsize=(11,4));fig3,az=plt.subplots(1,2,figsize=(11,4))
    for sm in rows:
        k=sm['case'];
        if k in ('DCB','SHEAR_LOCAL_0.125'):continue
        with np.load(out/k/'fields.npz') as z:
            i=int(z['peak']);x=z['interface_x'];step=np.linspace(0,1,len(z['loads']));ax[0].plot(z['loads'][:,0],z['loads'][:,1],label=k);ax[1].plot(step,z['loss'].max(axis=1),label=k);ay[0].plot(z['qp'],z['loss'][i],label=k);ay[1].plot((x[:-1]+x[1:])/2,abs(np.diff(z['state'][i])/np.diff(x)),label=k);az[0].plot(step,z['dissipation'],label=k);az[1].plot(step,z['work']-z['stored']-z['dissipation']-z['gradient'],label=k)
    for a,x,y in [(ax[0],'Applied opening (mm)','Applied sliding (mm)'),(ax[1],'Path progress','Max stiffness loss D'),(ay[0],'x (mm)','D at peak separation'),(ay[1],'x (mm)','|grad d| (1/mm)'),(az[0],'Path progress','Dissipation (N mm)'),(az[1],'Path progress','Energy imbalance (N mm)')]:a.set(xlabel=x,ylabel=y);a.legend(fontsize=7) if a.lines else None
    if any(k['case'] not in ('DCB','SHEAR_LOCAL_0.125') for k in rows):
        save(fig,'01_paths_and_damage.png');save(fig2,'02_spatial_damage_gradient.png');save(fig3,'03_dissipation_energy.png')
    else:
        for f in (fig,fig2,fig3):plt.close(f)
    if (out/'tangent.csv').exists():
        with (out/'tangent.csv').open() as f:t=list(csv.DictReader(f))
        fig,a=plt.subplots();a.loglog([float(r['eps']) for r in t],[float(r['relative_error']) for r in t],'o-');a.set(xlabel='Perturbation',ylabel='Directional tangent relative error');save(fig,'04_assembled_tangent.png')
    if all((out/k/'fields.npz').exists() for k in ('DCB','SHEAR_LOCAL_0.125')):
        fig,ax=plt.subplots(1,2,figsize=(10,4))
        for j,k in enumerate(('DCB','SHEAR_LOCAL_0.125')):
            with np.load(out/k/'fields.npz') as z:ax[j].plot(z['loads'][:,j],z['force'][:,j],label='03D')
            if (refs/k/'fields.npz').exists():
                with np.load(refs/k/'fields.npz') as z:ax[j].plot(z['load'],z['force'],'--',label='03B')
            ax[j].set(title=k,xlabel='Applied displacement (mm)',ylabel='Reaction (N)');ax[j].legend()
        save(fig,'05_fixed_mode_recovery.png')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--study',choices=['all','recovery','mixed','coupled','report'],default='all');ap.add_argument('--ref03b',default='Results/PF_CZM_03B_two_ply/demo01');ap.add_argument('--ref03c',default='Results/PF_CZM_03C_history/demo01');ap.add_argument('--out',default='Results/PF_CZM_03D_spatial_history/demo01');ap.add_argument('--steps',type=int,default=240);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);refs=Path(a.ref03b);assert a.steps>=60
    def run(name,m,loads,A,G,ell,bc=None,ref=None):
        # Reruns recompute selected cases; use same settings or a fresh output directory.
        return simulate(out,name,m,loads,A,G,ell,bc,ref)
    if a.study in ('all','recovery'):
        local=local_limit(Path(a.ref03c),out);print('Local histories:',sum(r['passed'] for r in local),'/',len(local),flush=True)
        if not all(r['passed'] for r in local):raise RuntimeError('Local recovery failed')
        for name,beta in [('DCB',0.),('SHEAR_LOCAL_0.125',1.)]:
            y0,G,_=cal(beta);A=G/y0
            if name=='DCB':m=B.mesh(*M.axes(.015625,True),4.,dcb_gauge=True);v,fix,free=B.boundary(m,'DCB');bc=(v,np.zeros_like(v),fix,free)
            else:m=B.mesh(np.linspace(0,2,17),np.linspace(0,.25,3),0.,True);bc=patch_bc(m)
            with np.load(refs/name/'fields.npz') as z:l=z['load']
            loads=np.column_stack((l,np.zeros_like(l))) if name=='DCB' else np.column_stack((np.zeros_like(l),l));run(name,m,loads,A,G,.25,bc,refs/name/'fields.npz')
    if a.study in ('all','mixed'):
        y0,G,_=cal(.5);A=G/y0
        cases={'OPEN_FIRST':[(.003,0),(.003,.005),(0,0)],'SHEAR_FIRST':[(0,.005),(.003,.005),(0,0)],'CYCLE':[(.0025,.003),(.0005,.0005),(.001,-.005),(-.001,-.005),(0,0)],'SUBCRITICAL':[(.0005,0),(0,.001),(-.001,0),(0,0)]}
        for name,v in cases.items():
            for h in ((.125,.0625) if name=='OPEN_FIRST' else (.0625,)):
                run(name+f'_{h:g}',line_mesh(h),path(v,a.steps),A,G,.25)
        run('OPEN_FIRST_FINE_STEPS',line_mesh(.0625),path(cases['OPEN_FIRST'],2*a.steps),A,G,.25)
        # Reference-map sensitivity: same loads, different fixed reference map and gradient coefficient.
        for beta in (0.,1.):
            y0,G2,_=cal(beta);run('MAP_BETA'+str(int(beta)),line_mesh(.0625),path(cases['OPEN_FIRST'],a.steps),G2/y0,G2,.25)
        tangent(out)
    if a.study in ('all','coupled'):
        y0,G,_=cal(.5);A=G/y0;m=B.mesh(np.linspace(0,2,17),np.linspace(0,.25,3),0.,True)
        run('COUPLED_OPEN_FIRST',m,path([(.009,0),(.009,.010),(0,0)],a.steps),A,G,.25,patch_bc(m))
        run('COUPLED_SHEAR_FIRST',m,path([(0,.010),(.009,.010),(0,0)],a.steps),A,G,.25,patch_bc(m))
    rows=[json.loads(p.read_text()) for p in sorted(out.glob('*/summary.json'))];lookup={r['case']:r for r in rows};conv={}
    for aa,bb,tag in [('OPEN_FIRST_0.125','OPEN_FIRST_0.0625','mesh'),('OPEN_FIRST_0.0625','OPEN_FIRST_FINE_STEPS','increments')]:
        if aa in lookup and bb in lookup:conv[tag]={k:100*abs(lookup[aa][k]-lookup[bb][k])/max(abs(lookup[bb][k]),1e-30) for k in ('max_D','dissipation_Nmm','gradient_final_Nmm')}
    gates={}
    for k,v in conv.items():gates[k]=max(v.values())<(5. if k=='mesh' else 1.)
    if 'SUBCRITICAL_0.0625' in lookup:gates['subcritical']=lookup['SUBCRITICAL_0.0625']['max_D']==0
    for k in ('COUPLED_OPEN_FIRST','COUPLED_SHEAR_FIRST'):
        if k in lookup:gates[k+'_damage']=lookup[k]['max_D']>1e-4
    if (out/'local_limit.csv').exists():
        with (out/'local_limit.csv').open() as f:ll=list(csv.DictReader(f))
        gates['local_limit']=len(ll)==15 and all(r['passed']=='True' for r in ll)
    if (out/'tangent.csv').exists():
        with (out/'tangent.csv').open() as f:tt=list(csv.DictReader(f))
        gates['tangent']=float(tt[-1]['relative_error'])<1e-6 and float(tt[-1]['implemented_residual_max_error'])<1e-8
    dump(out/'summary.json',dict(scope=__doc__,cases=rows,convergence_pct=conv,additional_gates=gates));csvout(out/'summary.csv',[{k:r.get(k) for k in dict.fromkeys(k for r in rows for k in r) if k!='recovery'} for r in rows]);plots(out,rows,refs)
    print('Additional gates:',gates,flush=True)
    if any(not r['passed'] for r in rows) or not all(gates.values()):raise SystemExit('Numerical screen NOT passed; inspect summary.json')
if __name__=='__main__':main()
