#!/usr/bin/env python3
"""Matched two-way Q4 plane-stress numerical fracture coupons, unit width.
K11 aligned material + cohesive assumptions. M0/M1/M2 identical cell-centered damage DOFs.
DCB/ENF-like fixtures and two-actuator mixed bending; not standardized tests or experiments.
No length calibration/selection from this numerical experiment alone.
"""
import argparse,time,json,zipfile,csv
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
K=162150.; ST=np.array([20.,8.]); GI=.3; GII=.8; ETA=1.6; CAP=.999
E1=22506.9;E3=10810.;NU13=.3;G13=3239.5
C=np.linalg.inv(np.array([[1/E1,-NU13/E1,0],[-NU13/E1,1/E3,0],[0,0,1/G13]]))
GAUSS=np.array([-1.,1.])/np.sqrt(3)
def cal(beta):
 y=.5/(K*(1-beta)/ST[0]**2+K*beta/ST[1]**2);g=GI+(GII-GI)*beta**ETA;return y,g,1-y/g
YR,GR,_=cal(.5);A=GR/YR

def phase(D):
 q=D/(A-(A-1)*D);return q/(1+np.sqrt(np.maximum(0,1-q)))
def mapping(v):
 d=v/A;q=d*(2-d);den=1+(A-1)*q;return A*q/den,2*(1-d)/den**2

def mesh(h):
 # Graded x near 4 mm starter crack; constant 0.125 mm y for both arms.
 x=np.unique(np.round(np.r_[np.linspace(0,3.5,15),np.linspace(3.5,4.5,round(1/h)+1),np.linspace(4.5,12,31)],12));y=np.linspace(0,1,9);nx=len(x);ny=len(y);nn=nx*ny; nd=2*nn;nr=2*nd;ids=np.arange(nn).reshape(ny,nx);s=np.array([-1,1,1,-1]);t=np.array([-1,-1,1,1]);rr=[];cc=[];vv=[]
 for side,sgn in enumerate([1.,-1.]):
  for j in range(ny-1):
   for i in range(nx-1):
    nodes=np.array([ids[j,i],ids[j,i+1],ids[j+1,i+1],ids[j+1,i]]);dof=(2*nodes[:,None]+np.arange(2)+side*nd).ravel();dx=x[i+1]-x[i];dy=y[j+1]-y[j];ke=np.zeros((8,8))
    for xi in GAUSS:
     for eta in GAUSS:
      gx=s*(1+t*eta)/(2*dx);gy=t*(1+s*xi)/(2*dy)*sgn;B=np.zeros((3,8));B[0,::2]=gx;B[1,1::2]=gy;B[2,::2]=gy;B[2,1::2]=gx;ke+=B.T@C@B*dx*dy/4
    rr.extend(np.repeat(dof,8));cc.extend(np.tile(dof,8));vv.extend(ke.ravel())
 kb=sparse.coo_matrix((vv,(rr,cc)),shape=(nr,nr)).tocsr();ia=int(np.flatnonzero(x==4)[0]);hi=np.diff(x)[ia:];xi=x[ia:-1]+hi/2;N=np.stack([(1-GAUSS)/2,(1+GAUSS)/2],1)
 def jump(i0,i1,k):
  rows=[];cols=[];vals=[]
  for j,i in enumerate(range(i0,i1)):
   ix=2*ids[0,i:i+2]+k;dofs=np.r_[ix,ix+nd]
   for q in range(2):rows.extend([2*j+q]*4);cols.extend(dofs);vals.extend(np.r_[N[q],-N[q]])
  return sparse.coo_matrix((vals,(rows,cols)),shape=(2*(i1-i0),nr)).tocsr()
 Bn=jump(ia,nx-1,1);Bs=jump(ia,nx-1,0);Bc=jump(0,ia,1);w=np.repeat(hi/2,2);cw=np.repeat(np.diff(x)[:ia]/2,2);n=len(hi);e=np.arange(n-1);L=sparse.coo_matrix((np.tile([-1.,1.],n-1),(np.repeat(e,2),np.c_[e,e+1].ravel())),shape=(n-1,n)).tocsr();L=L.T@sparse.diags(1/np.diff(xi))@L
 return dict(kb=kb,Bn=Bn,Bs=Bs,Bc=Bc,w=w,cw=cw,hi=hi,xi=xi,L=L.tocsr(),nr=nr,nd=nd,ids=ids,x=x,y=y,n=n)

def fixture(m,mode):
 ids=m['ids'];nd=m['nd'];V=np.zeros((m['nr'],2));fixed=set()
 def add(side,j,i,k,a,b):
  dof=side*nd+2*ids[j,i]+k;fixed.add(dof);V[dof]=[a,b]
 if mode=='DCB':
  # Vertical displacement along the left arm end faces; two fixture x constraints suppress rigid rotation.
  for j in range(ids.shape[0]):add(0,j,0,1,.5,0);add(1,j,0,1,-.5,0)
  add(0,-1,0,0,0,0);add(1,-1,0,0,0,0);ray=np.array([1.,0.])
 else:
  add(1,-1,0,1,0,0);add(1,-1,-1,1,0,0);add(1,-1,0,0,0,0);mid=int(np.argmin(abs(m['x']-6)));add(0,-1,mid,1,0,-1)
  if mode!='ENF':add(0,-1,0,1,1,0)
  ray=np.array([0.,1.]) if mode=='ENF' else np.array([.77,.23])
 fixed=np.array(sorted(fixed));free=np.setdiff1d(np.arange(m['nr']),fixed);return V,fixed,free,ray

def mech(m,bc,load,D,u=None):
 V,fixed,free,_=bc;u=np.zeros(m['nr']) if u is None else u.copy();u[fixed]=(V@load)[fixed];kb=m['kb'];Bn=m['Bn'];Bs=m['Bs'];Bc=m['Bc'];g=1-np.repeat(D,2);sh=m['w']*K*g
 def evaluate(u):
  n=Bn@u;s=Bs@u;c=Bc@u;nc=m['w']*K*np.where(n>=0,g,1);cc=m['cw']*K*(c<0);R=kb@u+Bn.T@(nc*n)+Bs.T@(sh*s)+Bc.T@(cc*c);E=.5*(u@(kb@u)+np.sum(nc*n*n)+np.sum(sh*s*s)+np.sum(cc*c*c));return R,n,s,c,nc,cc,float(E)
 for _ in range(80):
  R,n,s,c,nc,cc,E=evaluate(u);err=float(np.max(abs(R[free]),initial=0));tol=2e-8+1e-9*float(np.max(abs(R),initial=0))
  if err<=tol:return u,V.T@R,n,s,E,err
  H=kb+Bn.T@Bn.multiply(nc[:,None])+Bs.T@Bs.multiply(sh[:,None])+Bc.T@Bc.multiply(cc[:,None]);du=spsolve(H[free][:,free],-R[free]);require(np.isfinite(du).all(),'Nonfinite mechanical step');slope=R[free]@du
  for j in range(30):
   trial=u.copy();trial[free]+=2.**(-j)*du;new=evaluate(trial)
   if new[-1]<=E+1e-4*2.**(-j)*slope+1e-12 or np.max(abs(new[0][free]),initial=0)<=tol:u=trial;break
  else:raise RuntimeError('Mechanical line search failed')
 raise RuntimeError('Mechanical equilibrium failed')

def kin(n,s):
 n=np.maximum(n,0);Y=.5*K*(n*n+s*s);beta=np.divide(.5*K*s*s,Y,out=np.zeros_like(Y),where=Y>0);y,g,c=cal(beta);Q=(K*n/ST[0])**2+(K*s/ST[1])**2;return [v.reshape(-1,2) for v in (Y,beta,y,c,Q)]
def require(ok,msg):
 if not ok:raise RuntimeError(msg)

def update(m,n,s,old,guess,model,ell):
 Y,beta,y,c,Q=kin(n,s);w=m['w'].reshape(-1,2);L=m['L'];scale=YR*m['hi'].min();den0=1-c*old[:,None];kg=GR*ell**2
 if model=='M0':
  lo=old.copy();hi=np.full_like(lo,CAP)
  for _ in range(55):
   mid=(lo+hi)/2;r=np.sum(w*(y/(1-c*mid[:,None])**2-Y),axis=1);lo=np.where(r<0,mid,lo);hi=np.where(r>=0,mid,hi)
  z=(lo+hi)/2;g=np.sum(w*(y/(1-c*z[:,None])**2-Y),axis=1)/scale;res=float(np.max(abs(z-np.clip(z-g,old,CAP))));require(res<3e-6,'Local projected residual');return z,res
 oldv=A*phase(old) if model=='M1' else old;v=A*phase(guess) if model=='M1' else guess;upper=float(A*phase(CAP)) if model=='M1' else CAP;kg=kg/(A*A) if model=='M1' else kg
 def objective(v):
  D,dp=mapping(v) if model=='M1' else (v,np.ones_like(v));den=1-c*D[:,None];dd=v-oldv;val=np.sum(w*(y*(D-old)[:,None]/(den*den0)-Y*(D-old)[:,None]))+kg*(dd@(L@dd)+2*dd@(L@oldv));g=dp*np.sum(w*(y/den**2-Y),axis=1)+2*kg*(L@v);return val/scale,g/scale
 v=np.clip(v,oldv,upper);_,g=objective(v);res=np.max(abs(v-np.clip(v-g,oldv,upper)))
 if res>1e-9:
  opt=minimize(objective,v,jac=True,method='L-BFGS-B',bounds=list(zip(oldv,np.full_like(v,upper))),options=dict(maxiter=2500,gtol=1e-10,ftol=1e-15,maxls=60,maxcor=30));v=opt.x
 _,g=objective(v);res=float(np.max(abs(v-np.clip(v-g,oldv,upper))));require(res<3e-6,f'Damage projected residual {res:g}');return mapping(v)[0] if model=='M1' else v,res

def screen(m,mode):
 bc=fixture(m,mode);ray=bc[-1];u,f,n,s,stored,err=mech(m,bc,.001*ray,np.zeros(m['n']));Y,beta,y,c,Q=kin(n,s);cell=(Y*m['w'].reshape(-1,2)).sum(1)/(y*m['w'].reshape(-1,2)).sum(1);j=int(cell.argmax());return .001/np.sqrt(cell.max()),float(np.average(beta[j],weights=Y[j]+1e-30)),float(m['xi'][j])
def solve(m,mode,model,ell,onset,steps,peak_factor):
 bc=fixture(m,mode);ray=bc[-1];end=onset*peak_factor*ray;verts=[np.zeros(2),end,.5*end] if mode!='MIX_ORDER' else [np.zeros(2),np.array([end[0],0]),end,.5*end];loads=np.concatenate([np.linspace(a,b,steps+1)[:-1] for a,b in zip(verts[:-1],verts[1:])]+[np.array([verts[-1]])]);D=np.zeros(m['n']);u=None;f0=np.zeros(2);l0=np.zeros(2);work=diss=0.;rows=[];fields=[];start=time.perf_counter()
 for j,load in enumerate(loads):
  old=D.copy();guess=D.copy()
  for it in range(300):
   u,f,n,s,E,eq=mech(m,bc,load,guess,u);new,res=update(m,n,s,old,guess,model,ell);chg=float(np.max(abs(new-guess)))
   if chg<1e-8:
    D=guess.copy();break
   guess=np.maximum(old,.65*new+.35*guess)
  else:raise RuntimeError(f'Staggered solve failed frame {j}: change={chg:g}')
  Y,beta,y,c,Q=kin(n,s);di=float(np.sum(m['w'].reshape(-1,2)*y*(D-old)[:,None]/((1-c*D[:,None])*(1-c*old[:,None]))));diss+=di;work+=float(.5*(f+f0)@(load-l0));f0=f.copy();l0=load.copy();v=phase(D) if model=='M1' else D;grad=0. if model=='M0' else float(GR*ell**2*(v@(m['L']@v)));rows.append(dict(step=j,opening_mm=float(load[0]),bending_mm=float(load[1]),opening_force_N=float(f[0]),bending_force_N=float(f[1]),max_D=float(D.max()),mean_D=float(np.average(D,weights=m['hi'])),area_D_gt_01_mm2=float(m['hi']@(D>.1)),dissipation_Nmm=diss,gradient_Nmm=grad,stored_Nmm=E,work_Nmm=work,energy_error_Nmm=work-E-diss-grad,equilibrium_N=eq,damage_fixed_point=chg,damage_projected_residual=res,min_D_increment=float((D-old).min()),diss_increment_Nmm=di,iterations=it+1));fields.append(D.copy())
 rr=np.array([r['work_Nmm'] for r in rows]);energy=max(abs(r['energy_error_Nmm']) for r in rows)/max(abs(rr).max(),1e-30);mx=max(r['max_D'] for r in rows);s=dict(mode=mode,model=model,ell_mm=ell,steps_per_segment=steps,cells=m['n'],max_D=mx,final_D_mean=rows[-1]['mean_D'],final_dissipation_Nmm=diss,final_gradient_Nmm=grad,max_energy_error_fraction=energy,max_equilibrium_N=max(r['equilibrium_N'] for r in rows),max_damage_fixed_point=max(r['damage_fixed_point'] for r in rows),max_damage_projected_residual=max(r['damage_projected_residual'] for r in rows),min_D_increment=min(r['min_D_increment'] for r in rows),min_diss_increment=min(r['diss_increment_Nmm'] for r in rows),runtime_s=time.perf_counter()-start);s['numerical_pass']=bool(energy<.01 and s['max_equilibrium_N']<1e-5 and s['max_damage_fixed_point']<1e-8 and s['max_damage_projected_residual']<3e-6 and s['min_D_increment']>=-1e-10 and s['min_diss_increment']>=-1e-10 and mx>1e-4);return s,rows,np.array(fields),loads

def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False))
def table(p,rows):
 keys=list(dict.fromkeys(k for r in rows for k in r));
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
 p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],default='pilot');a=p.parse_args();s=json.loads((a.inventory/'E3BA_summary.json').read_text());require(s['errors']==0,'Inventory errors');require(not a.out.exists() or not any(a.out.iterdir()),'Protected output');a.out.mkdir(parents=True,exist_ok=True);(a.out/'plots').mkdir();(a.out/'cases').mkdir();modes=['DCB','ENF','MIX'];models=[('M0',0.),('M1',1.)]+[('M2',ell) for ell in (.005,.01,.025,.05)];grids=[.25] if a.study in ('check','pilot') else [.25,.125,.0625];meshes={h:mesh(h) for h in grids};ref=meshes[grids[-1]];screens={mode:screen(ref,mode) for mode in modes};dump(a.out/'elastic_screen.json',{k:dict(onset_mm=v[0],beta_at_hotspot=v[1],x_hotspot_mm=v[2]) for k,v in screens.items()});print('Elastic screen:',screens,flush=True)
 if a.study=='check':return
 rows=[];errors=[];allcurves={};steps=100 if a.study=='pilot' else 200;peak=1.08
 for h,m in meshes.items():
  for mode in modes+(['MIX_ORDER'] if a.study=='standard' else []):
   refmode='MIX' if mode=='MIX_ORDER' else mode;onset=screens[refmode][0]
   for model,ell in models:
    name=f'{mode}_H{h:g}_{model}_L{ell:g}';print(name,flush=True)
    try:
     row,hist,D,loads=solve(m,mode,model,ell,onset,steps,peak);row.update(case=name,h_tip_mm=h,reference_onset_mm=onset);folder=a.out/'cases'/name;folder.mkdir();table(folder/'history.csv',hist);np.savez_compressed(folder/'fields.npz',x=m['xi'],D=D,loads=loads);dump(folder/'summary.json',row);rows.append(row);allcurves[(h,mode,model,ell)]=(hist,D,m['xi']);print('  pass',row['numerical_pass'],'D',row['max_D'],'energy',row['max_energy_error_fraction'],flush=True)
    except (RuntimeError,ValueError,FloatingPointError) as ex:errors.append(dict(case=name,error=str(ex)));print('  FAILED',ex,flush=True)
    if rows:table(a.out/'cases.csv',rows)
    dump(a.out/'errors.json',errors)
 for mode in modes+(['MIX_ORDER'] if a.study=='standard' else []):
  fig,ax=plt.subplots(2,2,figsize=(11,7));h=grids[-1]
  for model,ell in models:
   if (h,mode,model,ell) not in allcurves:continue
   hist,D,x=allcurves[h,mode,model,ell];lab=f'{model} {ell:g}';q=np.arange(len(hist));ax[0,0].plot(q,[np.hypot(r['opening_force_N'],r['bending_force_N']) for r in hist],label=lab);ax[0,1].plot(q,D.max(1),label=lab);ax[1,0].plot(x,D[-1],label=lab);ax[1,1].plot(q,[r['energy_error_Nmm'] for r in hist],label=lab)
  for z,title in zip(ax.flat,['Reaction norm (N)','Maximum D','Final D vs x (mm)','Energy balance residual (N mm)']):z.set_title(title);z.grid(alpha=.2);z.legend(fontsize=7)
  fig.tight_layout();fig.savefig(a.out/'plots'/f'{mode}.png',dpi=160);plt.close(fig)
 comparisons=[]
 for (h,mode,model,ell),(hist,D,x) in allcurves.items():
  if (h,mode,'M0',0.) not in allcurves:continue
  rh,R,rx=allcurves[h,mode,'M0',0.];force=np.array([[r['opening_force_N'],r['bending_force_N']] for r in hist]);ref_force=np.array([[r['opening_force_N'],r['bending_force_N']] for r in rh]);comparisons.append(dict(h_tip_mm=h,mode=mode,model=model,ell_mm=ell,force_relative_L2_vs_M0=float(np.linalg.norm(force-ref_force)/max(np.linalg.norm(ref_force),1e-30)),damage_RMSE_vs_M0=float(np.sqrt(np.mean((D-R)**2))),final_dissipation_delta_Nmm=hist[-1]['dissipation_Nmm']-rh[-1]['dissipation_Nmm']))
 if comparisons:table(a.out/'comparison_vs_M0.csv',comparisons)
 expected=len(grids)*len(models)*(3+(a.study=='standard'));dump(a.out/'E3BB_summary.json',dict(stage='04C9E3B-B',study=a.study,expected_cases=expected,completed_cases=len(rows),failed_cases=errors,numerical_pass=len(rows)==expected and all(r['numerical_pass'] for r in rows),physical_validation=False,model_selected=False,geometry='12 mm length, 1 mm each arm, 4 mm starter crack, unit width, plane stress; numerical fixture only',parameters=dict(K=K,ST=ST.tolist(),GI=GI,GII=GII,eta=ETA,damage_cap=CAP,E1=E1,E3=E3,nu13=NU13,G13=G13),peak_factor=peak,scope='Matched two-way numerical screen at moderate damage, not fully propagated fracture, no experiment or 3D K11 validation. Same cell-centered damage and frozen-current-mode resistance for all. Mode mix is measured, not assumed. Grid-dependent initiation assessed using common finest-grid reference load.'))
 with zipfile.ZipFile(a.out/'PF_CZM_04C9E3B_B_results.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f in a.out.rglob('*'):
   if f.is_file() and f.suffix in ('.csv','.json','.png','.npz'):z.write(f,f.relative_to(a.out))
if __name__=='__main__':main()
