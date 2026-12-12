#!/usr/bin/env python3
"""EC02B1: E3B Q4 mechanics + independently evaluated EC02A1 incremental damage.
Unit width 1 mm; fixed mesh, frozen mode in each damage subproblem. Not a
monolithic mixed-mode potential, propagation calibration, or 3D K11 model.
"""
import argparse,csv,hashlib,json,io,sys,time,zipfile,traceback
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog, minimize
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'PF_CZM'))
import PF_CZM_04C9E3B_B_matched_fracture as F
from ec_fracture_energy import Potential,GR,YR,A,phase,cal,K0
CAP=F.CAP; KTOL=3e-6; MOMTOL=1e-7; WIDTH=1.; FP=1e-8

def sha(b):return hashlib.sha256(b).hexdigest()
class Source:
    def __init__(self,path):self.path=Path(path)
    def read(self,name):
        if self.path.is_dir():return (self.path/name).read_bytes()
        with zipfile.ZipFile(self.path) as z:
            n=[n for n in z.namelist() if not n.startswith('__MACOSX') and (n==name or n.endswith('/'+name))]
            if len(n)!=1:raise ValueError(f'Missing/ambiguous {name}: {n}')
            return z.read(n[0])
    def json(self,n):return json.loads(self.read(n))

def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))
def table(p,rows):
    with p.open('w',newline='') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def metric(m,kind):
    """1D axial CA weights have units mm^-1, multiply by width to get K dimensionless."""
    t=time.perf_counter();x=m['xi'];dx=m['hi'];n=len(x);h=.25;interior=(x>=4+h-1e-10)&(x<=12-h+1e-10);ids=np.flatnonzero(interior)
    pairs=np.array([(i,j) for i in range(n) for j in range(i+1,n) if x[j]-x[i]<2.8*h-1e-10]);dist=x[pairs[:,1]]-x[pairs[:,0]];eta=dist/h;phi=(1-eta/2.8)**2;ref=np.where(pairs[:,1]==pairs[:,0]+1,WIDTH/dist,0.)
    M=np.zeros((2*len(ids),len(pairs)));lookup={v:i for i,v in enumerate(ids)}
    for k,(i,j) in enumerate(pairs):
        for v,s in [(i,1),(j,-1)]:
            if v in lookup:M[2*lookup[v]:2*lookup[v]+2,k]=[s*eta[k],eta[k]**2]
    rhs=np.c_[np.zeros(len(ids)),2*WIDTH*dx[ids]/h**2].ravel();scale=np.maximum(np.repeat(2*WIDTH*dx[ids]/h**2,2),1e-30)
    def residual(w):return float(np.max(abs(M@w-rhs)/scale))
    if kind=='FV':w=ref;status='baseline';station=comp=0.;qp_ok=True
    elif residual(ref)<1e-12:w=ref;status='reference_already_feasible';station=comp=0.;qp_ok=True
    else:
        import casadi as ca
        s=np.sqrt(phi);Q=M*s;rn=np.linalg.norm(Q,axis=1);Q=Q/rn[:,None];b=rhs/rn;zr=ref/s
        lp=linprog(np.zeros(len(s)),A_eq=Q,b_eq=b,bounds=(0,None),method='highs',options={'time_limit':10.})
        z=ca.MX.sym('z',len(s));opt=ca.nlpsol('axial','ipopt',{'x':z,'f':.5*ca.sumsqr(z-zr),'g':ca.DM(Q)@z},{'ipopt.print_level':0,'ipopt.sb':'yes','print_time':False,'ipopt.max_iter':200,'ipopt.tol':1e-10,'ipopt.bound_relax_factor':0.,'error_on_fail':False})
        r=opt(x0=np.maximum(lp.x if lp.success else zr,0),lbx=0,ubx=np.inf,lbg=b,ubg=b);v=np.array(r['x']).ravel();lm=np.array(r['lam_g']).ravel();lx=np.array(r['lam_x']).ravel();w=s*np.maximum(v,0);status=opt.stats()['return_status'];d=Q.T@lm;den=max(1.,np.max(abs(zr)),np.max(abs(v)),np.max(abs(d)),np.max(abs(lx)));station=float(np.max(abs(v-zr+d+lx))/den);comp=float(np.max(abs(v*lx))/max(1.,np.max(abs(v))*np.max(abs(lx))));qp_ok=bool(opt.stats()['success'] and min(v)>=-1e-10 and max(station,comp,max(lx)/den)<1e-6)
    B=sp.coo_matrix((np.tile([-1.,1.],len(pairs)),(np.repeat(np.arange(len(pairs)),2),pairs.ravel())),shape=(len(pairs),n)).tocsr();L=(B.T@sp.diags(w)@B).tocsr();L.eliminate_zeros();ee=pairs[w>1e-10*max(w.max(),1e-30)];adj=sp.coo_matrix((np.ones(len(ee)),(ee[:,0],ee[:,1])),shape=(n,n));nc=connected_components(adj,directed=False,return_labels=False);S=L.toarray()/np.sqrt(dx[:,None]*dx[None,:])/WIDTH;eig=np.linalg.eigvalsh(S);mr=residual(w);constant=float(np.max(abs(L@np.ones(n))));ok=bool(qp_ok and nc==1 and min(w)>=0 and eig[1]>1e-10 and eig[0]>-1e-8 and constant<1e-9 and (kind=='FV' or mr<MOMTOL))
    if kind=='FV' and np.max(abs((L-WIDTH*m['L']).toarray()))>1e-10:raise ValueError('FV mismatch')
    return L,pairs,w,dict(operator=kind,nodes=n,edges=len(pairs),active_edges=len(ee),moment_residual=mr,components=int(nc),spectral_gap=float(eig[1]),constant_residual=constant,min_weight=float(min(w)),status=status,stationarity_rel=station,complementarity_rel=comp,metric_pass=ok,construction_s=time.perf_counter()-t)

def potential(m,L,n,s,old,model,ell):
    delta=np.stack((n,s),axis=-1).reshape(-1,2,2)
    return Potential(WIDTH*m['hi'],L,old,delta,'M1_D' if model=='M1' else model,ell)
def scale(p):return p.m*np.maximum(np.max(p.y,axis=1),np.max(p.Y,axis=1))
def residual(p,D):
    g=p.evaluate(D,False)[1]/scale(p);r=D-np.clip(D-g,p.old,CAP);return float(np.max(abs(r)))
def update(p,guess,model):
    old=p.old;sc=scale(p)
    if model=='M0':
        lo=old.copy();hi=np.full_like(lo,CAP)
        for _ in range(55):
            mid=(lo+hi)/2;g=p.evaluate(mid,False)[1];lo=np.where(g<0,mid,lo);hi=np.where(g>=0,mid,hi)
        D=(lo+hi)/2;D=np.where(D-old<1e-14,old,D)
    else:
        D=np.clip(guess,old,CAP);norm=float(np.mean(sc));
        # For M1 use the exact D-coordinate chain rule from EC02A1.
        for _ in range(80):
            f,g,H,_=p.evaluate(D)
            if residual(p,D)<1e-9:break
            ii=np.flatnonzero(((D>old+1e-13)|(g<0))&((D<CAP-1e-13)|(g>0))&(old<CAP-1e-13))
            if not len(ii):break
            HH=H[ii][:,ii].tocsc();dg=HH.diagonal();shift=0.
            if model=='M1':shift=max(0.,float(np.max(np.asarray(abs(HH).sum(axis=1)).ravel()-2*dg))+1e-12)
            d=np.zeros_like(D);d[ii]=spsolve(HH+shift*sp.eye(len(ii),format='csc'),-g[ii]);ok=False
            for direction in (d,-g/np.maximum(abs(H.diagonal()),sc*1e-3)):
                for k in range(35):
                    tr=np.clip(D+2.**(-k)*direction,old,CAP);slope=g@(tr-D)
                    if slope<0 and p.evaluate(tr,False)[0]<=f+1e-4*slope+1e-15:D=tr;ok=True;break
                if ok:break
            if not ok:break
        if residual(p,D)>1e-9:
            def obj(v):f,g,_,_=p.evaluate(v,False);return f/norm,g/norm
            r=minimize(obj,D,jac=True,method='L-BFGS-B',bounds=list(zip(old,np.full_like(old,CAP))),options={'gtol':1e-12,'ftol':1e-15,'maxiter':1500,'maxls':50});D=np.clip(r.x,old,CAP)
    f=p.evaluate(D,False)[0];r=residual(p,D)
    if r>KTOL or f>1e-12:raise RuntimeError(f'Damage subproblem failed residual={r:g} potential={f:g}')
    return D,r

def run(m,L,mode,model,ell,onset,nleg,factor):
    bc=F.fixture(m,mode);end=onset*factor*bc[-1];loads=np.vstack((np.linspace(np.zeros(2),end,nleg+1),np.linspace(end,.5*end,nleg+1)[1:]));old=np.zeros(m['n']);u=None;prev_f=np.zeros(2);prev_l=np.zeros(2);work=diss=0.;rows=[];ds=[];us=[];ns=[];ss=[];t=time.perf_counter()
    for j,load in enumerate(loads):
        guess=old.copy()
        for it in range(300):
            u,f,n,s,E,eq=F.mech(m,bc,load,guess,u);p=potential(m,L,n,s,old,model,ell);new,rr=update(p,guess,model);chg=float(np.max(abs(new-guess)))
            if chg<FP:
                D=guess.copy();break
            guess=np.maximum(old,.65*new+.35*guess)
        else:raise RuntimeError(f'Staggered failure step {j}, change {chg:g}')
        # Mechanical fields and all residuals evaluated at the SAME accepted state.
        val,_,_,reg=p.evaluate(D,False);kkt=residual(p,D);den=1-p.c*D[:,None];di=float(np.sum(p.area*p.y*(D-old)[:,None]/(den*p.den0)));diss+=di;work+=float(.5*(f+prev_f)@(load-prev_l));prev_f=f.copy();prev_l=load.copy();inc=D-old
        # Signed balance is a diagnostic: frozen mode and trapezoidal work, not a proof of thermodynamic consistency.
        rows.append(dict(step=j,opening_mm=float(load[0]),bending_mm=float(load[1]),opening_force_N=float(f[0]),bending_force_N=float(f[1]),max_D=float(D.max()),mean_D=float(m['hi']@D/m['hi'].sum()),area_D_ge_01_mm2=float(WIDTH*m['hi'][D>=.1].sum()),area_D_ge_05_mm2=float(WIDTH*m['hi'][D>=.5].sum()),dissipation_Nmm=diss,gradient_Nmm=reg,stored_Nmm=E,work_Nmm=work,energy_error_Nmm=work-E-diss-reg,equilibrium_N=eq,damage_fixed_point=chg,damage_projected_residual=kkt,potential_change_Nmm=val,min_D_increment=float(inc.min()),max_D_increment=float(inc.max()),diss_increment_Nmm=di,iterations=it+1,step_pass=bool(eq<1e-5 and chg<FP and kkt<KTOL and val<=1e-12 and inc.min()>=-1e-10 and di>=-1e-10 and D.max()<=CAP+1e-12)));ds.append(D);us.append(u.copy());ns.append(n.copy());ss.append(s.copy());old=D.copy()
    workscale=max(max(abs(r['work_Nmm']) for r in rows),1e-30);err=max(abs(r['energy_error_Nmm']) for r in rows)/workscale
    result=dict(steps=len(rows),passed_steps=sum(r['step_pass'] for r in rows),max_D=max(r['max_D'] for r in rows),final_D_mean=rows[-1]['mean_D'],max_equilibrium_N=max(r['equilibrium_N'] for r in rows),max_damage_fixed_point=max(r['damage_fixed_point'] for r in rows),max_damage_projected_residual=max(r['damage_projected_residual'] for r in rows),max_energy_error_fraction=err,energy_balance_pass=bool(err<.01),max_unloading_increment=max(r['max_D_increment'] for r in rows[nleg+1:]),max_iterations=max(r['iterations'] for r in rows),runtime_s=time.perf_counter()-t,numerical_pass=bool(all(r['step_pass'] for r in rows)),damage_activated=bool(old.max()>1e-4),front_advance_D05_mm=float(max(0.,np.max(m['xi'][old>=.5]+m['hi'][old>=.5]/2,initial=4.)-4.)))
    return result,rows,dict(x=m['xi'],mass=WIDTH*m['hi'],D=np.array(ds),u=np.array(us),normal=np.array(ns),shear=np.array(ss),loads=loads,forces=np.array([[r['opening_force_N'],r['bending_force_N']] for r in rows]),mesh_x=m['x'],mesh_y=m['y'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True);p.add_argument('--e3bc',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--study',choices=['check','pilot','standard'],required=True);a=p.parse_args();prev=Source(a.previous);arch=Source(a.e3bc);s=prev.json('EC02A4R_summary.json');b=arch.json('E3BC_summary.json')
    if s['study']!='standard' or not s['EC02A4R_numerical_pass'] or b['study']!='standard' or not b['all_numerical_pass']:raise ValueError('Need passed standard A4R and E3BC sources')
    here=Path(__file__);lock=prev.json('source_hashes.json')['prior_hashes'];energyhash=sha(here.with_name('ec_fracture_energy.py').read_bytes())
    if lock['energy_module']!=energyhash:raise ValueError('Energy module hash mismatch')
    if not np.allclose([F.A,F.GR,F.YR,F.K],[A,GR,YR,K0],rtol=1e-12):raise ValueError('Material mismatch')
    out=a.out
    if out.exists() and any(out.iterdir()):raise ValueError('Protected nonempty output '+str(out))
    for d in ('plots','trajectories','operators'):(out/d).mkdir(parents=True,exist_ok=True)
    hs=[.25,.125] if a.study!='standard' else [.125,.0625];modes=['DCB'] if a.study=='check' else ['DCB','ENF','MIX'];nleg={'check':10,'pilot':20,'standard':40}[a.study];models=[('M0',0.),('M2',.0025)] if a.study=='check' else [('M0',0.),('M1',1.),('M2',.0025),('M2',.01),('M2',.025)]
    if a.study=='standard':models.append(('M2',.05))
    plans=[(h,mode,model,ell,op) for h in hs for mode in modes for model,ell in models for op in (['FV'] if model=='M0' else ['FV','CA'])];factor=1.12
    dump(out/'experiment_plan.json',dict(runs=plans,steps_per_leg=nleg,peak_factor=factor,damage_cap=CAP,kkt_projected_tolerance=KTOL,fixed_point_tolerance=FP,metric_tolerance=MOMTOL,energy_balance_diagnostic_tolerance=.01,scope='onset-normalized per mesh, identical loads for matched operator comparisons; no cross-mesh common-load convergence claim'))
    dump(out/'source_hashes.json',dict(EC02A4R=sha(prev.read('EC02A4R_summary.json')),E3BC=sha(arch.read('E3BC_summary.json')),E3B_mechanical_script=sha(Path(F.__file__).read_bytes()),energy_module=energyhash,script=sha(here.read_bytes())))
    rows=[];steps=[];metrics=[];errors=[];replays=[];screens=[];meshes={};ops={};arrays={}
    for h in hs:
        m=F.mesh(h);meshes[h]=m
        for op in ('FV','CA'):
            try:
                L,e,w,r=metric(m,op);metrics.append(dict(h_tip_mm=h,**r));print('metric',h,op,r['moment_residual'],r['metric_pass'],flush=True)
                if not r['metric_pass']:raise ValueError('Metric did not pass')
                ops[h,op]=L;np.savez_compressed(out/'operators'/f'H{h:g}_{op}.npz',x=m['xi'],mass=WIDTH*m['hi'],edges=e,weights=w)
            except Exception as ex:errors.append(dict(case=f'H{h:g}_{op}',error=repr(ex)))
        for mode in modes:
            onset,beta,x=F.screen(m,mode);screens.append(dict(h_tip_mm=h,mode=mode,onset_mm=onset,beta_at_hotspot=beta,x_hotspot_mm=x))
    table(out/'metric_metrics.csv',metrics);table(out/'elastic_screen.csv',screens)
    for h,mode,model,ell,op in plans:
        name=f'{mode}_H{h:g}_{model}_L{ell:g}_{op}';print(name,flush=True)
        try:
            m=meshes[h];onset=next(r['onset_mm'] for r in screens if r['h_tip_mm']==h and r['mode']==mode);r,st,ar=run(m,ops[h,op],mode,model,ell,onset,nleg,factor);row=dict(case=name,h_tip_mm=h,mode=mode,model=model,ell_mm=ell,operator=op,**r);rows.append(row);steps.extend(dict(case=name,**v) for v in st);arrays[h,mode,model,ell,op]=ar;np.savez_compressed(out/'trajectories'/f'{name}.npz',**ar);print('  pass',r['numerical_pass'],'D',r['max_D'],'energy',r['max_energy_error_fraction'],flush=True)
            # Compare to archived E3BC (200 increments per leg); differences include load-step sensitivity.
            if op=='FV' and (model=='M0' or model=='M1' or (model=='M2' and ell==.0025)):
                key=f'cases/normalized_{mode}_H{h:g}_{model}_L{ell:g}/';old=np.load(io.BytesIO(arch.read(key+'fields.npz')));ix=np.arange(0,401,200//nleg);hist=list(csv.DictReader(arch.read(key+'history.csv').decode().splitlines()));force=np.array([[float(v['opening_force_N']),float(v['bending_force_N'])] for v in hist])[ix]
                if not np.allclose(old['loads'][ix],ar['loads'],rtol=1e-9,atol=1e-12) or not np.allclose(old['x'],ar['x'],rtol=0,atol=1e-12):raise ValueError('E3BC replay grid or load mismatch')
                replays.append(dict(case=name,archive_steps_per_leg=200,new_steps_per_leg=nleg,damage_max_abs=float(abs(old['D'][ix]-ar['D']).max()),force_rel_l2=float(np.linalg.norm(force-ar['forces'])/max(np.linalg.norm(force),1e-30))))
        except Exception as ex:errors.append(dict(case=name,error=repr(ex),traceback=traceback.format_exc()));print('FAILED',errors[-1],flush=True)
        table(out/'case_metrics.csv',rows);dump(out/'errors.json',errors)
    matched=[]
    for key,ar in arrays.items():
        h,mode,model,ell,op=key
        if op!='CA' or (*key[:-1],'FV') not in arrays:continue
        fv=arrays[(*key[:-1],'FV')];diff=ar['D']-fv['D'];matched.append(dict(h_tip_mm=h,mode=mode,model=model,ell_mm=ell,damage_max_abs=float(abs(diff).max()),damage_mass_rms=float(np.sqrt(np.mean((diff**2)@ar['mass']/ar['mass'].sum()))),force_rel_l2=float(np.linalg.norm(ar['forces']-fv['forces'])/max(np.linalg.norm(fv['forces']),1e-30))))
    table(out/'step_metrics.csv',steps);table(out/'matched_operator_comparison.csv',matched);table(out/'E3BC_replay.csv',replays)
    for mode in modes:
        fig,ax=plt.subplots(2,2,figsize=(11,8));h=hs[-1]
        for key,ar in arrays.items():
            if key[:2]!=(h,mode):continue
            _,_,model,ell,op=key;lab=f'{model} {ell:g} {op}';j=np.arange(len(ar['D']));ax[0,0].plot(j,np.linalg.norm(ar['forces'],axis=1),label=lab);ax[0,1].plot(j,ar['D'].max(axis=1),label=lab);ax[1,0].plot(ar['x'],ar['D'][-1],label=lab);case=f'{mode}_H{h:g}_{model}_L{ell:g}_{op}';ax[1,1].plot(j,[r['energy_error_Nmm'] for r in steps if r['case']==case],label=lab)
        for z,title in zip(ax.flat,['Reaction norm (N)','Peak damage','Final damage vs x (mm)','Work balance residual (N mm)']):z.set_title(title);z.grid(alpha=.2)
        if ax[0,0].lines:ax[0,0].legend(fontsize=7)
        fig.tight_layout();fig.savefig(out/'plots'/f'01_coupled_{mode}.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].semilogy([max(r['max_equilibrium_N'],1e-20) for r in rows],'o');ax[0].axhline(1e-5,ls='--');ax[0].set_ylabel('Free equilibrium residual (N)');ax[1].semilogy([max(r['max_damage_projected_residual'],1e-20) for r in rows],'o');ax[1].axhline(KTOL,ls='--');ax[1].set_ylabel('Damage projected residual');fig.tight_layout();fig.savefig(out/'plots/02_numerical_checks.png',dpi=150);plt.close(fig)
    summary=dict(stage='EC02B1',study=a.study,expected_cases=len(plans),completed_cases=len(rows),passed_cases=sum(r['numerical_pass'] for r in rows),steps=len(steps),passed_steps=sum(r['step_pass'] for r in steps),metric_pass_count=sum(r['metric_pass'] for r in metrics),energy_balance_pass_count=sum(r['energy_balance_pass'] for r in rows),max_energy_error_fraction=max((r['max_energy_error_fraction'] for r in rows),default=None),max_equilibrium_N=max((r['max_equilibrium_N'] for r in rows),default=None),max_damage_projected_residual=max((r['max_damage_projected_residual'] for r in rows),default=None),E3BC_replay_records=len(replays),matched_operator_records=len(matched),errors=len(errors),EC02B1_numerical_pass=bool(len(rows)==len(plans) and all(r['numerical_pass'] for r in rows) and not errors),physical_validation=False,crack_propagation_certified=False,mixed_mode_thermodynamics_certified=False,scope='2D unit-width coupon. New 1D axial reference-preserving metric; no reuse of mismatched 2D K11 weights. Frozen-mode staggered solve. Energy balance diagnostic separate from solver gate. No calibration or monolithic potential claim.')
    dump(out/'EC02B1_summary.json',summary)
    with zipfile.ZipFile(out/'EC02B1_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True);return 0 if summary['EC02B1_numerical_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
