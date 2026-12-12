#!/usr/bin/env python3
"""EC02B3B2: common-load matched M0/M1/M2 FV/CA on extended axial meshes.
Provisional finer numerical references, not certified convergence or experiments.
Copied Q4 assembly and safeguarded staggered iteration from locked sources;
only axial grid and damage subproblem selection are changed.
"""
import argparse, csv, io, json, time, traceback, zipfile
from pathlib import Path
import numpy as np
from scipy import sparse as sp
import EC02B3B1R_accelerated as R
P=R.P; A=R.A; B=R.B; F=R.F; CAP=R.CAP
PEAK={'DCB':.30,'ENF':.20,'MIX':.24}

def assemble_mesh(x,y):
 # Unchanged Q4 assembly, parameterized axial grid.
 x=np.asarray(x,float);y=np.asarray(y,float);nx=len(x);ny=len(y);nn=nx*ny; nd=2*nn;nr=2*nd;ids=np.arange(nn).reshape(ny,nx);s=np.array([-1,1,1,-1]);t=np.array([-1,-1,1,1]);rr=[];cc=[];vv=[]
 for side,sgn in enumerate([1.,-1.]):
  for j in range(ny-1):
   for i in range(nx-1):
    nodes=np.array([ids[j,i],ids[j,i+1],ids[j+1,i+1],ids[j+1,i]]);dof=(2*nodes[:,None]+np.arange(2)+side*nd).ravel();dx=x[i+1]-x[i];dy=y[j+1]-y[j];ke=np.zeros((8,8))
    for xi in F.GAUSS:
     for eta in F.GAUSS:
      gx=s*(1+t*eta)/(2*dx);gy=t*(1+s*xi)/(2*dy)*sgn;B=np.zeros((3,8));B[0,::2]=gx;B[1,1::2]=gy;B[2,::2]=gy;B[2,1::2]=gx;ke+=B.T@F.C@B*dx*dy/4
    rr.extend(np.repeat(dof,8));cc.extend(np.tile(dof,8));vv.extend(ke.ravel())
 kb=sp.coo_matrix((vv,(rr,cc)),shape=(nr,nr)).tocsr();ia=int(np.flatnonzero(x==4)[0]);hi=np.diff(x)[ia:];xi=x[ia:-1]+hi/2;N=np.stack([(1-F.GAUSS)/2,(1+F.GAUSS)/2],1)
 def jump(i0,i1,k):
  rows=[];cols=[];vals=[]
  for j,i in enumerate(range(i0,i1)):
   ix=2*ids[0,i:i+2]+k;dofs=np.r_[ix,ix+nd]
   for q in range(2):rows.extend([2*j+q]*4);cols.extend(dofs);vals.extend(np.r_[N[q],-N[q]])
  return sp.coo_matrix((vals,(rows,cols)),shape=(2*(i1-i0),nr)).tocsr()
 Bn=jump(ia,nx-1,1);Bs=jump(ia,nx-1,0);Bc=jump(0,ia,1);w=np.repeat(hi/2,2);cw=np.repeat(np.diff(x)[:ia]/2,2);n=len(hi);e=np.arange(n-1);L=sp.coo_matrix((np.tile([-1.,1.],n-1),(np.repeat(e,2),np.c_[e,e+1].ravel())),shape=(n-1,n)).tocsr();L=L.T@sp.diags(1/np.diff(xi))@L
 return dict(kb=kb,Bn=Bn,Bs=Bs,Bc=Bc,w=w,cw=cw,hi=hi,xi=xi,L=L.tocsr(),nr=nr,nd=nd,ids=ids,x=x,y=y,n=n)

def solve_step(m,L,mode,model,ell,kappa,load,old,u,beta,method,maxit,trace=False):
    bc=F.fixture(m,mode);calls=accepted=rejected=0;xs=[];rs=[];history=[];start=time.perf_counter()
    def ev(x,warm):
        nonlocal calls
        calls+=1
        uu,f,n,s,stored,eq,H=A.mech(m,bc,load,x,kappa,warm)
        p,bn=A.potential(m['hi'],L,n,s,old,model,ell,kappa,beta,True)
        new=R.m0_update(p) if model=='M0' else A.update(p,x,model,CAP)[0];r=new-x;val,_,_,reg=p.evaluate(x,False)
        di=float(np.sum(p.area*p.y*(x-old)[:,None]/((1-p.c*x[:,None])*p.den0)))
        return dict(x=x,u=uu,f=f,n=n,s=s,stored=stored,eq=eq,beta=bn,r=r,chg=A.mx(r),kkt=A.residual(p,x,CAP),val=float(val),reg=float(reg),di=di)
    def valid(q):
        return (q['eq']<1e-5 and q['chg']<A.FP and q['kkt']<A.KTOL and q['val']<=1e-12 and q['di']>=-1e-10 and np.min(q['x']-old)>=-1e-10 and np.max(q['x'])<=CAP+1e-12)
    q=ev(old.copy(),u)
    for it in range(maxit):
        x=q['x'];r=q['r'];norm=q['chg'];xs.append(x.copy());rs.append(r.copy())
        if trace:history.append(dict(iteration=it+1,map_evaluations=calls,change=norm,kkt=q['kkt'],equilibrium=q['eq']))
        if valid(q) or it+1==maxit:break
        cand=None
        if method!='ordinary' and len(xs)>=6 and A.FP<norm<1e-5 and all(A.mx(rs[i])<A.mx(rs[i-1]) for i in range(len(rs)-4,len(rs))):
            dx=xs[-1]-xs[-2];dr=rs[-1]-rs[-2];den=float(dr@dr)
            if method=='aitken' and den>1e-30:
                alpha=float(np.clip(-(dx@dr)/den,.65,50.));cand=x+alpha*r
            elif method=='anderson':
                k=min(5,len(xs)-1);X=np.diff(np.array(xs[-k-1:]),axis=0).T;Y=np.diff(np.array(rs[-k-1:]),axis=0).T
                try:cand=x+.65*r-(X+.65*Y)@np.linalg.lstsq(Y,r,rcond=1e-8)[0]
                except np.linalg.LinAlgError:pass
        if cand is not None and np.isfinite(cand).all():
            d=cand-x;d*=min(1.,50.*norm/max(A.mx(d),1e-30),.1/max(A.mx(d),1e-30));cand=np.clip(x+d,old,CAP)
            try:
                trial=ev(cand,q['u'])
                if trial['chg']<.8*norm and trial['eq']<1e-5 and trial['kkt']<=max(q['kkt'],A.KTOL) and trial['val']<=1e-12:
                    accepted+=1;q=trial;continue
            except (RuntimeError,ValueError,FloatingPointError):pass
            rejected+=1;xs.clear();rs.clear()
        q=ev(np.clip(x+(1. if norm<A.FP else .65)*r,old,CAP),q['u'])
    ok=valid(q)
    return q,dict(converged=bool(ok),iterations=it+1,map_evaluations=calls,acceleration_accepted=accepted,acceleration_rejected=rejected,change=q['chg'],kkt=q['kkt'],equilibrium_N=q['eq'],runtime_s=time.perf_counter()-start,error='' if ok else 'joint iteration limit'),history

def coupled(m,L,mode,model,ell,kappa,loads,method,maxit,split):
    old=np.zeros(m['n']);u=None;beta=np.zeros((m['n'],2));prev_load=np.zeros(2);prev_f=np.zeros(2);work=diss=0.;rows=[];saved=[];rejected=[];failure=None
    def attempt(load,depth):
        nonlocal old,u,beta,prev_load,prev_f,work,diss
        stats={}
        try:
            q,stats,_=solve_step(m,L,mode,model,ell,kappa,load,old,u,beta,method,min(maxit,240) if method!='ordinary' else maxit)
            stats['ordinary_fallback']=False
            if not stats['converged'] and method!='ordinary':
                first=stats; q,stats,_=solve_step(m,L,mode,model,ell,kappa,load,old,u,beta,'ordinary',maxit)
                for key in ('iterations','map_evaluations','acceleration_accepted','acceleration_rejected','runtime_s'):stats[key]+=first[key]
                stats['ordinary_fallback']=True
            if not stats['converged']:raise RuntimeError(f"joint iteration limit: change={stats['change']:g}, KKT={stats['kkt']:g}")
        except Exception as ex:
            rejected.append(dict(opening_mm=float(load[0]),bending_mm=float(load[1]),depth=depth,exception=repr(ex),**stats))
            if depth<split and A.mx(load-prev_load)>1e-12:
                mid=(prev_load+load)/2;attempt(mid,depth+1);attempt(load,depth+1);return
            raise
        D=q['x'];f=q['f'];inc=D-old;work+=float(.5*(f+prev_f)@(load-prev_load));diss+=q['di'];old=D.copy();u=q['u'].copy();beta=q['beta'].copy();prev_load=load.copy();prev_f=f.copy()
        rows.append(dict(step=len(rows),opening_mm=float(load[0]),bending_mm=float(load[1]),opening_force_N=float(f[0]),bending_force_N=float(f[1]),max_D=float(old.max()),area_D_ge_05_mm2=float(m['hi'][old>=.5].sum()),area_D_ge_099_mm2=float(m['hi'][old>=.99].sum()),cap_nodes=int(np.count_nonzero(old>=CAP-1e-9)),work_Nmm=work,stored_Nmm=q['stored'],gradient_Nmm=q['reg'],dissipation_Nmm=diss,balance_Nmm=work-q['stored']-q['reg']-diss,equilibrium_N=q['eq'],kkt=q['kkt'],fixed_point=q['chg'],potential_change_Nmm=q['val'],min_increment=float(inc.min()),max_increment=float(inc.max()),depth=depth,**{k:v for k,v in stats.items() if k not in ('converged','change','kkt','equilibrium_N','error')}));saved.append((load.copy(),f.copy(),old.copy(),u.copy(),q['n'].copy(),q['s'].copy(),beta.copy()))
    for load in loads:
        try:attempt(load,0)
        except Exception as ex:failure=repr(ex);break
    ar={k:np.array([v[i] for v in saved]) for i,k in enumerate(('loads','forces','D','u','normal','shear','beta'))};ar.update(x=m['xi'],mass=m['hi'],mesh_x=m['x'],mesh_y=m['y'])
    scale=max(max((abs(r['work_Nmm']) for r in rows),default=0),1e-30);balance=max((abs(r['balance_Nmm']) for r in rows),default=0)/scale
    res=dict(requested_states=len(loads),accepted_states=len(rows),completed=failure is None,failure=failure or '',rejected_attempts=len(rejected),max_D=float(old.max()),cap_nodes=int(np.count_nonzero(old>=CAP-1e-9)),max_equilibrium_N=max((r['equilibrium_N'] for r in rows),default=0),max_kkt=max((r['kkt'] for r in rows),default=0),max_balance_fraction=balance,balance_pass=bool(failure is None and balance<.01),final_dissipation_Nmm=diss,final_reg_Nmm=rows[-1]['gradient_Nmm'] if rows else 0.,area_D_ge_05_mm2=float(m['hi'][old>=.5].sum()),area_D_ge_099_mm2=float(m['hi'][old>=.99].sum()))
    return res,rows,ar,rejected

def mesh(grid):
    h,end={'E125':(.125,8.5),'G125':(.125,8.5),'E0625':(.0625,8.5),'R0625':(.0625,12.)}[grid]
    x=np.unique(np.round(np.r_[np.linspace(0,3.5,15),np.linspace(3.5,end,round((end-3.5)/h)+1),np.linspace(end,12,round((12-end)/.25)+1)],12))
    if grid=='G125':
        # Move alternating interior nodes by 0.0625 mm; retain quarter-mm anchors
        # (including starter crack and bending fixture), and match E125 DOF count.
        ix=np.flatnonzero((x>3.5)&(x<8.5)&(np.abs((x-3.5)/.25-np.rint((x-3.5)/.25))>.1));x[ix]-=.0625
    return assemble_mesh(x,np.linspace(0,1,9))

def assembly_audit():
    rows=[]
    for h in (.125,.0625):
        ref=F.mesh(h);m=assemble_mesh(ref['x'],ref['y']);err=max(A.mx((m[k]-ref[k]).data) for k in ('kb','Bn','Bs','Bc','L'))
        for mode in PEAK:
            assert all(np.array_equal(x,y) for x,y in zip(F.fixture(m,mode),F.fixture(ref,mode)))
        rows.append(dict(h_tip_mm=h,max_assembly_error=err,passed=bool(err<1e-12)))
    return rows

def plans(study):
    pairs=[('M0',0.,'FV'),('M1',.25,'FV'),('M1',.25,'CA'),('M2',.0005,'FV'),('M2',.0005,'CA')]
    if study=='standard':pairs += [('M2',.0025,'FV'),('M2',.0025,'CA')]
    for mode in (tuple(PEAK) if study=='standard' else ('DCB',)):
        for grid in ('E125','R0625'):
            for model,ell,op in pairs:
                if grid=='R0625' and op=='CA':continue
                yield mode,grid,model,ell,op
    if study=='standard':
        for model,ell,op in pairs:yield 'DCB','G125',model,ell,op
        yield 'DCB','E0625','M0',0.,'FV'

def name(k):
    mode,grid,model,ell,op=k;return f'{mode}_{grid}_{model}_L{ell:g}_{op}'

def comparison(a,b,ar,br,kind,peak,N):
    # Evaluate errors at requested knots only, not at unequal adaptive substeps.
    # Keep all states for deformation warnings and peak diagnostics.
    def nominal(rows,arrays):
        ix=[i for i,r in enumerate(rows) if abs(r['amplitude_mm']-round(r['amplitude_mm']*N/peak)*peak/N)<1e-10]
        return [rows[i] for i in ix],{k:(v[ix] if k in ('loads','forces','D','u','normal','shear','beta') else v) for k,v in arrays.items()}
    aa,ac=nominal(a,ar);bb,bc=nominal(b,br)
    if not aa or not bb:return None
    q=P.compare(aa,bb,ac,bc,kind)
    if q is None:return None
    ea=np.r_[4,4+np.cumsum(ar['mass'])];eb=np.r_[4,4+np.cumsum(br['mass'])];e=np.unique(np.round(np.r_[ea,eb],12));x=(e[1:]+e[:-1])/2;w=np.diff(e);ia=np.searchsorted(ea,x,side='right')-1;ib=np.searchsorted(eb,x,side='right')-1
    i=int(np.argmax([v['amplitude_mm'] for v in a]));j=int(np.argmax([v['amplitude_mm'] for v in b]));q['equal_peak']=bool(abs(a[i]['amplitude_mm']-b[j]['amplitude_mm'])<1e-10)
    q['both_unflagged']=bool(not any(v['gradient_warning'] or v['strain_warning'] for v in a+b))
    if q['equal_peak']:
        def rel(x,y):
            d=x[ia]-y[ib];z=y[ib];return float(np.sqrt(np.sum(w[:,None]*d.reshape(len(w),-1)**2)/max(np.sum(w[:,None]*z.reshape(len(w),-1)**2),1e-30)))
        def field(ar,i):
            n=ar['normal'][i].reshape(-1,2);s=ar['shear'][i].reshape(-1,2);g=1-ar['D'][i,:,None]
            return np.stack((F.K*np.where(n>=0,g,1)*n,F.K*g*s),axis=-1).mean(axis=1),np.stack((n,s),axis=-1).mean(axis=1)
        ta,sa=field(ar,i);tb,sb=field(br,j)
        q.update(peak_damage_relative_L2=rel(ar['D'][i],br['D'][j]),peak_traction_relative_L2=rel(ta,tb),peak_separation_relative_L2=rel(sa,sb),peak_front_delta_mm=a[i]['front_D0p99_mm']-b[j]['front_D0p99_mm'],peak_high_resistance_delta_mm=a[i]['front_high_resistance_mm']-b[j]['front_high_resistance_mm'],peak_dissipation_delta_Nmm=a[i]['dissipation_Nmm']-b[j]['dissipation_Nmm'],peak_gradient_delta_Nmm=a[i]['gradient_Nmm']-b[j]['gradient_Nmm'])
    return q

def summarize(res,rows):
    peak=max(rows,key=lambda q:q['amplitude_mm']);last=rows[-1]
    return dict(res,peak_accepted_mm=peak['amplitude_mm'],peak_force_N=peak['force_along_ray_N'],peak_D=peak['max_D'],peak_front_D099_mm=peak['front_D0p99_mm'],peak_front_high_resistance_mm=peak['front_high_resistance_mm'],peak_resistance_fraction=peak['max_instantaneous_resistance_fraction'],max_gradient_Nmm=max(q['gradient_Nmm'] for q in rows),max_bulk_gradient=max(q['max_bulk_gradient_fro'] for q in rows),max_bulk_strain=max(q['max_bulk_strain_fro'] for q in rows),small_strain_warning=any(q['gradient_warning'] or q['strain_warning'] for q in rows),fracture_balance_fraction=abs(last['balance_Nmm'])/(last['dissipation_Nmm']+last['gradient_Nmm']) if last['dissipation_Nmm']+last['gradient_Nmm']>1e-15 else None,total_map_evaluations=sum(q['map_evaluations'] for q in rows),fallback_steps=sum(q['ordinary_fallback'] for q in rows),max_iterations=max(q['iterations'] for q in rows),max_unloading_damage_increment=max((q['max_increment'] for q in rows[peak['step']+1:]),default=0.))

def plots(out,cases,curves,comparisons,metrics):
    import matplotlib.pyplot as plt
    for mode in sorted({r['mode'] for r in cases}):
        fig,ax=plt.subplots(2,2,figsize=(12,8))
        for row in cases:
            if row['mode']!=mode:continue
            q,ar=curves[row['case']];a=[v['amplitude_mm'] for v in q];label=f"{row['grid']} {row['model']} {row['ell_mm']:g} {row['operator']}";ls='--' if row['grid']=='R0625' else '-'
            ax[0,0].plot(a,[v['force_along_ray_N'] for v in q],ls,label=label);ax[0,1].plot(a,[v['front_D0p99_mm'] for v in q],ls,label=label);ax[1,0].plot(ar['x'],ar['D'][np.argmax(a)],ls,label=label);ax[1,1].plot(a,[v['gradient_Nmm'] for v in q],ls,label=label)
        for z,t in zip(ax.flat,('Generalized reaction (N)','Connected D ≥ .99 front (mm)','Peak damage field','Gradient energy (N mm)')):z.set_title(t);z.grid(alpha=.2)
        ax[0,0].legend(fontsize=6,ncol=2);ax[1,0].set_xlabel('Interface x (mm)');fig.tight_layout();fig.savefig(out/'plots'/f'{mode}_propagation.png',dpi=130);plt.close(fig)
    q=[r for r in comparisons if r['kind']=='provisional_reference' and r.get('damage_relative_L2') is not None];fig,ax=plt.subplots(figsize=(12,5));ax.bar(range(len(q)),[100*r['damage_relative_L2'] for r in q]);ax.set_xticks(range(len(q)),[r['candidate'] for r in q],rotation=75,ha='right',fontsize=7);ax.set_ylabel('Damage history rel L2 (%)');ax.set_title('Against provisional reference (not certified spatial error)');fig.tight_layout();fig.savefig(out/'plots/04_reference_errors.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4));lab=[r['grid']+' '+r['operator'] for r in metrics];ax[0].bar(lab,[max(r['moment_residual'],1e-16) for r in metrics]);ax[0].set_yscale('log');ax[0].set_title('Polynomial moment residual');ax[1].bar(lab,[r['construction_s'] for r in metrics]);ax[1].set_title('Metric construction seconds')
    for z in ax:z.tick_params(axis='x',rotation=45)
    fig.tight_layout();fig.savefig(out/'plots/05_metrics.png',dpi=130);plt.close(fig)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--previous',required=True);parser.add_argument('--b1',required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--study',choices=['check','pilot','standard'],required=True);parser.add_argument('--max-iterations',type=int,default=1200);parser.add_argument('--max-bisections',type=int,default=3);args=parser.parse_args()
    A.require(args.max_iterations>=240 and 0<=args.max_bisections<=8,'Invalid iteration settings');src=B.Source(args.previous);b1=B.Source(args.b1);su=src.json('EC02B3B1R_summary.json');lock=src.json('source_hashes.json');A.require(su['study']=='standard' and su['EC02B3B1R_numerical_pass'],'Need accepted B3B1R standard');A.require(lock['b1_summary']==B.sha(b1.read('EC02B1_summary.json')),'B1 source mismatch')
    for k,mod in [('script',R),('b3b1_script',P),('b3a_script',A)]:A.require(lock[k]==B.sha(Path(mod.__file__).read_bytes()),k+' source mismatch')
    prevlock=b1.json('source_hashes.json');A.require(prevlock['script']==B.sha(Path(B.__file__).read_bytes()) and prevlock['energy_module']==B.sha(Path(A.__file__).with_name('ec_fracture_energy.py').read_bytes()) and prevlock['E3B_mechanical_script']==B.sha(Path(F.__file__).read_bytes()),'Inherited module hash mismatch')
    out=args.out;A.require(not out.exists() or not any(out.iterdir()),'Protected nonempty output')
    for d in ('plots','trajectories','operators'):(out/d).mkdir(parents=True,exist_ok=True)
    jobs=list(plans(args.study));N={'check':4,'pilot':30,'standard':60}[args.study];peaks={'DCB':.05} if args.study=='check' else PEAK
    B.dump(out/'experiment_plan.json',dict(cases=jobs,peaks=peaks,steps_per_leg=N,cap=CAP,kappa=0.,refinement_window=[3.5,8.5],reference_window=[3.5,12.],transverse_spacing=.125,metric_support_mm=.7,nonuniform_grid='G125 alternating 0.0625/0.1875 mm cells at matched E125 DOFs',scope='Common displacement paths; R0625 provisional reference, not certified; no experimental validation. FV and CA identical on uniform bonded grid only if verified.'))
    B.dump(out/'source_hashes.json',dict(previous_summary=B.sha(src.read('EC02B3B1R_summary.json')),previous_hashes=lock,b1_summary=lock['b1_summary'],script=B.sha(Path(__file__).read_bytes()),inherited=prevlock))
    audit=assembly_audit();B.table(out/'assembly_audit.csv',audit);A.require(all(r['passed'] for r in audit),'Assembly regression failed')
    meshes={};ops={};metrics=[];errors=[];cases=[];steps=[];rejected=[];curves={}
    for grid in sorted({k[1] for k in jobs}):
        m=mesh(grid);meshes[grid]=m
        for op in ('FV','CA'):
            L,e,w,r=B.metric(m,op);metrics.append(dict(grid=grid,mechanical_dofs=m['nr'],**r));B.table(out/'metric_metrics.csv',metrics);A.require(r['metric_pass'],grid+' '+op+' metric failed; inspect metric_metrics.csv');ops[grid,op]=L;np.savez_compressed(out/'operators'/f'{grid}_{op}.npz',x=m['xi'],mass=m['hi'],edges=e,weights=w,mesh_x=m['x'],mesh_y=m['y'])
        if grid=='R0625':A.require(A.mx((ops[grid,'FV']-ops[grid,'CA']).data)<1e-10,'Reference operators differ')
    virtual={}
    for mode,grid in sorted({(k[0],k[1]) for k in jobs}):
        m=meshes[grid];virtual[mode,grid]=P.virtual(m,float(np.min(m['hi'])),mode,0.)[0]['G_over_amplitude_squared']
    for k in jobs:
        mode,grid,model,ell,op=k;case=name(k);m=meshes[grid];ray=F.fixture(m,mode)[-1];end=peaks[mode]*ray;loads=np.vstack((np.linspace(np.zeros(2),end,N+1),np.linspace(end,np.zeros(2),N+1)[1:]));print(case,flush=True);t=time.perf_counter()
        try:
            res,rows,ar,rej=coupled(m,ops[grid,op],mode,model,ell,0.,loads,'anderson',args.max_iterations,args.max_bisections)
            A.require(len(rows)>0,'No accepted states');rows=P.enrich(m,mode,0.,rows,ar,virtual[mode,grid]);r=dict(case=case,mode=mode,grid=grid,model=model,ell_mm=ell,operator=op,peak_requested_mm=peaks[mode],runtime_s=time.perf_counter()-t,**summarize(res,rows));cases.append(r);steps.extend(dict(case=case,**q) for q in rows);rejected.extend(dict(case=case,**q) for q in rej);curves[case]=(rows,ar);np.savez_compressed(out/'trajectories'/f'{case}.npz',**ar);print('  completed',r['completed'],'D',r['peak_D'],'front',r['peak_front_D099_mm'],'balance',r['max_balance_fraction'],flush=True)
        except Exception as ex:errors.append(dict(case=case,error=repr(ex),traceback=traceback.format_exc()));print('FAILED',repr(ex),flush=True)
        B.table(out/'case_metrics.csv',cases);B.table(out/'step_metrics.csv',steps);B.table(out/'rejected_attempts.csv',rejected);B.dump(out/'errors.json',errors)
    comparisons=[];by={r['case']:r for r in cases}
    for k in jobs:
        mode,grid,model,ell,op=k;c=name(k)
        if c not in curves:continue
        targets=[]
        if op=='CA':targets.append(('matched_CA_vs_FV',(mode,grid,model,ell,'FV')))
        if grid!='R0625':targets.append(('provisional_reference',(mode,'R0625',model,ell,'FV')))
        if model!='M0':targets.append(('regularization_vs_M0',(mode,grid,'M0',0.,'FV')))
        if grid in ('E0625','G125'):targets.append(('graded_refinement' if grid=='E0625' else 'matched_dof_grid_sensitivity',(mode,'E125',model,ell,op)))
        for kind,key in targets:
            d=name(key)
            if d not in curves:continue
            a,ar=curves[c];b,br=curves[d];q=comparison(a,b,ar,br,kind,peaks[mode],N)
            if q is not None:comparisons.append(dict(candidate=c,reference=d,both_completed=bool(by[c]['completed'] and by[d]['completed']),both_balance_pass=bool(by[c]['balance_pass'] and by[d]['balance_pass']),**q))
    B.table(out/'matched_comparisons.csv',comparisons)
    refs={r['candidate']:r for r in comparisons if r['kind']=='provisional_reference'};improvements=[]
    for k in jobs:
        if k[-1]!='CA':continue
        c=name(k);d=name((*k[:-1],'FV'));ca=refs.get(c);fv=refs.get(d)
        if ca is None or fv is None:continue
        valid=all(r['both_completed'] and r['both_balance_pass'] and r['equal_peak'] and r['both_unflagged'] and r['damage_relative_L2'] is not None and r['common_accepted_knots']>=2*N+1 for r in (ca,fv));ce=ca['damage_relative_L2'];fe=fv['damage_relative_L2'];improvements.append(dict(CA=c,FV=d,reference=ca['reference'],eligible=valid,CA_damage_relative_L2=ce,FV_damage_relative_L2=fe,relative_reduction=(fe-ce)/fe if valid and fe>1e-15 else None,CA_peak_traction_error=ca.get('peak_traction_relative_L2'),FV_peak_traction_error=fv.get('peak_traction_relative_L2')))
    B.table(out/'paired_reference_improvement.csv',improvements)
    summary=dict(stage='EC02B3B2',study=args.study,expected_cases=len(jobs),recorded_cases=len(cases),completed_cases=sum(r['completed'] for r in cases),balance_passes=sum(r['balance_pass'] for r in cases),accepted_states=len(steps),rejected_attempts=len(rejected),metric_tests=len(metrics),metric_passes=sum(r['metric_pass'] for r in metrics),assembly_tests=len(audit),assembly_passes=sum(r['passed'] for r in audit),matched_comparisons=len(comparisons),paired_reference_comparisons=len(improvements),eligible_paired_reference_comparisons=sum(r['eligible'] for r in improvements),small_strain_warning_cases=sum(r['small_strain_warning'] for r in cases),high_damage_front_cases=sum(r['peak_front_D099_mm']>=.5 for r in cases),high_resistance_front_cases=sum(r['peak_front_high_resistance_mm']>=.5 for r in cases),errors=len(errors),EC02B3B2_recorded=len(cases)==len(jobs) and not errors,EC02B3B2_numerical_pass=len(cases)==len(jobs) and not errors and all(r['completed'] and r['balance_pass'] for r in cases),reference_convergence_certified=False,physical_validation=False,mixed_mode_thermodynamics_certified=False)
    B.dump(out/'EC02B3B2_summary.json',summary);plots(out,cases,curves,comparisons,metrics)
    with zipfile.ZipFile(out/'EC02B3B2_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
