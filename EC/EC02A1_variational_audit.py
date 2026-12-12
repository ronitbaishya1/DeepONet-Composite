#!/usr/bin/env python3
"""Audit prior energies and analytical derivatives; no fracture evolution or calibration."""
import argparse,csv,hashlib,io,json,zipfile,re
from pathlib import Path
import numpy as np
from scipy import sparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ec_fracture_energy import A,GR,K0,ST,GI,GII,ETA,YR,cal,phase,mapping,graph,rect,Potential

def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
class Source:
    def __init__(self,p,summary):
        self.p=p;self.z=None
        if p.is_dir():
            if not (p/summary).is_file():raise ValueError('Missing '+str(p/summary))
            self.prefix='';self.names=[str(f.relative_to(p)) for f in p.rglob('*') if f.is_file()]
        else:
            self.z=zipfile.ZipFile(p);ns=[n for n in self.z.namelist() if n.split('/')[-1]==summary and not n.startswith('__MACOSX/')]
            if len(ns)!=1:raise ValueError('Missing or ambiguous '+summary)
            self.prefix=ns[0][:-len(summary)];self.names=[n[len(self.prefix):] for n in self.z.namelist() if n.startswith(self.prefix) and not n.startswith('__MACOSX/')]
        self.summary=json.loads(self.read(summary));self.hash=sha(self.read(summary))
    def read(self,n):return self.z.read(self.prefix+n) if self.z else (self.p/n).read_bytes()
    def npz(self,n):
        b=self.read(n)
        with np.load(io.BytesIO(b),allow_pickle=False) as a:return {k:a[k] for k in a.files},sha(b)

def archive_audit(src):
    s=src.summary
    if s['study']!='standard' or not s['case_numerical_pass'] or not np.isclose(s['A'],A,rtol=1e-12) or not np.isclose(s['Gref'],GR,rtol=1e-12):raise ValueError('E2 standard provenance or material mismatch')
    rows=[]
    for n in sorted(src.names):
        match=re.fullmatch(r'cases/(.+_(M[012])_ELL\d+_X(\d+)_Z(\d+))\.npz',n)
        if not match:continue
        name,model,nx,nz=match.groups(); x,m,e,w=rect(int(nx),int(nz));B,L=graph(x,m,e,w); a,digest=src.npz(n);D=a['D'];d=a['d'];ell=float(a['ell'])
        if D.shape!=d.shape or D.shape[1]!=len(x) or not np.allclose(a['xy'],x,rtol=0,atol=1e-10) or not np.isclose(a['A'],A,rtol=1e-12) or not np.isclose(a['Gref'],GR,rtol=1e-12):raise ValueError('E2 field provenance mismatch '+name)
        f=d if model=='M1' else D; c=0. if model=='M0' else GR*ell**2
        energy=c*np.sum(w[None,:]*(f[:,e[:,1]]-f[:,e[:,0]])**2,axis=1); inv=phase(D);err=float(np.max(abs(energy-a['grad'])));me=float(np.max(abs(mapping(A*d)[0]-D)));ie=float(np.max(abs(inv-d)));rel=err/max(float(np.max(abs(a['grad']))),1e-20)
        rows.append(dict(case=name,model=model,frames=len(D),ell_mm=ell,energy_max_abs_Nmm=err,energy_rel_to_peak=rel,mapping_max_abs=me,inverse_max_abs=ie,peak_reg_Nmm=float(energy.max()),passed=bool(err<1e-10 and me<1e-10 and ie<1e-10),sha256=digest))
    if len(rows)!=s['case_count']:raise ValueError('Incomplete E2 archive: expected '+str(s['case_count'])+' case arrays; use full standard directory/ZIP')
    return rows

def derivative_test(p,z,rng):
    v=rng.normal(size=len(z));v/=np.max(abs(v));f,g,H,energy=p.evaluate(z); upper=A if p.model=='M1_v' else 1.
    # Keep perturbations inside bounds and strictly above the previous state.
    lower=A*phase(p.old) if p.model=='M1_v' else p.old
    margin=float(np.min(np.minimum(z-lower,upper-z)));h=min(1e-5*max(float(np.max(abs(z))),1e-3),.05*margin)
    if h<=0:raise ValueError('FD test at a bound')
    # Two centered step sizes; use fine result for gate, report both.
    es=[];hs=[]
    for step in (h,h/2):
        fp,gp,_,_=p.evaluate(z+step*v,False);fm,gm,_,_=p.evaluate(z-step*v,False)
        es.append(float(abs((fp-fm)/(2*step)-g@v)/max(abs(g@v),np.linalg.norm(g)*np.linalg.norm(v)*1e-3,1e-20)))
        hs.append(float(np.linalg.norm((gp-gm)/(2*step)-H@v)/max(np.linalg.norm(H@v),1e-20)))
    sym=H-H.T; sy=float(np.max(abs(sym.data))) if sym.nnz else 0.; sy/=max(float(np.max(abs(H.data))),1e-30)
    return dict(fd_step=h/2,gradient_rel=es[1],hessian_rel=hs[1],gradient_coarse_rel=es[0],hessian_coarse_rel=hs[0],symmetry_rel=sy,gradient_energy_Nmm=energy,tangent_diagonal_min=float(H.diagonal().min()),random_curvature=float(v@(H@v)),derivative_pass=bool(es[1]<2e-5 and hs[1]<2e-5 and sy<1e-12 and energy>=-1e-12))

def specs(study):
    k=lambda z:f'heldout_k11_z_144x{z}_s0'
    j=lambda n:f'heldout_jitter_{n}x{n//3}_s71001'
    l=lambda n:f'heldout_local_{n}x{n//3}_s71002'
    h=lambda n:f'heldout_hole_quad_{n}x{n//3}_s71003'
    if study=='check':return [k(4)],['K11_BASE']
    if study=='pilot':return [k(4),k(8),j(24),l(24)],['K11_BASE','K11_Z8']
    return [k(z) for z in (4,8,16,32)]+[j(n) for n in (24,48)]+[l(n) for n in (24,48)]+[h(n) for n in (24,48)],['K11_BASE','K11_Z8']

def main():
    ap=argparse.ArgumentParser();
    for k in ('previous','ec01a','ec01ca','ec01cb','e2','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--study',choices=['check','pilot','standard'],required=True);a=ap.parse_args()
    cc=Source(a.previous,'EC01CC_summary.json');aa=Source(a.ec01a,'EC01A_summary.json');ca=Source(a.ec01ca,'EC01CA_summary.json');cb=Source(a.ec01cb,'EC01CB_summary.json');e2=Source(a.e2,'E2_summary.json')
    if cc.summary['study']!='standard' or cc.summary['selected_policy']!='CA' or not cc.summary['selected_solves_pass']:raise ValueError('Require completed CA-selected EC01CC standard')
    lock=json.loads(cc.read('source_hashes.json'))
    if lock['CA_summary']!=ca.hash or lock['CB_summary']!=cb.hash or cb.summary['source_summary_sha256']!=ca.hash:raise ValueError('CA/CB summary hash mismatch')
    out=a.out
    if out.exists() and any(out.iterdir()):raise ValueError('Protected nonempty output '+str(out))
    (out/'plots').mkdir(parents=True,exist_ok=True)
    audit=archive_audit(e2);table(out/'archive_energy.csv',audit)
    if not all(r['passed'] for r in audit):raise ValueError('Archive energy verification failed')
    cases,actual=specs(a.study);der=[];chain=[];energy=[];prov=[]
    for name in cases+actual:
        ops={}
        for model in ('legacy','CA','guarded_full'):
            if name in actual:
                src,fn={'legacy':(aa,f'operators/{name}.npz'),'CA':(ca,f'operators/{name}_reference_r2.8.npz'),'guarded_full':(cb,f'operators/{name}_guarded_full.npz')}[model]
            else:src,fn=cc,f'operators/{name}_{model}.npz'
            q,digest=src.npz(fn);x,m,e,w=[q[k] for k in ('coords','mass','edges','weights')]
            if model!='legacy' and not bool(q.get('candidate_pass',q.get('accepted',False))):raise ValueError('Unaccepted operator '+fn)
            if name in actual and model in ('CA','guarded_full') and digest!=lock['archived_K11'][name][{'CA':'CA_sha256','guarded_full':'CB_sha256'}[model]]:raise ValueError('Actual K11 operator hash mismatch')
            if ops and (not np.array_equal(x,ops['legacy'][0]) or not np.array_equal(m,ops['legacy'][1])):raise ValueError('Unmatched nodes or masses '+name)
            B,L=graph(x,m,e,w);ops[model]=(x,m,e,w,B,L);prov.append(dict(case=name,operator=model,source=fn,sha256=digest,nodes=len(x),edges=len(e),area_mm2=float(m.sum())))
        x,m,e,w,B,L=ops['legacy'];X,Z=x.T;rng=np.random.default_rng(27001)
        fields={'smooth':.15+.6*(.5+.5*np.cos(np.pi*X/24)*np.cos(np.pi*Z/8)), 'localized':.03+.90*np.exp(-.5*((X-9.3)/1.7)**2-.5*((Z-5.1)/1.15)**2),'high_damage':.9+.085*(.5+.5*np.cos(np.pi*X/24)*np.cos(np.pi*Z/8))}
        for operator,(x,m,e,w,B,L) in ops.items():
            for field,D in fields.items():
                old=.4*D;delta=np.zeros((len(x),2,3));amp=(.5+1.5*np.exp(-.5*((X-9.3)/2.)**2-.5*((Z-5.1)/1.5)**2))[:,None];beta=np.column_stack((np.full(len(x),.2),.5+.3*np.sin(X/24*np.pi)));y,_,_=cal(beta);mag=amp*np.sqrt(2*y/K0);delta[...,0]=mag*np.sqrt(1-beta);delta[...,1]=mag*np.sqrt(beta)
                for ell in ((.25,1.) if a.study=='standard' else (1.,)):
                    # Matched physical state; compare energy values, NOT new solutions.
                    for law in ('M0','M1_v','M1_D','M2'):
                        p=Potential(m,L,old,delta,law,ell);z=A*phase(D) if law=='M1_v' else D
                        row=derivative_test(p,z,rng);der.append(dict(case=name,operator=operator,field=field,law=law,ell_mm=ell,**row))
                        if law in ('M1_v','M2'):
                            f=phase(D) if law=='M1_v' else D;direct=GR*ell**2*np.sum(w*(B@f)**2);energy.append(dict(case=name,operator=operator,field=field,law=law,ell_mm=ell,reg_Nmm=row['gradient_energy_Nmm'],edge_sum_Nmm=float(direct),edge_energy_abs_error=float(abs(direct-row['gradient_energy_Nmm'])),passed=bool(abs(direct-row['gradient_energy_Nmm'])<1e-10)))
                    p=Potential(m,L,old,delta,'M1_v',ell);q=Potential(m,L,old,delta,'M1_D',ell);v=A*phase(D);f,g,H,en=p.evaluate(v);F,G,HH,EN=q.evaluate(D);_,dp,dpp=mapping(v);J=sparse.diags(dp);g2=dp*G;H2=J@HH@J+sparse.diags(dpp*G);err=H-H2;hr=float(np.linalg.norm(err.data)/max(np.linalg.norm(H.data),1e-30));gr=float(np.linalg.norm(g-g2)/max(np.linalg.norm(g),1e-30));fr=float(abs(f-F)/max(abs(f),abs(F),1e-20));er=float(abs(en-EN)/max(abs(en),abs(EN),1e-20));chain.append(dict(case=name,operator=operator,field=field,ell_mm=ell,potential_rel=fr,gradient_rel=gr,hessian_rel=hr,regularization_rel=er,passed=bool(max(fr,gr,hr,er)<1e-8)))
        print(name,'completed',flush=True)
    for fn,rows in [('derivatives.csv',der),('chain_rule.csv',chain),('gradient_energy.csv',energy),('operator_sources.csv',prov)]:table(out/fn,rows)
    dump(out/'source_hashes.json',dict(EC01CC=cc.hash,EC01A=aa.hash,EC01CA=ca.hash,EC01CB=cb.hash,E2=e2.hash,energy_module=sha(Path(__file__).with_name('ec_fracture_energy.py').read_bytes()),audit_script=sha(Path(__file__).read_bytes())))
    fig,ax=plt.subplots(1,2,figsize=(11,4));laws=['M0','M1_v','M1_D','M2'];ax[0].boxplot([[max(r['gradient_rel'],1e-18) for r in der if r['law']==k] for k in laws]);ax[1].boxplot([[max(r['hessian_rel'],1e-18) for r in der if r['law']==k] for k in laws]);
    for z,lab in zip(ax,['Gradient relative error','Hessian-vector relative error']):z.set_xticks(range(1,5),laws);z.set_yscale('log');z.axhline(2e-5,ls='--',color='red');z.set_ylabel(lab);z.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'plots/01_derivative_checks.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4));
    for z,law in zip(ax,['M1_v','M2']):
        for op in ('legacy','CA','guarded_full'):
            rr=[r for r in energy if r['law']==law and r['operator']==op and r['field']=='localized' and r['ell_mm']==1.];z.plot(range(len(rr)),[max(r['reg_Nmm'],1e-25) for r in rr],'o-',label=op);z.set_xticks(range(len(rr)),[r['case'].replace('heldout_','') for r in rr],rotation=75,fontsize=7)
        z.set_title(law+' localized prescribed field');z.set_yscale('log');z.set_ylabel('Gradient energy (N mm)');z.legend();z.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'plots/02_matched_field_energy.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));ax.semilogy(range(len(audit)),[max(r['energy_max_abs_Nmm'],1e-25) for r in audit],'o');ax.set(xlabel='Archived E2 case index',ylabel='Max absolute energy discrepancy (N mm)');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'plots/03_archive_reproduction.png',dpi=160);plt.close(fig)
    summary=dict(stage='EC02A1',study=a.study,archive_cases=len(audit),archive_pass_count=sum(r['passed'] for r in audit),geometry_count=len(cases)+len(actual),operator_count=len(prov),derivative_count=len(der),derivative_pass_count=sum(r['derivative_pass'] for r in der),chain_count=len(chain),chain_pass_count=sum(r['passed'] for r in chain),energy_count=len(energy),energy_pass_count=sum(r['passed'] for r in energy),max_gradient_rel=max(r['gradient_rel'] for r in der),max_hessian_rel=max(r['hessian_rel'] for r in der),max_chain_hessian_rel=max(r['hessian_rel'] for r in chain),A=A,Gref_N_per_mm=GR,coefficient_units='N mm for 2D interface, dimensionless graph stiffness',EC02A1_pass=all(r['derivative_pass'] for r in der) and all(r['passed'] for r in chain+energy+audit),physical_validation=False,fracture_energy_certified=False,damage_evolution_solved=False,scope='Archived E2 energy replay and synthetic fixed-separation, frozen-mode incremental potential derivatives; no material calibration, no global convexity claim for M1, no fracture propagation or FE solve. M1_D inverse derivatives tested strictly below D=1.')
    dump(out/'EC02A1_summary.json',summary)
    with zipfile.ZipFile(out/'EC02A1_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(out))
    print(json.dumps(summary,indent=2),flush=True);return 0 if summary['EC02A1_pass'] else 1
if __name__=='__main__':raise SystemExit(main())
