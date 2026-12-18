#!/usr/bin/env python3
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import EC04A2B3A0_operator_convergence as base

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',choices=['check','standard','refine'],required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--standard',type=Path);a=p.parse_args()
    src=a.previous if a.previous.is_file() else a.previous/'EC04A2B3A0_results.zip'
    z=zipfile.ZipFile(src);s=json.loads(z.read('EC04A2B3A0_summary.json'));base.require(s['study']=='standard' and s['numerical_pass'] and s['stage']=='EC04A2B3A0','Need accepted A0 standard');base.require(hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()==s['source_sha256'],'A0 source hash mismatch')
    o=a.out;base.require(not o.exists() or not any(o.iterdir()),'Protected nonempty output');(o/'operators').mkdir(parents=True);(o/'plots').mkdir()
    rows=[];comp=[];probes=[];counts=[5,9];fields=list(base.FIELDS);pairs=[(f,k) for f in fields for k in [0,1]]
    if a.study=='check':pairs=[('uniform',0),('remote_combined_shift',1)]
    n=128 if a.study=='check' else 256 if a.study=='standard' else 512
    prevz=None
    if a.study=='refine':
        base.require(a.standard is not None,'Provide --standard');prevz=zipfile.ZipFile(a.standard/'EC04A2B3A0R_results.zip');ps=json.loads(prevz.read('EC04A2B3A0R_summary.json'));base.require(ps['study']=='standard' and ps['numerical_pass'],'Need accepted R standard');base.require(not any(ps['two_successive_gates'].values()),'A representation already passed; review before further refinement')
    def load(archive,f,k,h,m):
        with np.load(io.BytesIO(archive.read(f'operators/{f}_{k}_{h}_{m}_q3.npz'))) as d:return {key:d[key] for key in d.files}
    def compare(f,k,m,h,l,A,B):
        D=B['K_c'];C=A['K_c'];V=B['probes'];base.require(np.array_equal(A['trace'],B['trace']) and np.allclose(A['probes'],V,rtol=0,atol=1e-15),'Probe mismatch')
        base.require(np.allclose(A['reactions'],C@V) and np.allclose(B['reactions'],D@V),'Invalid archived reactions')
        dk=base.rel(C,D);rr=[];ee=[];c=B['trace'];rig=B['rigid'];Q=np.linalg.qr(rig,mode='complete')[0][:,3:];W=Q.T@D@Q;lam,U=np.linalg.eigh(W);J=(U/np.sqrt(lam))@U.T;worst=float(np.max(np.abs(np.linalg.eigvalsh(J@(Q.T@(C-D)@Q)@J))))
        extra=[]
        for label,v in [('affine',c),('smooth',np.sin(np.pi*c)),('localized',np.exp(-((c-.5)/.15)**2)),('oscillatory',(-1.)**np.arange(m))]:
            for axis in [0,1]:
                u=np.zeros(4*m);u[axis:2*m:2]=.001*v;extra.append((label+str(axis),u))
        for j,(label,u) in enumerate([(f'original_{j+1}',V[:,j]) for j in range(8)]+extra):
            r=base.rel(C@u,D@u);e=abs(u@(C-D)@u)/max(abs(u@D@u),1e-30);probes.append(dict(field=f,side=k,trace_nodes=m,coarse=h,fine=l,probe=label,acceptance=j<8,reaction_error=r,energy_error=e))
            if j<8:rr.append(r);ee.append(e)
        comp.append(dict(field=f,side=k,trace_nodes=m,coarse=h,fine=l,matrix_error=dk,max_reaction_error=max(rr),max_energy_error=max(ee),worst_deformational_energy_error=worst,pass_=bool(dk<=.02 and max(rr)<=.01 and max(ee)<=.01)))
    for f,k in pairs:
        base.run_one(f,k,n,counts,o,rows,[])
        for m in counts:
            A=load(z,f,k,64,m);B=load(z,f,k,128,m)
            with np.load(o/'operators'/f'{f}_{k}_{n}_{m}_q3.npz') as d:C={key:d[key] for key in d.files}
            if a.study=='check':base.require(base.rel(C['K_c'],B['K_c'])<1e-10,'Archived replay mismatch');compare(f,k,m,64,128,A,C)
            elif a.study=='standard':compare(f,k,m,64,128,A,B);compare(f,k,m,128,256,B,C)
            else:
                H=load(prevz,f,k,256,m);compare(f,k,m,128,256,B,H);compare(f,k,m,256,512,H,C)
        print(f,k,n,'complete',flush=True)
    for name,data in [('operator_audit',rows),('mesh_convergence',comp),('probe_sensitivity',probes)]:base.csvout(o/(name+'.csv'),data)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for key in ['matrix_error','max_reaction_error','max_energy_error','worst_deformational_energy_error']:
        fig,ax=plt.subplots()
        for m in counts:
            ns=sorted({r['fine'] for r in comp});ax.plot(ns,[100*max(r[key] for r in comp if r['fine']==h and r['trace_nodes']==m) for h in ns],'-o',label=f'{m} nodes')
        if key!='worst_deformational_energy_error':ax.axhline(2 if key=='matrix_error' else 1,ls='--')
        ax.set(xlabel='Fine mesh elements per axis',ylabel=key+' (%)');ax.legend();fig.tight_layout();fig.savefig(o/'plots'/f'{key}.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));labels=list(dict.fromkeys(r['probe'] for r in probes));ax.bar(labels,[100*max(r['reaction_error'] for r in probes if r['probe']==label and r['fine']==n if True) if any(r['probe']==label and r['fine']==n for r in probes) else 0 for label in labels]);ax.tick_params(axis='x',rotation=70);ax.set_ylabel('Worst reaction discrepancy (%)');fig.tight_layout();fig.savefig(o/'plots'/'probe_sensitivity.png',dpi=150);plt.close(fig)
    gates={str(m):bool(a.study!='check' and all(r['pass_'] for r in comp if r['trace_nodes']==m)) for m in counts};summary=dict(stage='EC04A2B3A0R',study=a.study,numerical_pass=all(r['numerical_pass'] for r in rows),operator_cases=len(rows),comparisons=len(comp),comparison_passes=sum(r['pass_'] for r in comp),two_successive_gates=gates,training_dataset_ready=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=s['source_sha256'],archive_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    (o/'EC04A2B3A0R_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));dest=o/'EC04A2B3A0R_results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as out:
        for f in sorted(o.rglob('*')):
            if f.is_file() and f!=dest:out.write(f,f.relative_to(o))
if __name__=='__main__':main()
