#!/usr/bin/env python3
"""H5-C6B: actual frozen B5 and L/K Galerkin trace force evaluated at NEW q.
No Abaqus, no training, no seven-region solve, no checkpoint modifications.
Requires existing DeepONet_Composite B5/B6/G/H2-D research scripts and saved 65V anchor.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib, json, sys
from pathlib import Path
import numpy as np
MAC=Path('/Users/ronitbaishya/Desktop/IIT Guwahati/DeepONet_Composite')
STEP=.01
CENTERS=(-.04,.04,0.)
FACES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
SELECT={6:('left_inner','center_left'),15:('center_right','right_inner')}
OUT=Path('results/65AM_B9_coupled_feasibility/B9A11H5C6/B5_fresh_q01')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for s in iter(lambda:f.read(1048576),b''):h.update(s)
    return h.hexdigest()

def selftest():
    a=np.arange(26.,dtype=float); sc=np.arange(1.,27.)
    assert np.allclose((a+.01*np.eye(26)[6])*sc-a*sc,.01*np.eye(26)[6]*sc,atol=1e-12,rtol=0)
    assert sum(COUNTS)==26
    print('H5C6B SELFTEST PASS')

def load(root):
    p=root/'H5C5_plan'/'H5C5_plan.json'
    ph=p.with_name('H5C5_plan.sha256')
    a=root/'B9_coupled_anchor'/'B9_65V_anchor.npz'
    am=a.with_name('B9_65V_anchor_manifest.json')
    for path in (p,ph,a,am):
        if not path.is_file():raise FileNotFoundError(path)
    if sha(p)!=ph.read_text().strip():raise RuntimeError('Changed H5-C5 plan')
    plan=json.loads(p.read_text()); md=json.loads(am.read_text())
    if sha(a)!=md['anchor_sha256'] or sha(a)!=plan['anchor_sha256']:
        raise RuntimeError('Changed 65V Mac anchor or plan differs')
    with np.load(a,allow_pickle=False) as z:
        q=np.asarray(z['q'],float).reshape(-1)
        sc=np.asarray(z['c_scale'],float).reshape(-1)
        cc=np.concatenate([np.asarray(z['c_'+fc],float).reshape(-1) for fc in FACES])
    if q.shape!=(26,) or sc.shape!=(26,) or np.any(sc<=0):raise RuntimeError('Bad q scale')
    if not np.allclose(q*sc,cc,rtol=1e-6,atol=1e-8):raise RuntimeError('Anchor PCA q reconstruction failed')
    return plan,q,sc,sha(p)

def evaluator(root):
    import torch
    from scipy.spatial import cKDTree
    from src.hard_interface_compatibility_7region import apply_hard_compatibility_7region as hard
    G=importlib.import_module('65AM_B9A11G_fast_track')
    C,B6,L,H,anc,models=G.source(root)
    dev=torch.device('cpu')
    starts={};c=0
    for f,n in zip(FACES,COUNTS):starts[f]=c;c+=n
    ready={}
    for reg,(d,net,ck) in models.items():
        ds=d['ds'];xyz=np.asarray(ds['coordinates'],np.float64)
        force,beta=G.force_op(root,d,L)
        ctx=B6.b.CO.interface_context(root,ds,dev)
        fdata={}
        for side,fc in zip(('left','right'),G.FACES[reg]):
            s=ctx[side+'_slice']
            if (s.stop-s.start)!=COUNTS[FACES.index(fc)]:raise RuntimeError('PCA q count mismatch '+fc)
            x=np.asarray(anc['pca_coordinates_'+fc],float)
            ii,ind=cKDTree(xyz).query(x)  # ind is local node id, ii is distance
            if max(ii)>2.e-5 or len(set(ind.tolist()))!=len(ind):
                raise RuntimeError('B5 nodes do not match original interface PCA grid '+fc)
            if not np.allclose(np.asarray(ctx[side]['basis']),anc['pca_basis_'+fc],atol=3.e-5,rtol=0):
                raise RuntimeError('PCA basis mismatches current network context '+fc)
            if not np.allclose(np.asarray(ctx[side]['mean']),anc['pca_mean_'+fc],atol=3.e-5,rtol=0):
                raise RuntimeError('PCA mean mismatches current network context '+fc)
            fdata[fc]=(ind,np.asarray(anc['pca_basis_'+fc],float))
        ready[reg]=(d,net,ctx,force,fdata)
    def evaluate(q,scale):
        out={}
        for reg,(d,net,ctx,force,fdata) in ready.items():
            branch=np.zeros((1,12),dtype=np.float32)
            branch[0,:3]=G.MAT.astype(np.float32)
            for side,fc in zip(('left','right'),G.FACES[reg]):
                ids=ctx[side+'_slice']; st=starts[fc]
                branch[0,ids]=(q[st:st+COUNTS[FACES.index(fc)]]*scale[st:st+COUNTS[FACES.index(fc)]]).astype(np.float32)
            with torch.no_grad():
                lifted=hard(torch.zeros((1,len(d['ds']['coordinates']),3),dtype=torch.float32),
                            torch.as_tensor(branch,dtype=torch.float32),ctx).cpu().numpy()
            U=B6.predict_b5(d,net,branch,lifted,dev)[0]
            with torch.no_grad():
                fs,fh,fl=force.parts(torch.as_tensor(U,dtype=torch.float64),
                                     torch.as_tensor(G.MAT,dtype=torch.float64))
                nodal=(fs+fh).cpu().numpy()
            for fc,(ids,pca) in fdata.items():
                gg=pca.T@nodal[ids].reshape(-1)
                if gg.shape!=(COUNTS[FACES.index(fc)],) or not np.isfinite(gg).all():
                    raise RuntimeError('Nonfinite trained B5+Galerkin mode '+fc)
                out[fc]=gg
        if len(out)!=4:raise RuntimeError('Expected 4 inside NO interfaces')
        return out
    return evaluate

def run(root,check_only=False):
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    plan,q,scale,psha=load(root)
    fn=OUT
    if not check_only and (root/fn).exists() and any((root/fn).iterdir()):
        raise RuntimeError('Refuse overwrite: '+str(root/fn))
    evaluate=evaluator(root)
    center=evaluate(q,scale)
    if check_only:
        print('H5C6B CHECK PASS | exact checkpoint, original anchor, PCA and B5 force reconstruction | '+str({k:len(v) for k,v in center.items()}))
        return
    starts={};i=0
    for fc,n in zip(FACES,COUNTS):starts[fc]=i;i+=n
    records=[]
    for qi in (6,15):
        for c in CENTERS:
            value={}
            for sg in (-1,1):
                x=q.copy();x[qi]+=c+sg*STEP
                value[sg]=evaluate(x,scale)
            for face in SELECT[qi]:
                for mode in range(COUNTS[FACES.index(face)]):
                    g=float((value[1][face][mode]-value[-1][face][mode])/(2.*STEP))
                    records.append(dict(input_q_index_0based=qi,center_normalized_q_shift=c,
                                        face=face,output_q_index_0based=starts[face]+mode,
                                        fresh_trained_B5_Galerkin_dg_dq_N_per_q=g))
    if len(records)!=54:raise RuntimeError('Wrong record count')
    folder=root/fn;folder.mkdir(parents=True)
    file=folder/'H5C6_trained_B5_fresh_derivatives.csv'
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    rep=dict(stage='H5-C6-B',anchor_sha256=plan['anchor_sha256'],plan_sha256=psha,
             csv_sha256=sha(file),derivative_rows=54,step=STEP,centers=list(CENTERS),
             fresh_B5_network_evaluations=True,force_proxy='B9A10L + B9A10K fitted hourglass',
             fully_coupled=False,exact_Abaqus_force_law=False)
    (folder/'H5C6_trained_B5_summary.json').write_text(json.dumps(rep,indent=2)+'\n')
    print('H5C6B SAVED',folder)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('selftest','check','run'))
    p.add_argument('--project',default=str(MAC))
    a=p.parse_args()
    if a.stage=='selftest':return selftest()
    root=Path(a.project).expanduser().resolve()
    if not root.is_dir():raise FileNotFoundError(root)
    run(root,a.stage=='check')
if __name__=='__main__':main()
