#!/usr/bin/env python3
"""B9A11W2-F2 Mac: independent +/- Abaqus load-pair stiffness-action audit.

Exports: Abaqus U+,U-, RF+,RF- from same prescribed-q subdomains,
material fixed. Compare approximate internal force difference with applied
external nodal load, and boundary force changes with Abaqus RF differences.

This is a tangent ACTION test in two selected loading directions per region;
NOT an exact assembled Abaqus K matrix, not off-solution tangent validation,
not a fully coupled seven-region model. B9A10L/K is approximate.
"""
from __future__ import annotations
import argparse,hashlib,csv,json,importlib,sys
from pathlib import Path
import numpy as np

EXPORT='B9A11W2F2_exports'
OUT='65AM_B9A11W2F2_tangent_action_audit'
REGIONS=(('inner_left','L'),('inner_right','R'))
PATTERNS=('mid_u2','offset_u1')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as fh:
        for piece in iter(lambda:fh.read(1<<20),b''):h.update(piece)
    return h.hexdigest()

def metrics(actual,pred,scale=None):
    a=np.asarray(actual,float).reshape(-1);b=np.asarray(pred,float).reshape(-1)
    if a.shape!=b.shape:raise RuntimeError('Unmatched force shapes')
    n=float(np.linalg.norm(a));p=float(np.linalg.norm(b))
    scale=n if scale is None else float(scale)
    if scale<=1e-14:raise RuntimeError('No measurable reference force difference')
    return dict(error_pct=100*np.linalg.norm(b-a)/scale,
                cosine=float(np.dot(a,b)/max(n*p,1e-30)),
                candidate_over_reference_norm=p/max(n,1e-30))

def selftest():
    u=np.array([.1,2.,-.1]);m=metrics(u,u)
    assert m['error_pct']<1e-12 and abs(m['cosine']-1)<1e-12
    m2=metrics(u,2*u)
    assert abs(m2['error_pct']-100)<1e-12
    # A known symmetric 2x2 stiffness applied to +/- loads.
    K=np.array([[4.,1.],[1.,3.]])
    f=np.array([2.,0.]);up=np.linalg.solve(K,f);um=-up
    assert np.linalg.norm(K@((up-um)/4)-np.array([1.,0.]))<1e-12
    print('B9A11W2F2 MAC SELFTEST PASS | paired load stiffness action | metrics')

def load(root):
    d=root/EXPORT
    p=d/'B9A11W2F2_FEM_load_pairs.npz'; m=d/'B9A11W2F2_windows_summary.json'
    if not p.is_file() or not m.is_file():raise FileNotFoundError('Missing Windows F2 NPZ/JSON exports')
    meta=json.loads(m.read_text())
    if sha(p)!=meta['payload_sha256'] or meta.get('paired_jobs')!=8:
        raise RuntimeError('F2 Windows export hash/case count mismatch')
    with np.load(p,allow_pickle=False) as z:
        arr={k:np.asarray(z[k]).copy() for k in z.files}
    F=float(meta['load_amplitude_N'])
    if abs(float(arr['load_amplitude_N'])-F)>1e-12:raise RuntimeError('Wrong load amplitude')
    if str(arr['anchor_sha256'].item())!=meta['anchor_sha256']:raise RuntimeError('Wrong anchor hash')
    for region,L in REGIONS:
        n=len(arr[f'labels_{L}']);x=arr[f'X_{L}']
        if n!=1008 or x.shape!=(1008,3):raise RuntimeError('Unexpected mesh')
        for name in ['U0','RF0']:
            if arr[f'{name}_{L}'].shape!=(n,3):raise RuntimeError('Bad '+name)
        for pat in PATTERNS:
            for sn in 'PM':
                for key in ('U','RF'):
                    if arr[f'{key}_{L}_{pat}_{sn}'].shape!=(n,3):raise RuntimeError('Missing/invalid '+key+' '+L+pat+sn)
    return arr,meta

def run(root,tag,write):
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    import torch
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    W0=importlib.import_module('65AM_B9A11W0_weak_form_gate')
    L=importlib.import_module('65AM_B9A10L_torch_force')
    H=importlib.import_module('65AM_B9A10H_mac_weakform_validation')
    beta=W0.require(root)
    data,metadata=load(root)
    from importlib import import_module
    b9=import_module('65AM_B9_mac_saved_state')
    anchor,anch_meta=b9.load_anchor(root)
    if metadata['anchor_sha256']!=anch_meta['anchor_sha256']:
        raise RuntimeError('Windows and Mac 65V anchors differ')
    params=torch.as_tensor(np.asarray(anchor['material'],float),dtype=torch.float64)
    rows=[]
    for region,p in REGIONS:
        labels=data[f'labels_{p}'];X=data[f'X_{p}'];conn=data[f'conn_{p}']
        U0=data[f'U0_{p}']; RF0=data[f'RF0_{p}']
        bc=H.boundary(X)
        if len(np.unique(labels))!=len(labels) or int(np.sum(bc))!=224:
            raise RuntimeError('Unexpected prescribed interface face count')
        if np.min(conn)<1 or np.max(conn)>len(labels):raise RuntimeError('F2 connectivity must contain Abaqus node labels')
        fm=L.ConstitutiveC3D8R(labels,X,conn,
            beta,root/'65AM_B9A10K_hourglass_operator.py',device='cpu',dtype=torch.float64)
        # Do NOT inspect FEM target when computing candidate constitutive forces.
        def parts(u):
            with torch.no_grad():
                fconst,fhg,_=fm.parts(torch.as_tensor(np.asarray(u,float),dtype=torch.float64),params)
            return fconst.cpu().numpy(),fhg.cpu().numpy()
        const0,hg0=parts(U0)
        for pat in PATTERNS:
            record=metadata['regions'][region]['patterns'][pat]
            label=int(record['node']);comp=int(record['component'])-1
            idx=np.flatnonzero(labels==label)
            if len(idx)!=1:raise RuntimeError('Load node not in export '+region+pat)
            i=int(idx[0]);
            if bc[i]:raise RuntimeError('Load DOF prescribed; invalid tangent experiment')
            UP=data[f'U_{p}_{pat}_P'];UM=data[f'U_{p}_{pat}_M']
            RP=data[f'RF_{p}_{pat}_P'];RM=data[f'RF_{p}_{pat}_M']
            if max(np.max(abs(UP[bc]-U0[bc])),np.max(abs(UM[bc]-U0[bc])))>2e-6:
                raise RuntimeError('Known q changed')
            # This vector is the FEM displacement tangent response to 1 N applied at a free DOF.
            v=(UP-UM)/(2*metadata['load_amplitude_N'])
            ftarget=np.zeros_like(v);ftarget[i,comp]=1.
            Pc,Hc=parts(UP);Mc,Mh=parts(UM)
            constit=(Pc-Mc)/(2*metadata['load_amplitude_N'])
            hourglass=(Hc-Mh)/(2*metadata['load_amplitude_N'])
            predicted=constit+hourglass
            # Independent check: tangent at the converged reference, evaluated along v.
            eps=.1 # units N equivalent; uses u0 +/- 0.1*v
            pconst,phg=parts(U0+eps*v)
            mconst,mhg=parts(U0-eps*v)
            local=(pconst+phg-mconst-mhg)/(2*eps)
            fem_boundary=(RP-RM)/(2*metadata['load_amplitude_N'])
            fe=ftarget[~bc]; pred_free=predicted[~bc]; cfree=constit[~bc]
            mf=metrics(fe,pred_free);mc=metrics(fe,cfree);t=metrics(fe,local[~bc])
            rb=metrics(fem_boundary[bc],predicted[bc])
            cb=metrics(fem_boundary[bc],constit[bc])
            lin=float(np.linalg.norm(UP+UM-2*U0)/max(np.linalg.norm(UP-UM),1e-20))
            row=dict(region=region,pattern=pat,load_node=label,component=comp+1,
                     nominal_pair_force_N=metadata['load_amplitude_N'],
                     FEM_tangent_displacement_L2_mm_per_N=float(np.linalg.norm(v)),
                     FEM_nonlinearity_ratio=lin,
                     full_free_error_pct=mf['error_pct'],full_free_cosine=mf['cosine'],
                     constit_only_free_error_pct=mc['error_pct'],constit_only_free_cosine=mc['cosine'],
                     at_baseline_free_error_pct=t['error_pct'],
                     full_boundary_reaction_error_pct=rb['error_pct'],
                     constit_only_boundary_reaction_error_pct=cb['error_pct'],
                     full_boundary_cosine=rb['cosine'],
                     hourglass_free_per_applied_load_pct=100*np.linalg.norm(hourglass[~bc]),
                     actual_boundary_RF_L2_N_per_N=float(np.linalg.norm(fem_boundary[bc])))
            rows.append(row)
            print('F2',region,pat,'K action free error %.4f%%'%mf['error_pct'],
                  'boundary reaction %.4f%%'%rb['error_pct'],flush=True)
    if not write:
        print('F2 CHECK PASS | data SHA, frozen anchor, 8 ODB pairs, force test')
        return
    dest=root/'results'/OUT/tag
    if dest.exists():raise FileExistsError('Use new tag; existing results protected: '+str(dest))
    dest.mkdir(parents=True)
    with (dest/'B9A11W2F2_stiffness_actions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=dict(stage='B9A11W2-F2', fixed_prescribed_q=True,source='Independent +/- Abaqus nodal loads',
        tangent_action_at_equilibrated_FEM_baseline_not_full_matrix=True,
        not_offsolution_B5_tangent_proof=True,not_fully_coupled=True,
        approximate_force_model='B9A10L/K NOT exact Abaqus law',load_amplitude_N=metadata['load_amplitude_N'],
        n_pairs=len(rows),rows=rows)
    (dest/'B9A11W2F2_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    for field,filename,label in [
        ('full_free_error_pct','B9A11W2F2_free_tangent_error.png','Relative error in free K action (%)'),
        ('full_boundary_reaction_error_pct','B9A11W2F2_boundary_reaction_error.png','Boundary reaction secant error (%)')]:
        fig,ax=plt.subplots(figsize=(9,4))
        x=np.arange(len(rows))
        vals=[r[field] for r in rows]
        ax.bar(x,vals,label='Constitutive + HG')
        alt='constit_only_free_error_pct' if 'free' in field else 'constit_only_boundary_reaction_error_pct'
        ax.scatter(x,[r[alt] for r in rows],marker='x',label='Constitutive only')
        ax.set_xticks(x,[r['region'].replace('inner_','')+' '+r['pattern'] for r in rows],rotation=23,ha='right')
        ax.set_ylabel(label);ax.legend();ax.set_title('B9A11W2F2: independently applied Abaqus loads; fixed prescribed q')
        fig.tight_layout();fig.savefig(dest/filename,dpi=170);plt.close(fig)
    print('F2 DONE',dest)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['selftest','check','run'],required=True)
    p.add_argument('--project',default='.')
    p.add_argument('--tag',default='audit01')
    a=p.parse_args()
    if a.stage=='selftest':selftest();return
    run(Path(a.project).expanduser().resolve(),a.tag,a.stage=='run')
if __name__=='__main__':main()
