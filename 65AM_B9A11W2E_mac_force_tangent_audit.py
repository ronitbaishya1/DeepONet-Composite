#!/usr/bin/env python3
"""B9A11W2E: independently benchmark candidate orthotropic C3D8R force responses.

E1: Abaqus reaction changes along *equilibrated* interface-q solutions, fixed material.
E2: Abaqus +/-3% material reaction derivatives, identical prescribed q.
Also splits candidate constitutive and fitted-hourglass force contributions.

This does NOT verify a fixed-U Abaqus stiffness tangent. Abaqus material derivatives
include relaxation of interior displacements. No FEM truth is used to calibrate.
Read-only, no retraining, no checkpoint modification, no coupling inference.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib, json, math, sys
from pathlib import Path
import numpy as np

REGIONS=(('inner_left','L'),('inner_right','R'))
PROPS=('E1','E2','G12')
CASES=('base','E1_M','E1_P','E2_M','E2_P','G12_M','G12_P')
EXPORT='B9A11W2E_exports'
OUT='65AM_B9A11W2E_force_tangent_audit'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def rms(x):
    a=np.asarray(x,float)
    return float(np.sqrt(np.mean(a*a)))

def compare(truth,pred):
    a=np.asarray(truth,float).ravel(); b=np.asarray(pred,float).ravel()
    aa=float(np.linalg.norm(a));bb=float(np.linalg.norm(b))
    return {'truth_norm':aa,'candidate_norm':bb,
            'relative_error_pct':100*float(np.linalg.norm(b-a))/max(aa,1e-13),
            'cosine':float(np.dot(a,b)/max(aa*bb,1e-20)),
            'amplitude_ratio':bb/max(aa,1e-13)}

def csv_out(path,rows):
    if not rows:raise RuntimeError('Cannot output empty table '+str(path))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def selftest():
    eps=.03
    p=np.asarray([45000.,12000.,4500.]);lo=p.copy();hi=p.copy()
    lo[0]*=(1-eps);hi[0]*=(1+eps)
    # derivative with respect to log-material: df/dlogp=p*df/dp
    f=lambda x:2*x[0]+x[1]
    assert abs((f(hi)-f(lo))/(2*eps)-2*p[0])<1e-8
    assert abs(compare([1,2],[1,2])['relative_error_pct'])<1e-10
    assert abs(compare([1,2],[1,2])['cosine']-1)<1e-12
    q=np.array([[0.,0.,0.],[1.,0.,0.]])
    assert np.linalg.norm(q[1]-q[0])==1
    print('B9A11W2E MAC SELFTEST PASS | reaction secants, log-material derivative, vector metrics')

def setup(root):
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    import torch
    W0=importlib.import_module('65AM_B9A11W0_weak_form_gate')
    H=importlib.import_module('65AM_B9A10H_mac_weakform_validation')
    B9=importlib.import_module('65AM_B9_mac_saved_state')
    L=importlib.import_module('65AM_B9A10L_torch_force')
    beta=W0.require(root)  # authenticate previous H ODB exports and fitted proxy
    anchor,_=B9.load_anchor(root)
    tfile=root/'B9A11T_exports'/'B9A11T_U_reference.npz'
    tsummary=root/'B9A11T_exports'/'B9A11T_windows_summary.json'
    addon=root/EXPORT/'B9A11W2E_T_RF.npz'
    addonmeta=root/EXPORT/'B9A11W2E_windows_summary.json'
    for p in (tfile,tsummary,addon,addonmeta):
        if not p.is_file():raise FileNotFoundError('Missing input '+str(p))
    tm=json.loads(tsummary.read_text());wm=json.loads(addonmeta.read_text())
    if tm.get('npz_sha256')!=sha(tfile) or wm.get('source_T_U_sha256')!=sha(tfile) or wm.get('rf_npz_sha256')!=sha(addon):
        raise RuntimeError('FEM reaction export does not match B9A11T U fields (SHA256)')
    if not tm.get('all_jobs_pass') or not wm.get('all_jobs_pass') or wm.get('cases')!=14:
        raise RuntimeError('Incomplete source FEM jobs')
    with np.load(tfile,allow_pickle=False) as z:T={k:np.asarray(z[k]).copy() for k in z.files}
    with np.load(addon,allow_pickle=False) as z:R={k:np.asarray(z[k]).copy() for k in z.files}
    if tuple(T['case_ids'].astype(str))!=CASES or tuple(R['case_ids'].astype(str))!=CASES:
        raise RuntimeError('B9A11T case ordering differs')
    if str(T['anchor_sha256'].item())!=str(R['anchor_sha256'].item()):raise RuntimeError('Anchor hash mismatch')
    fraction=float(T['fraction'].item())
    if abs(fraction-.03)>1e-12:raise RuntimeError('Expected +/- 3% material perturbations')
    hfile=root/W0.H_PATH
    with np.load(hfile,allow_pickle=False) as z: A={k:np.asarray(z[k]).copy() for k in z.files}
    with np.load(root/W0.PLAN,allow_pickle=False) as z:P={k:np.asarray(z[k]).copy() for k in z.files}
    models={}
    for region,letter in REGIONS:
        demo=H.make_case(A,'B9A9_'+letter+'01')
        if not np.array_equal(demo['node_labels'],T['labels_'+region]):
            raise RuntimeError('B9A9 FEM mesh label order differs from B9A11T: '+region)
        if np.max(abs(demo['X']-T['xyz_'+region]))>2e-5:
            raise RuntimeError('B9A9 FEM mesh differs from B9A11T: '+region)
        U=T['U_'+region];RF=R['RF_'+region]
        if U.shape!=(7,1008,3) or RF.shape!=U.shape:raise RuntimeError('Wrong T U/RF shape: '+region)
        bc=H.boundary(demo['X'])
        if np.max(abs(U[:,bc,:]-U[0:1,bc,:]))>1e-5:
            raise RuntimeError('B9A11T FEM q is not fixed: '+region)
        ref_mat=np.asarray(T['material_MPa'],float)
        for j in range(3):
            if not np.isclose(ref_mat[2*j+2,j]-ref_mat[2*j+1,j],.06*ref_mat[0,j],atol=1e-4):
                raise RuntimeError('Unexpected material +/- pairs')
        if np.any(~np.isfinite(RF)) or np.linalg.norm(RF[:,bc])<1e-9:
            raise RuntimeError('Bad Abaqus reaction data')
        models[region]=L.ConstitutiveC3D8R(demo['node_labels'],demo['X'],demo['connectivity'],
                    beta,root/'65AM_B9A10K_hourglass_operator.py',device='cpu',dtype=torch.float64)
    return dict(root=root,torch=torch,W0=W0,H=H,L=L,beta=beta,anchor=anchor,T=T,R=R,A=A,P=P,models=models)

def forward_parts(c,region,U,material):
    torch=c['torch'];m=c['models'][region]
    with torch.no_grad():
        fs,fh,_=m.parts(torch.as_tensor(np.asarray(U,float),dtype=torch.float64),
                        torch.as_tensor(np.asarray(material,float),dtype=torch.float64))
    stress=fs.cpu().numpy();hg=fh.cpu().numpy()
    return stress,hg,stress+hg

def projected(c,a,force,letter):
    H=c['H'];pieces=[]
    for face in c['W0'].FACES[letter]:
        v,scale=H.pca_force(a,force,c['anchor'],face)
        pieces.extend((v/scale).tolist())
    return np.asarray(pieces,float)

def eval_t(c):
    full=[];cases=[];paths=[]
    mat=np.asarray(c['T']['material_MPa'],float)
    for region,letter in REGIONS:
        a=c['H'].make_case(c['A'],'B9A9_'+letter+'01')
        bc=c['H'].boundary(a['X'])
        seq=[]
        for i,case in enumerate(CASES):
            u=c['T']['U_'+region][i]; rf=c['R']['RF_'+region][i]
            fs,fh,ft=forward_parts(c,region,u,mat[i])
            obj={'truth':projected(c,a,rf,letter),
                 'candidate':projected(c,a,ft,letter),
                 'constitutive':projected(c,a,fs,letter),
                 'hourglass':projected(c,a,fh,letter)}
            seq.append(obj)
            dd=compare(obj['truth'],obj['candidate'])
            cases.append(dict(family='fixed_q_material',region=region,case=case,
                              reference_free_reaction_norm_N=float(np.linalg.norm(rf[~bc])),
                              candidate_free_force_norm_N=float(np.linalg.norm(ft[~bc])),
                              candidate_constitutive_interface_norm=float(np.linalg.norm(obj['constitutive'])),
                              candidate_hourglass_interface_norm=float(np.linalg.norm(obj['hourglass'])),**dd))
        for j,p in enumerate(PROPS):
            im=2*j+1;ip=im+1
            diff={k:(seq[ip][k]-seq[im][k])/(2*.03) for k in seq[0]}
            z=compare(diff['truth'],diff['candidate'])
            base=compare(diff['truth'],diff['constitutive'])
            den=max(float(np.linalg.norm(diff['truth'])),1e-14)
            full.append(dict(family='fixed_q_material',region=region,property=p,
                reference='Abaqus +/-3% equilibrated reaction derivative per log property',
                **z,constitutive_only_error_pct=base['relative_error_pct'],
                hg_derivative_fraction_of_FEM=float(np.linalg.norm(diff['hourglass'])/den),
                approx_dG_const_norm=float(np.linalg.norm(diff['constitutive'])),
                approx_dG_hg_norm=float(np.linalg.norm(diff['hourglass']))))
            for k,face in enumerate(c['W0'].FACES[letter]):
                # each interface is 4 or 5 modes, variable-length slice located by H.SLICES
                sl=c['H'].SLICES[face]; start=0 if k==0 else len(seq[0]['truth'])-len(c['anchor']['c_'+face])
                n=len(c['anchor']['c_'+face])
                for mode in range(n):
                    i=start+mode
                    paths.append(dict(region=region,property=p,interface=face,mode=mode+1,
                        dAbaqus_dlogp=float(diff['truth'][i]),
                        dCandidate_dlogp=float(diff['candidate'][i]),
                        dConstitutive_dlogp=float(diff['constitutive'][i]),
                        dHourglass_dlogp=float(diff['hourglass'][i])))
    return full,cases,paths

def eval_q(c):
    pairrows=[];case_rows=[]
    for region,letter in REGIONS:
        vectors=[]
        mats=np.asarray(c['P']['x_'+region],float)
        for caseid in range(5,9):
            a=c['H'].make_case(c['A'],'B9A9_'+letter+f'{caseid:02d}')
            if np.max(abs(mats[caseid-1,:3]-mats[4,:3]))>1e-6:
                raise RuntimeError('Interface cases unexpectedly change material')
            fs,fh,ft=forward_parts(c,region,a['U'],mats[caseid-1,:3])
            vectors.append((caseid,mats[caseid-1,3:],{
                'truth':projected(c,a,a['RF'],letter),
                'candidate':projected(c,a,ft,letter),
                'constitutive':projected(c,a,fs,letter),
                'hourglass':projected(c,a,fh,letter)}))
            case_rows.append(dict(region=region,case='B9A9_'+letter+f'{caseid:02d}',
                                  **compare(vectors[-1][2]['truth'],vectors[-1][2]['candidate'])))
        for j in range(len(vectors)):
            for k in range(j+1,len(vectors)):
                ca,qa,va=vectors[j];cb,qb,vb=vectors[k]
                dq=qb-qa;size=float(np.linalg.norm(dq))
                if size<=1e-10:raise RuntimeError('Identical interface q in separate cases')
                a=(vb['truth']-va['truth'])/size
                b=(vb['candidate']-va['candidate'])/size
                s=(vb['constitutive']-va['constitutive'])/size
                h=(vb['hourglass']-va['hourglass'])/size
                pairrows.append(dict(family='interface_q_path',region=region,
                     pair='B9A9_'+letter+f'{ca:02d}'+'--'+f'{cb:02d}',
                     delta_q_norm=size,**compare(a,b),
                     constitutive_only_error_pct=compare(a,s)['relative_error_pct'],
                     hourglass_secant_norm=float(np.linalg.norm(h))))
    return pairrows,case_rows

def plots(folder,matrows,qrows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.1))
    for ax,(region,_) in zip(axs,REGIONS):
        sub=[r for r in matrows if r['region']==region];x=np.arange(3)
        ax.bar(x-.18,[r['relative_error_pct'] for r in sub],width=.36,label='Constitutive + HG')
        ax.bar(x+.18,[r['constitutive_only_error_pct'] for r in sub],width=.36,label='Constitutive only')
        ax.set_xticks(x,PROPS);ax.set_ylabel('Abaqus reaction derivative error (%)');ax.set_title(region)
        ax.legend(fontsize=8)
    fig.suptitle('B9A11W2-E | fixed q, equilibrated material derivative | NOT fixed-U tangent')
    fig.tight_layout();fig.savefig(folder/'B9A11W2E_material_derivative_errors.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.1))
    for ax,(region,_) in zip(axs,REGIONS):
        sub=[r for r in qrows if r['region']==region]
        ax.scatter([r['cosine'] for r in sub],[r['relative_error_pct'] for r in sub]);ax.set_title(region)
        ax.set_xlabel('Abaqus / candidate q-path derivative cosine');ax.set_ylabel('Relative error (%)')
        ax.axvline(0,color='gray',ls=':')
    fig.suptitle('B9A11W2-E | fixed material, changes in imposed interface q')
    fig.tight_layout();fig.savefig(folder/'B9A11W2E_interface_q_path_secants.png',dpi=170);plt.close(fig)

def run(args):
    root=Path(args.project).expanduser().resolve();c=setup(root)
    print('W2E CHECK PASS | authenticated B9A11T FEM U + independent RF | B9A9 q-path data')
    if args.stage=='check':return
    mat,cases,modes=eval_t(c)
    q,checks=eval_q(c)
    dst=root/'results'/OUT/args.tag
    if dst.exists():raise FileExistsError('Refusing overwrite: '+str(dst))
    dst.mkdir(parents=True)
    csv_out(dst/'B9A11W2E_material_gradients.csv',mat)
    csv_out(dst/'B9A11W2E_material_mode_gradients.csv',modes)
    csv_out(dst/'B9A11W2E_material_case_force_checks.csv',cases)
    csv_out(dst/'B9A11W2E_interface_q_secants.csv',q)
    csv_out(dst/'B9A11W2E_interface_q_case_checks.csv',checks)
    plots(dst,mat,q)
    report={'stage':'B9A11W2-E','scope':'fixed-q FEM solution-path material derivatives and fixed-material q-path secants',
            'material_derivative':'(RF(+3%)-RF(-3%))/(2*0.03), derivative with respect to log-property',
            'is_exact_fixed_displacement_Abaqus_tangent':False,
            'is_true_full_7_region_coupling':False,
            'candidate_force_law':'B9A10L/K APPROXIMATE, NOT validated Abaqus tangent',
            'force_export_hash':sha(root/EXPORT/'B9A11W2E_T_RF.npz'),
            'no_abaqus_jobs_generated':True,'no_checkpoints_changed':True,
            'material_results':mat,'interface_results':{region:{
                'mean_secant_relative_error_pct':float(np.mean([r['relative_error_pct'] for r in q if r['region']==region])),
                'mean_secant_cosine':float(np.mean([r['cosine'] for r in q if r['region']==region]))}
                for region,_ in REGIONS}}
    (dst/'B9A11W2E_summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    for row in mat:print('MATERIAL',row['region'],row['property'],'error %.2f%%'%row['relative_error_pct'],'cos %.3f'%row['cosine'])
    print('W2E DONE:',dst)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('selftest','check','run'),required=True)
    p.add_argument('--project',default='.')
    p.add_argument('--tag',default='audit01')
    a=p.parse_args()
    if a.stage=='selftest':selftest();return
    run(a)
if __name__=='__main__':main()
