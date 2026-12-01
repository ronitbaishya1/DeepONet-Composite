#!/usr/bin/env python3
"""H5-C4 Mac: compare physical Abaqus inner reaction q-derivatives with
old 65V NO and trained B5 + frozen Galerkin from the completed C2 pilot.

Requires:
  H5_C2_probes/pilot01/manifest.json (frozen +/-q source)
  H5_C4_exports/H5C4_true_reference.npz + H5C4_windows_summary.json
  results/65AM_B9A11H5C2_secants/pilot01/H5C2_component_secants.csv
  results/65AM_B9A11H5C2_secants/pilot01/H5C2_summary.json
  B9A3_exports/B9A3_NO_reference.npz + B9A3_windows_summary.json
  B9_coupled_anchor/B9_65V_anchor.npz + B9_65V_anchor_manifest.json
  results/65AM_B9A11H5C3_matched_reaction_truth/matched01/H5C3_component_truth.csv
The previous C2 old/new slopes were calculated at exactly the same frozen
q +/-0.01 as the new Abaqus runs. No FEM data is fed back to the forward model.
"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

NAMES=('left_outer','left_inner','center_left','center_right','right_inner','right_outer')
COUNTS=(4,4,5,5,4,4)
FACES={6:('left_inner','center_left'),15:('center_right','right_inner')}
DEST='results/65AM_B9A11H5C4_true_q_derivatives'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())

def readcsv(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))

def savetable(path,rows):
    if not rows:raise ValueError('No table records')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def slices():
    d={};j=0
    for face,k in zip(NAMES,COUNTS):d[face]=slice(j,j+k);j+=k
    assert j==26
    return d

def rmsa(x):return float(np.sqrt(np.mean(np.asarray(x,float)**2)))

def cos(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-24))

def e_rel(a,b):
    # If reference slope nearly vanishes, interpret with absolute error instead.
    bn=float(np.linalg.norm(b))
    return None if bn<1e-12 else float(100*np.linalg.norm(np.asarray(a)-np.asarray(b))/bn)

def expected_pid(idx,sign):return 'q%02d_%s'%(idx,'plus' if sign==1 else 'minus')

def selftest():
    # q is NORMALIZED (not physical mm); for linear reference, derivative is exact.
    delta=.01;center=np.array([2.,3.,-1.]); slope=np.array([.5,-2.,4.])
    gp=center+delta*slope; gm=center-delta*slope
    assert np.allclose((gp-gm)/(2*delta),slope)
    assert np.allclose((gp+gm)/2,center)
    # Anti-sign/coordinate mismatch must be detected in a real export.
    assert slices()['left_inner']==slice(4,8)
    assert slices()['center_right']==slice(13,18)
    print('H5-C4 MAC SELFTEST PASS | physical PCA reactions | normalized-q secants | 18 modes')

def load_inputs(root,args):
    plan_path=root/'H5_C2_probes'/args.c2_tag/'manifest.json'
    a_path=root/'B9_coupled_anchor'/'B9_65V_anchor.npz'
    a_meta=root/'B9_coupled_anchor'/'B9_65V_anchor_manifest.json'
    r_path=root/'H5_C4_exports'/'H5C4_true_reference.npz'
    r_meta=root/'H5_C4_exports'/'H5C4_windows_summary.json'
    old_path=root/'results'/'65AM_B9A11H5C2_secants'/args.c2_tag/'H5C2_component_secants.csv'
    old_meta=root/'results'/'65AM_B9A11H5C2_secants'/args.c2_tag/'H5C2_summary.json'
    b9_path=root/'B9A3_exports'/'B9A3_NO_reference.npz'
    b9_meta=root/'B9A3_exports'/'B9A3_windows_summary.json'
    c3_path=root/'results'/'65AM_B9A11H5C3_matched_reaction_truth'/args.c3_tag/'H5C3_component_truth.csv'
    paths=(plan_path,a_path,a_meta,r_path,r_meta,old_path,old_meta,b9_path,b9_meta,c3_path)
    for p in paths:
        if not p.is_file():raise FileNotFoundError('Required existing file missing: '+str(p))
    M=read(plan_path);Ameta=read(a_meta);Rmeta=read(r_meta);C2=read(old_meta);B9meta=read(b9_meta)
    ahash=sha(a_path)
    if Ameta.get('anchor_sha256')!=ahash or M.get('anchor_sha256')!=ahash or Rmeta.get('anchor_sha256')!=ahash:
        raise ValueError('Anchor SHA mismatch among C2/C3/C4')
    if Rmeta.get('C2_manifest_sha256')!=sha(plan_path) or Rmeta.get('reference_sha256')!=sha(r_path):
        raise ValueError('Windows physical Abaqus export or frozen plan checksum mismatch')
    if B9meta.get('anchor_sha256')!=ahash or B9meta.get('export_sha256')!=sha(b9_path):
        raise ValueError('Original B9A3 matched Abaqus reference mismatch')
    if C2.get('anchor_sha256')!=ahash or list(C2.get('q_columns_tested',[]))!=[6,15]:
        raise ValueError('C2 saved analysis has wrong q inputs')
    if M.get('stage')!='H5-C2-plan' or M.get('indices_0based')!=[6,15]:
        raise ValueError('Only the frozen C2 pilot 6/15 is supported')
    delta=float(M['delta_q_normalized'])
    if not (delta>0 and abs(delta-float(Rmeta['delta_q_normalized']))<1e-12
            and abs(delta-float(C2['q_delta']))<1e-12):
        raise ValueError('q finite-difference steps mismatch')
    if Rmeta.get('jobs_passed')!=4 or Rmeta.get('independent_inner_Abaqus_jobs')!=4:
        raise ValueError('Not all four Abaqus inner subdomains completed')
    if {d['id'] for d in Rmeta['jobs']} != {p['id'] for p in M['probes']}:
        raise ValueError('Windows job labels do not match C2 manifest')
    with np.load(a_path,allow_pickle=False) as a:
        q0=np.asarray(a['q'],float);force_scale=np.asarray(a['force_scale'],float)
        anchor_material=np.asarray(a['material'],float)
        if not np.allclose(q0,M['q_base_normalized'],atol=1e-12,rtol=0):
            raise ValueError('Anchor 26D q differs from C2 plan')
        if force_scale.shape!=(26,) or (force_scale<=0).any():raise ValueError('Bad anchor force normalization')
    if not np.allclose(M['material_MPa'],anchor_material,atol=1e-8,rtol=0):
        raise ValueError('Wrong material in C2 plan')
    with np.load(r_path,allow_pickle=False) as r:
        if str(r['anchor_sha256'].item())!=ahash or str(r['C2_manifest_sha256'].item())!=sha(plan_path):
            raise ValueError('C4 NPZ provenance mismatch')
        if not np.allclose(r['material_MPa'],anchor_material,atol=1e-8,rtol=0):
            raise ValueError('C4 exported material mismatch')
        if not np.allclose(r['q_base_normalized'],q0,atol=1e-12,rtol=0):
            raise ValueError('C4 exported q baseline mismatch')
        reference={}
        for pr in M['probes']:
            pid=pr['id'];idx=int(pr['q_index_0based']);sgn=int(pr['sign'])
            if pid!=expected_pid(idx,sgn) or idx not in FACES:raise ValueError('Probe ID/index drift')
            if not np.allclose(r['q_'+pid],pr['q_normalized'],atol=1e-12,rtol=0):
                raise ValueError('C4 q mismatch for '+pid)
            g=np.asarray(r['g_'+pid],float)
            nk=sum(COUNTS[NAMES.index(f)] for f in FACES[idx])
            if g.shape!=(nk,) or not np.isfinite(g).all():raise ValueError('Bad Abaqus reactions for '+pid)
            reference[(idx,sgn)]=g
            j=0
            for face in FACES[idx]:
                nodal=np.asarray(r['nodal_RF_'+pid+'_'+face],float)
                if nodal.shape!=(112,3) or not np.isfinite(nodal).all():
                    raise ValueError('Bad Abaqus nodal reaction provenance '+pid+'/'+face)
                j+=COUNTS[NAMES.index(face)]
    with np.load(b9_path,allow_pickle=False) as ref:
        if str(ref['anchor_sha256'].item())!=ahash:raise ValueError('B9A3 NPZ wrong anchor')
        baseline=np.asarray(ref['reference_NO_g'],float)
        mask=np.asarray(ref['reference_mask'],int)
        if baseline.shape!=(26,) or mask.shape!=(26,):raise ValueError('Bad B9A3 baseline')
        for idx in FACES:
            for face in FACES[idx]:
                sl=slices()[face]
                if np.any(mask[sl]!=1) or not np.isfinite(baseline[sl]).all():
                    raise ValueError('B9A3 baseline missing FEM reaction '+face)
    C2rows=readcsv(old_path)
    c3rows=readcsv(c3_path)
    lookup={}
    for row in C2rows:
        key=(int(row['input_q_index_0based']),int(row['output_index_0based']))
        if key in lookup:raise ValueError('Duplicate C2 secant: '+str(key))
        lookup[key]=row
    baseline_comp={int(row['global_q_index']):row for row in c3rows}
    for j,row in baseline_comp.items():
        if not np.isfinite(baseline[j]) or abs(float(row['reference_abaqus_RF_N'])-float(baseline[j]))>1e-6:
            raise ValueError('C3 component reference differs from B9A3 baseline at global mode '+str(j))
    for idx in FACES:
        for face in FACES[idx]:
            sl=slices()[face]
            for j in range(sl.start,sl.stop):
                if (idx,j) not in lookup or j not in baseline_comp:
                    raise ValueError('Missing C2/C3 mode '+str((idx,j)))
                if lookup[idx,j]['output_interface']!=face or baseline_comp[j]['interface']!=face:
                    raise ValueError('C2/C3 interface order mismatch '+str((idx,j)))
    return M,reference,baseline,force_scale,lookup,baseline_comp,{
       'anchor_sha256':ahash,'C2_manifest_sha256':sha(plan_path),'Abaqus_reference_sha256':sha(r_path),
       'C2_component_secants_sha256':sha(old_path),'B9A3_reference_sha256':sha(b9_path)}

def compute(M,reference,baseline,force_scale,lookup,baseline_comp,provenance):
    delta=float(M['delta_q_normalized']);slc=slices();face_rows=[];component_rows=[];mid_rows=[]
    for idx in (6,15):
        minus=reference[idx,-1];plus=reference[idx,1]
        Jtrue=(plus-minus)/(2*delta); mid=(plus+minus)/2
        pos=0
        for face in FACES[idx]:
            sl=slc[face];k=sl.stop-sl.start
            jf=Jtrue[pos:pos+k];midf=mid[pos:pos+k];g0=baseline[sl]
            old=np.array([float(lookup[idx,j]['old_NO_slope_N_per_q']) for j in range(sl.start,sl.stop)])
            new=np.array([float(lookup[idx,j]['new_NO_slope_N_per_q']) for j in range(sl.start,sl.stop)])
            sc=force_scale[sl]
            e_old=(old-jf)/sc;e_new=(new-jf)/sc
            merror=(midf-g0)/sc
            base_new=np.array([float(baseline_comp[j]['new_B5_Galerkin_N']) for j in range(sl.start,sl.stop)])
            base_old=np.array([float(baseline_comp[j]['old_NO_N']) for j in range(sl.start,sl.stop)])
            # q0 offset is reported separately from derivative mismatch.
            face_rows.append({'input_q_index_0based':idx,'face':face,'n_modes':k,
               'FEM_slope_rms_N_per_q':rmsa(jf),
               'old_slope_relative_error_pct':e_rel(old,jf),
               'new_slope_relative_error_pct':e_rel(new,jf),
               'old_slope_scaled_error_rms_per_q':rmsa(e_old),
               'new_slope_scaled_error_rms_per_q':rmsa(e_new),
               'old_slope_cosine_vs_FEM':cos(old,jf),
               'new_slope_cosine_vs_FEM':cos(new,jf),
               'new_better_by_scaled_RMS':bool(rmsa(e_new)<rmsa(e_old)),
               'anchor_old_force_error_rms_N':rmsa(base_old-g0),
               'anchor_new_force_error_rms_N':rmsa(base_new-g0),
               'FEM_midpoint_minus_anchor_rms_N':rmsa(midf-g0),
               'FEM_midpoint_curvature_over_perturbation':float(np.linalg.norm(midf-g0)/max(np.linalg.norm(delta*jf),1e-12))})
            for i,j in enumerate(range(sl.start,sl.stop)):
                component_rows.append({'input_q_index_0based':idx,'output_q_index_0based':j,'face':face,
                  'Abaqus_dg_dq_N_per_q':float(jf[i]),'old_NO_dg_dq_N_per_q':float(old[i]),
                  'trained_B5_Galerkin_dg_dq_N_per_q':float(new[i]),
                  'old_minus_Abaqus_N_per_q':float(old[i]-jf[i]),
                  'new_minus_Abaqus_N_per_q':float(new[i]-jf[i]),
                  'force_scale_N':float(sc[i]),
                  'old_scaled_error_per_q':float(e_old[i]),
                  'new_scaled_error_per_q':float(e_new[i]),
                  'Abaqus_plus_N':float(plus[pos+i]),'Abaqus_minus_N':float(minus[pos+i]),
                  'Abaqus_anchor_N':float(g0[i]),'Abaqus_midpoint_N':float(midf[i])})
            mid_rows.append({'input_q_index_0based':idx,'face':face,
              'Abaqus_midpoint_vs_anchor_normalized_RMS':rmsa(merror),
              'Abaqus_mean_curvature_N':rmsa(midf-g0)})
            pos+=k
    summary={'stage':'H5-C4','status':'PASS','q_columns':[6,15],
      'delta_normalized_q':delta,'Abaqus_new_ODB_count':4,
      'matched_output_modes':len(component_rows),
      'faces_where_trained_B5_Galerkin_slope_more_accurate':sum(int(r['new_better_by_scaled_RMS']) for r in face_rows),
      'faces_compared':len(face_rows),
      'old_scaled_derivative_error_rms':rmsa([c['old_scaled_error_per_q'] for c in component_rows]),
      'new_scaled_derivative_error_rms':rmsa([c['new_scaled_error_per_q'] for c in component_rows]),
      'max_FEM_midpoint_normalized_RMS':max(x['Abaqus_midpoint_vs_anchor_normalized_RMS'] for x in mid_rows),
      'provenance':provenance,
      'interpretation_limit':'2 of 26 q Jacobian columns; prescribed-q C3D8R subdomain references; not an equilibrated 7-region solve. Source C2 NO slopes remain frozen.'}
    return summary,face_rows,component_rows,mid_rows

def plots(folder,faces,components):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.arange(len(faces));width=.36
    names=[f"q{r['input_q_index_0based']} / {r['face']}" for r in faces]
    fig,ax=plt.subplots(figsize=(10.5,5))
    ax.bar(x-width/2,[r['old_slope_scaled_error_rms_per_q'] for r in faces],width,label='Original 65V NO')
    ax.bar(x+width/2,[r['new_slope_scaled_error_rms_per_q'] for r in faces],width,label='Trained B5 + Galerkin')
    ax.set_xticks(x,names,rotation=17,ha='right');ax.set_ylabel('RMS |model - FEM slope| / 65V force scale, per q')
    ax.set_title('H5-C4 | true Abaqus q-derivative vs NO models (lower is better)')
    ax.grid(axis='y',alpha=.18);ax.legend();fig.tight_layout()
    fig.savefig(folder/'H5C4_interface_jacobian_error.png',dpi=180);plt.close(fig)
    x=np.arange(len(components));fig,ax=plt.subplots(figsize=(12,5))
    ax.axhline(0,color='grey',lw=.8)
    ax.plot(x,[r['old_scaled_error_per_q'] for r in components],'o-',label='Original NO − FEM slope')
    ax.plot(x,[r['new_scaled_error_per_q'] for r in components],'s-',label='Trained B5+Galerkin − FEM slope')
    ax.set_xticks(x,[f"q{r['input_q_index_0based']}:{r['output_q_index_0based']}" for r in components],rotation=55,ha='right')
    ax.set_ylabel('Slope error / 65V component force scale (per normalized q)')
    ax.set_title('H5-C4 | derivative error for 18 matched PCA modes');ax.grid(alpha=.18);ax.legend();fig.tight_layout()
    fig.savefig(folder/'H5C4_component_jacobian_error.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.8))
    ax.bar(x=np.arange(len(faces)),height=[r['FEM_midpoint_curvature_over_perturbation'] for r in faces])
    ax.set_xticks(np.arange(len(faces)),names,rotation=17,ha='right');ax.set_ylabel('|FEM pair midpoint − anchor| / |FEM half-step change|')
    ax.set_title('H5-C4 | check local nonlinearity / FEM anchor consistency');ax.grid(axis='y',alpha=.18);fig.tight_layout()
    fig.savefig(folder/'H5C4_FEM_midpoint_check.png',dpi=180);plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',required=True,choices=('selftest','check','analyze'))
    ap.add_argument('--project',default='.')
    ap.add_argument('--c2-tag',default='pilot01')
    ap.add_argument('--c3-tag',default='matched01')
    ap.add_argument('--tag',default='trueq01')
    ar=ap.parse_args()
    if ar.stage=='selftest':selftest();return
    root=Path(ar.project).expanduser().resolve()
    M,reference,baseline,scale,lookup,basec,prov=load_inputs(root,ar)
    summary,faces,comps,mid=compute(M,reference,baseline,scale,lookup,basec,prov)
    print('H5-C4 CHECK PASS | 4 ODBs | 2 normalized-q columns | 18 matched component slopes')
    print('Original normalized slope RMSE',round(summary['old_scaled_derivative_error_rms'],6))
    print('Trained B5+Galerkin normalized slope RMSE',round(summary['new_scaled_derivative_error_rms'],6))
    print('Faces improved',summary['faces_where_trained_B5_Galerkin_slope_more_accurate'],'/',summary['faces_compared'])
    if ar.stage=='check':print('CHECK ONLY: no outputs written');return
    out=root/DEST/ar.tag
    if out.exists():raise FileExistsError('Protected output already exists: '+str(out))
    out.mkdir(parents=True)
    (out/'H5C4_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    savetable(out/'H5C4_face_derivatives.csv',faces)
    savetable(out/'H5C4_component_derivatives.csv',comps)
    savetable(out/'H5C4_midpoint_checks.csv',mid)
    plots(out,faces,comps)
    print('H5-C4 ANALYSIS COMPLETE:',out)

if __name__=='__main__':main()
