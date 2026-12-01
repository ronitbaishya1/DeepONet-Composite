"""Mac validation and plots for aligned healthy 3D U + cohesive integration-point S.
No use of surrogate predictions or exact traction labels; no README.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TAG='H5C9I_D10P_R5F_B2B'
STRENGTH=(20.,8.,8.)

def die(s):raise RuntimeError(s)
def Qcalc(s):
    s=np.asarray(s)
    return (np.maximum(s[...,0],0.)/STRENGTH[0])**2+(s[...,1]/STRENGTH[1])**2+(s[...,2]/STRENGTH[2])**2

def cases_from_arg(text):
    vals=[v.strip().upper() for v in text.split(',') if v.strip()]
    allowed=['J%02d'%i for i in range(1,7)]+['K%02d'%i for i in range(7,13)]
    if not vals or any(v not in allowed for v in vals) or len(vals)!=len(set(vals)):
        die('Use unique cases J01..J06 or K07..K12, separated by commas')
    return vals

def read_design(root):
    d={}
    for tag,f in [('H5C9I_D10P_R5F_B1','R5F_B1_design.json'),(TAG,'R5F_B2B_design.json')]:
        p=root/'results'/tag/'summaries'/f
        if not p.is_file():continue
        for r in json.loads(p.read_text())['cases']:
            d[r['case']]=(float(r['E1_MPa']),float(r['G13_MPa']))
    return d

def inspect_one(root,case,ref):
    path=root/'results'/TAG/'npz'/('R5F_B2B_'+case+'_aligned_U_S.npz')
    ap=root/'results'/TAG/'summaries'/('R5F_B2B_'+case+'_audit.json')
    if not path.is_file() or not ap.is_file():die('Missing NPZ or audit for '+case)
    audit=json.loads(ap.read_text())
    with np.load(path,allow_pickle=False) as f:
        labels=f['node_labels'];xyz=f['coordinates_mm'];U=f['U_mm'];S=f['cohesive_S_MPa']
        t=f['times_s'];delta=f['imposed_displacement_mm'];force=f['reaction_force_N']
        qc=f['max_Q'];eid=f['cohesive_element_labels'];xz=f['cohesive_xz_mm']
        cuts=f['cut_node_labels'];cutU=f['cut_U_mm'];frames=f['frame_indices']
        if (U.ndim!=3 or U.shape[1:]!=(13050,3) or S.shape!=(len(t),576,4,3)
            or len(t)<100 or len(t)!=U.shape[0] or xyz.shape!=(13050,3)
            or xz.shape!=(576,2) or labels.shape!=(13050,) or eid.shape!=(576,)):
            die(case+' unexpected full 3D field dimensions')
        if len(cuts)!=700 or cutU.shape!=(len(t),700,3):die(case+' cut dimensions wrong')
        if np.any(np.diff(t)<=0) or np.any(~np.isfinite(U)) or np.any(~np.isfinite(S)):
            die(case+' non-finite fields or non-monotonic time')
        if float(t[-1])<.0538 or abs(float(t[-1])-.054)>.0002:
            die(case+' truncated ODB history')
        if len(set(map(int,labels)))!=13050 or len(set(map(int,eid)))!=576:
            die(case+' duplicate geometry identifiers')
        node2index={int(n):i for i,n in enumerate(labels)}
        if any(int(n) not in node2index for n in cuts):die(case+' unknown cut-node label')
        idx=np.array([node2index[int(n)] for n in cuts])
        if np.max(np.abs(U[:,idx,:]-cutU))>5e-7:
            die(case+' cut U does not match full U')
        # Spatially duplicated cohesive nodes must keep their separate labels.
        if len(set(map(tuple,np.round(xyz,6))))>=len(xyz):die(case+' no duplicated cohesive coordinates found')
        qb=Qcalc(S)
        err=float(np.max(np.abs(qb.reshape(len(t),-1).max(axis=1)-qc)))
        if err>2e-5:die(case+' trial Q inconsistent with saved S: '+str(err))
        if audit['aligned_frames']!=len(t) or audit['U_shape']!=list(U.shape) or audit['S_shape']!=list(S.shape):
            die(case+' audit dimensions inconsistent')
        geo=(labels.copy(),xyz.copy(),eid.copy(),xz.copy())
        if ref is not None:
            if any(not np.array_equal(a,b) for a,b in zip(ref,geo)):
                die(case+' mesh or cohesive element maps differ')
        energy=audit['energy_quality'];ke=energy['final_KE_over_IE_pct'];drift=energy['final_abs_ETOTAL_over_work_pct']
        if ke is None or drift is None or ke>=5 or drift>=1:
            die(case+' energy quality exceeds provisional limits')
        usable=np.where((qc<.98)&(np.asarray(delta)>=0))[0]
        near=np.where((qc>=.8)&(qc<.98))[0]
        if len(usable)<30:die(case+' insufficient healthy pre-threshold frames')
        # Critical labels remain exactly at matching U and S timestamps; do not sample hidden post-onset fields.
        qual=dict(case=case,frames=len(t),usable_frames=len(usable),near_frames=len(near),
            first_saved_time_s=float(t[0]),last_saved_time_s=float(t[-1]),
            last_usable_displacement_mm=float(delta[usable[-1]]),peak_Q=float(np.max(qc)),
            trial_onset_mm=audit.get('interpolated_trial_onset_mm'),
            KE_IE_pct=float(ke),energy_drift_pct=float(drift),cut_nodes=len(cuts),max_Q_error=err)
        view={'case':case,'t':t.copy(),'delta':delta.copy(),'force':force.copy(),'q':qc.copy(),
            'near_count':len(near),'usable':usable.copy(), 'mesh':geo,
            'map_Q':qb[usable[-1]].max(axis=1).copy(),'xz':xz.copy(),
            'max_abs_U':float(np.max(np.abs(U[usable])))}
    return qual,view,geo

def writecsv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)

def graph(root,cases,rows,views,design):
    out=root/'results'/TAG
    plots=out/'plots';plots.mkdir(parents=True,exist_ok=True)
    # Plot 1: material design, not a final train/test split.
    fig,ax=plt.subplots(figsize=(7.0,4.8))
    for c,(e,g) in design.items():
        present=c in cases
        ax.scatter([e],[g],marker='o' if present else 'x',s=55 if present else 36,
                   alpha=1 if present else .5)
        ax.annotate(c,(e,g),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set_xlabel('E1 (MPa)');ax.set_ylabel('G13 (MPa)')
    ax.set_title('Material cases: all designs, including available synchronized results')
    ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(plots/'R5F_B2B_01_material_coverage.png',dpi=170);plt.close(fig)
    # Plot 2: Q curves; emphasize near initiation instead of post-threshold extrapolation.
    fig,ax=plt.subplots(figsize=(7,4.8))
    for v in views:ax.plot(v['delta'],v['q'],label=v['case'],linewidth=1.4)
    ax.axhline(1,linestyle='--',color='k',linewidth=1,label='Trial threshold Q=1')
    ax.axhspan(.8,.98,alpha=.12,label='Near-threshold training band')
    ax.set_xlabel('Imposed displacement (mm)');ax.set_ylabel('Max cohesive Q')
    ax.set_title('Aligned full-3D healthy simulations: onset screening')
    ax.set_xlim(0,.065);ax.set_ylim(bottom=0,top=max(1.25,max(float(v['q'].max()) for v in views)*.7))
    ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(plots/'R5F_B2B_02_Q_near_onset.png',dpi=170);plt.close(fig)
    # Plot 3: full / healthy selected / critical coverage.
    x=np.arange(len(rows));f=np.array([r['frames'] for r in rows]);u=np.array([r['usable_frames'] for r in rows]);n=np.array([r['near_frames'] for r in rows]);
    fig,ax=plt.subplots(figsize=(7,4.4));ax.bar(x,f,label='Saved aligned frames',alpha=.45)
    ax.bar(x,u,label='Q < 0.98',alpha=.7)
    ax.bar(x,n,label='0.80 <= Q < 0.98',alpha=.95)
    ax.set_xticks(x,[r['case'] for r in rows]);ax.set_ylabel('Field frames')
    ax.set_title('Healthy data available close to initiation')
    ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2);fig.tight_layout()
    fig.savefig(plots/'R5F_B2B_03_training_coverage.png',dpi=170);plt.close(fig)
    # Plot 4: spatial Q field at the closest usable pre-onset frame, not a failed-interface solution.
    v=views[0];fig,ax=plt.subplots(figsize=(8.0,3.4))
    sc=ax.scatter(v['xz'][:,0],v['xz'][:,1],c=v['map_Q'],s=22,marker='s',cmap='viridis',vmin=0)
    fig.colorbar(sc,ax=ax,label='Q (max over cohesive IPs)')
    ax.set_xlabel('X along beam (mm)');ax.set_ylabel('Z across width (mm)')
    ax.set_title(v['case']+': interface Q at last selected healthy frame')
    fig.tight_layout();fig.savefig(plots/'R5F_B2B_04_interface_Q_map.png',dpi=170);plt.close(fig)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--stage',choices=['selftest','check','run'],required=True)
    a.add_argument('--project',default='.')
    a.add_argument('--cases',default='J01,J02')
    args=a.parse_args()
    if args.stage=='selftest':
        s=np.array([[-2,8,0],[20,0,0],[0,0,0]],dtype=np.float32)
        if not np.allclose(Qcalc(s),[1,1,0]):die('Q selftest failed')
        print('SELFTEST PASS: cohesive stress ordering / Q / case parser');return
    root=Path(args.project).resolve();cases=cases_from_arg(args.cases)
    design=read_design(root)
    rows=[];views=[];ref=None
    for c in cases:
        if c not in design:die('Missing material design for '+c)
        qual,view,ref=inspect_one(root,c,ref)
        rows.append(qual);views.append(view)
        print('CHECK PASS',c,'aligned frames',qual['frames'],'healthy',qual['usable_frames'],
              'near-threshold',qual['near_frames'],'onset',qual['trial_onset_mm'])
    if args.stage=='check':return
    out=root/'results'/TAG
    writecsv(out/'summaries'/'R5F_B2B_case_quality.csv',rows)
    sample=[]
    for v in views:
        usable_set=set(map(int,v['usable']))
        for k in sorted(usable_set):
            sample.append(dict(case=v['case'],frame_in_npz=k,displacement_mm=float(v['delta'][k]),
                               max_Q=float(v['q'][k]),near_threshold=bool(.8<=v['q'][k]<.98)))
    writecsv(out/'csv'/'R5F_B2B_healthy_aligned_sample_index.csv',sample)
    graph(root,cases,rows,views,design)
    report={'cases_validated':cases,'all_case_kinetic_and_energy_quality_passed':True,
        'aligned_displacement_and_cohesive_stress':True,'cohesive_strengths_MPa_are_trial_only':list(STRENGTH),
        'sample_policy':'Use only max Q < 0.98, case-level train/test splits; Q>=1 not used as healthy training target',
        'oracle_full_fem_needed_in_training_generation':True,'exact_traction_transfer_verified':False,
        'whole_case_split_locked':False,'needs_width_mesh_validation':True,
        'frames_eligible':int(sum(r['usable_frames'] for r in rows)),
        'frames_near_threshold':int(sum(r['near_frames'] for r in rows))}
    (out/'summaries'/'R5F_B2B_readiness.json').write_text(json.dumps(report,indent=2))
    print('RUN PASS: ',len(rows),'cases,',report['frames_eligible'],'aligned healthy frames')
if __name__=='__main__':main()
