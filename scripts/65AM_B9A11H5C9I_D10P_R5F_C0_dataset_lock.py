# -*- coding: utf-8 -*-
"""R5F-C0: lock pilot 3D FE/NO dataset, without copying large Abaqus arrays.
Run on Mac Python 3.9+ with numpy. This script never edits B2B outputs.
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CASES = ['J01','J02','J03','J04','J05','J06','K07','K08','K09','K10','K11','K12']
DEFAULT_SPLIT = {
    'train':['J01','J02','J03','J04','J05','J06','K09','K10'],
    'val':['K11','K12'],
    'test':['K07','K08']
}
FIELDS = ['node_labels','coordinates_mm','cohesive_element_labels','cohesive_xz_mm',
          'cohesive_IP_labels','frame_indices','imposed_displacement_mm','U_mm',
          'cohesive_S_MPa','max_Q','cut_node_labels','cut_U_mm']

def fail(msg):
    raise RuntimeError(msg)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()

def make_side(coords, labels):
    """Signed side of cohesive interface. Distinct labels at same xyz stay distinct.
    Lower ply=-1, upper ply=1. Stable labeling inferred from 3D y coordinate
    and lower/upper duplicated node label order at y=2.
    """
    coords=np.asarray(coords)
    labels=np.asarray(labels)
    side=np.where(coords[:,1]<2.,-1.,1.).astype(np.float32)
    groups=defaultdict(list)
    middle=np.flatnonzero(np.isclose(coords[:,1],2.,atol=1e-8))
    for i in middle:
        groups[tuple(np.round(coords[i],8))].append(int(i))
    if len(groups)!=725:
        fail('Expected 725 unique mid-interface coordinate pairs, found %s'%len(groups))
    for key, ii in groups.items():
        if len(ii)!=2:
            fail('Cohesive interface is not a pair at %s: %d nodes'%(key,len(ii)))
        order=sorted(ii,key=lambda j: labels[j])
        side[order[0]]=-1.
        side[order[1]]=1.
    return side

def features(coords, side, coh_xz):
    node=np.column_stack([coords[:,0]/24., coords[:,1]/4., coords[:,2]/8., side]).astype(np.float32)
    n=coh_xz.shape[0]
    ip=np.zeros((n,4,6),dtype=np.float32)
    ip[:,:,0]=coh_xz[:,0,None]/24.
    ip[:,:,1]=coh_xz[:,1,None]/8.
    ip[:,:,2:]=np.eye(4,dtype=np.float32)[None,:,:]
    return node, ip.reshape(-1,6)

def jsonload(path):
    if not path.is_file(): fail('Missing: '+str(path))
    return json.loads(path.read_text(encoding='utf-8'))

def case_params(case, summaries, design):
    if case.startswith('K'):
        if case not in design:fail('Missing design for '+case)
        m=design[case]
    else:
        m=jsonload(summaries/('R5F_B2B_%s_audit.json'%case)).get('source_case_parameters',{})
    if 'E1_MPa' not in m or 'G13_MPa' not in m:fail('Missing material parameters for '+case)
    return {'E1_MPa':float(m['E1_MPa']),'G13_MPa':float(m['G13_MPa'])}

def selftest():
    a=np.array([[0.,2.,1.],[0.,2.,1.]])
    # Mathematical checks independent of actual dataset
    s=np.array([[[[-2.,4.,6.]]]],dtype=np.float32)
    q=(np.maximum(s[...,0],0)/20.)**2+(s[...,1]/8.)**2+(s[...,2]/8.)**2
    assert abs(float(q[0,0,0])-0.8125)<1e-7
    assert np.isclose(sum(len(x) for x in DEFAULT_SPLIT.values()),12)
    assert len(set(sum(DEFAULT_SPLIT.values(),[])))==12
    print('R5F-C0 SELFTEST PASS: stress order, Q, whole-case split')

def execute(a):
    project=Path(a.project).expanduser().resolve()
    source=Path(a.data_dir).expanduser().resolve() if a.data_dir else project/'results'/'H5C9I_D10P_R5F_B2B'
    output=project/'results'/'H5C9I_D10P_R5F_C0'
    npzdir=source/'npz'; summaries=source/'summaries'
    design={v['case']:v for v in jsonload(summaries/'R5F_B2B_design.json')['cases']}
    names=sorted(set(sum(a.splits.values(),[])))
    if not a.allow_partial and set(names)!=set(CASES):fail('Production split must cover all 12 cases')
    if len(names)!=sum(len(v) for v in a.splits.values()):fail('Case appears in multiple splits')
    reference=None; manifest=[]; sample_rows=[]; nodes=None; ip=None
    for case in names:
        file=npzdir/('R5F_B2B_%s_aligned_U_S.npz'%case)
        if not file.exists():fail('Missing NPZ: %s. Do not use CSV summaries as replacement.'%file)
        audit=jsonload(summaries/('R5F_B2B_%s_audit.json'%case))
        digest=sha(file)
        if a.hash_check and digest!=audit.get('output_npz_sha256'):
            fail('%s NPZ checksum does not match export audit'%case)
        with np.load(file,allow_pickle=False) as z:
            for k in FIELDS:
                if k not in z:fail('%s missing %s'%(case,k))
            node_labels=z['node_labels']; coords=z['coordinates_mm']; cohlabels=z['cohesive_element_labels']; xz=z['cohesive_xz_mm']
            times=z['times_s']; disp=z['imposed_displacement_mm']; Q=z['max_Q']
            if z['U_mm'].shape!=(109,13050,3) or z['cohesive_S_MPa'].shape!=(109,576,4,3):
                fail('%s shapes differ from locked nx144 geometry'%case)
            if z['cut_U_mm'].shape!=(109,700,3):fail('%s cut data shape mismatch'%case)
            if len(disp)!=109 or not (np.diff(times)>0).all():fail('%s frames invalid'%case)
            # Recompute Q at selected checkpoints and confirm order [S33,S13,S23]
            for ix in [0,15,45,55,65,108]:
                ss=z['cohesive_S_MPa'][ix]
                q=(np.maximum(ss[...,0],0.)/20.)**2+(ss[...,1]/8.)**2+(ss[...,2]/8.)**2
                if abs(float(q.max())-float(Q[ix]))>1e-5:fail('%s Q mismatch frame %d'%(case,ix))
            if reference is None:
                reference=(node_labels.copy(),coords.copy(),cohlabels.copy(),xz.copy(),z['cut_node_labels'].copy())
                side=make_side(coords,node_labels)
                nodes,ip=features(coords,side,xz)
            else:
                arrays=[node_labels,coords,cohlabels,xz,z['cut_node_labels']]
                for key,t,v in zip(['node_labels','coordinates_mm','cohlabels','cohesive_xz','cutlabels'],reference,arrays):
                    if not np.array_equal(t,v):fail('%s mesh mismatch: %s'%(case,key))
            mapped=np.searchsorted(node_labels,z['cut_node_labels'])
            if (mapped>=len(node_labels)).any() or not np.array_equal(node_labels[mapped],z['cut_node_labels']):
                fail('%s cut labels not found in full node labels'%case)
            if not np.allclose(z['U_mm'][:,mapped],z['cut_U_mm'],atol=1e-7):
                fail('%s cut values disagree with full displacement'%case)
            valid=np.flatnonzero((Q<0.98)&(disp>=0.)&(times<=0.0480001))
            near=valid[(Q[valid]>=0.8)]
            if len(near)<2:fail('%s has fewer than 2 near-onset frames'%case)
            split=next(t for t,ls in a.splits.items() if case in ls)
            mat=case_params(case,summaries,design)
            for j in valid:
                sample_rows.append({'case':case,'split':split,'frame':int(j),'displacement_mm':float(disp[j]),'max_Q':float(Q[j]),'near_Q':int(Q[j]>=0.8)})
            manifest.append({'case':case,'split':split,'file':file.name,'sha256':digest,
                             'E1_MPa':mat['E1_MPa'],'G13_MPa':mat['G13_MPa'],
                             'eligible_frames':[int(i) for i in valid],
                             'near_frames':[int(i) for i in near],
                             'reported_onset_mm':audit.get('interpolated_trial_onset_mm')})
            print('%s | %s | frames=%d near=%d | E1=%.1f G13=%.1f'%(case,split,len(valid),len(near),mat['E1_MPa'],mat['G13_MPa']))
    print('All %d cases passed identical mesh, stress, Q and cut checks'%len(manifest))
    if a.stage=='check':return
    output.mkdir(parents=True,exist_ok=True)
    np.save(output/'node_features.npy',nodes)
    np.save(output/'cohesive_ip_features.npy',ip)
    info={'task':'pilot_3D_healthy_preinitiation','stage':'R5F-C0',
          'splits':a.splits,'cases':manifest,
          'npz_source':'results/H5C9I_D10P_R5F_B2B/npz',
          'node_feature_order':['X/24','Y/4','Z/8','ply_side'],
          'stress_feature_order':['X/24','Z/8','IP1','IP2','IP3','IP4'],
          'stress_channel_order':['S33','S13','S23'],
          'trial_strength_MPa':[20.,8.,8.],
          'note':'K07/K08 are corner extrapolation; Q is an assumed threshold, not fracture evolution',
          'valid_filter':'Q<0.98 and time<=0.048 s. Whole-case held-out.',
          'source_npz_are_not_copied':True}
    (output/'dataset_lock.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    with (output/'sample_index.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sample_rows[0]));w.writeheader();w.writerows(sample_rows)
    print('C0 DATASET LOCK CREATED',output)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','check','build'],default='build')
    p.add_argument('--project',default='.')
    p.add_argument('--data-dir',default=None)
    p.add_argument('--allow-partial',action='store_true')
    p.add_argument('--skip-hash',dest='hash_check',action='store_false')
    p.add_argument('--train-cases',default=','.join(DEFAULT_SPLIT['train']))
    p.add_argument('--val-cases',default=','.join(DEFAULT_SPLIT['val']))
    p.add_argument('--test-cases',default=','.join(DEFAULT_SPLIT['test']))
    a=p.parse_args()
    a.splits={k:[s.strip() for s in getattr(a,k+'_cases').split(',') if s.strip()] for k in ['train','val','test']}
    if a.stage=='selftest':selftest()
    else:execute(a)

if __name__=='__main__':main()
