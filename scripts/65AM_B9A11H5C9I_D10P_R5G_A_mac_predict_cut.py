#!/usr/bin/env python3
"""R5G-A: fit healthy-only material-affine surrogate to training cut displacements.
NO target cut U is read while preparing the Abaqus handoff. Evaluation is separate.
Run locally on Mac with numpy. This is ONE-WAY coupling, NOT traction equilibrium.
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np

TAG='H5C9I_D10P_R5G_A'
TRAIN=['J01','J02','J03','J04','J05','J06','K09','K10']
VAL=['K11','K12']; TEST=['K07','K08']


def need(test,msg):
    if not test: raise RuntimeError(msg)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for z in iter(lambda:f.read(2**20),b''):h.update(z)
    return h.hexdigest()

def features(r):
    return np.array([1.,(float(r['E1_MPa'])-22620.)/1131.,(float(r['G13_MPa'])-3100.)/155.],float)

def geometry(labels,xyz):
    labels=np.asarray(labels,dtype=np.int64); xyz=np.asarray(xyz,dtype=float)
    ok=(xyz[:,0]>=3.5-1e-7)&(xyz[:,0]<=9+1e-7)&(xyz[:,1]<=3.+1e-7)
    left=ok&(abs(xyz[:,0]-3.5)<1e-7)
    right=ok&(abs(xyz[:,0]-9.)<1e-7)
    top=ok&(abs(xyz[:,1]-3.)<1e-7)
    mask=left|right|top
    ids=np.flatnonzero(mask); ids=ids[np.argsort(labels[ids])]
    need(len(ids)==300,'Unexpected boundary node count, expected 300')
    need((left[ids]).sum()==70 and (right[ids]).sum()==70 and (top[ids]).sum()==170,'Wrong cut face layout')
    need(np.unique(labels[ids]).size==300,'Duplicate boundary labels')
    return ids

def load_lock(root):
    path=root/'results'/'H5C9I_D10P_R5F_C0'/'dataset_lock.json'
    need(path.exists(),'Missing C0 dataset lock: '+str(path))
    lock=json.loads(path.read_text())
    need(lock['splits']=={'train':TRAIN,'val':VAL,'test':TEST},'Unexpected case split: stop to prevent leakage')
    return lock, {rec['case']:rec for rec in lock['cases']},path

def training_case(root,rec,idx,reference):
    path=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/rec['file']
    need(path.exists(),'Missing source NPZ '+str(path))
    if rec.get('sha256'):need(sha(path)==rec['sha256'],'C0 NPZ checksum changed: '+rec['case'])
    with np.load(path,allow_pickle=False) as z:
        need(np.array_equal(z['node_labels'],reference[0]),'Node label mismatch: '+rec['case'])
        need(np.array_equal(z['coordinates_mm'],reference[1]),'Geometry mismatch: '+rec['case'])
        times=z['times_s'].astype(float); d=z['imposed_displacement_mm'].astype(float)
        q=z['max_Q'].astype(float)
        # Read ONLY the training-case cut displacement channels; no held-out reference U.
        u=z['U_mm'][:,idx,:].astype(np.float32)
    eligible=np.flatnonzero((q<0.98)&(times<=0.0480001)&(d>=0.))
    eligible=[int(k) for k in eligible if not k or d[k]>d[k-1]+1e-10]
    eligible=np.asarray(eligible,dtype=int)
    need(len(eligible)>=45,'Too few eligible healthy frames: '+rec['case'])
    x=d[eligible]; y=u[eligible]
    need(np.all(np.diff(x)>0),'Non-monotonic fit displacement: '+rec['case'])
    return dict(case=rec['case'],x=x,y=y,max_delta=float(x[-1]),hash=sha(path))

def interp(case,delta):
    x,y=case['x'],case['y']
    need(delta>=x[0]-1e-9 and delta<=x[-1]+1e-9,
         'Requested displacement %.7g outside healthy fit coverage in %s ending %.7g'%(delta,case['case'],x[-1]))
    i=np.searchsorted(x,delta,'left')
    if i==0:return y[0].astype(float)
    if i>=len(x):return y[-1].astype(float)
    a=(delta-x[i-1])/(x[i]-x[i-1]);return (1-a)*y[i-1]+a*y[i]

def selftest():
    xyz=np.array([[3.5,1.,0.],[9.,1.,0.],[5.,3.,1.],[2.,1.,0.]])
    assert np.allclose(features({'E1_MPa':22620.,'G13_MPa':3100.}),[1,0,0])
    tr={'case':'T','x':np.array([0.,1.]),'y':np.array([[[0.,0.,0.]],[[2.,3.,4.]]]),'max_delta':1.}
    assert np.allclose(interp(tr,0.5),[[1,1.5,2]])
    assert len(TRAIN)==8 and len(set(TRAIN+VAL+TEST))==12
    print('R5G-A Mac predictor SELFTEST PASS')

def run(root,a):
    lock,rec,lockpath=load_lock(root)
    need(a.case in VAL+TEST,'Only locked held-out cases may be used in R5G-A')
    refpath=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/rec[TRAIN[0]]['file']
    with np.load(refpath,allow_pickle=False) as z:
        labels=z['node_labels'].copy();xyz=z['coordinates_mm'].copy()
    ids=geometry(labels,xyz); cutlabels=labels[ids];cutxyz=xyz[ids]
    reference=(labels,xyz)
    training=[training_case(root,rec[name],ids,reference) for name in TRAIN]
    X=np.stack([features(rec[name]) for name in TRAIN]); r=features(rec[a.case])
    ridge=np.diag([0.,a.ridge,a.ridge]);w=r@np.linalg.solve(X.T@X+ridge,X.T)
    need(np.isfinite(w).all(),'Non-finite material interpolation weights')
    # Explicitly read ONLY the target's *known load schedule*, not its displacement/stress/Q.
    target_path=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/rec[a.case]['file']
    need(target_path.exists(),'Missing target known-load record '+str(target_path))
    with np.load(target_path,allow_pickle=False) as z:
        t=z['times_s'].astype(float); disp=z['imposed_displacement_mm'].astype(float)
    frames=np.flatnonzero((disp<=a.max_displacement+1e-10)&(t<=.048))
    # Ramp and first 52 frames only; omit zero/hold plateau beyond 0.045 mm.
    frames=frames[(frames<=a.max_frame)]
    need(len(frames)>=40 and frames[0]==0 and np.array_equal(frames,np.arange(len(frames))),
         'Unexpected applied-load frame schedule')
    need(np.diff(t[frames]).min()>0 and np.all(np.diff(disp[frames])>=-1e-8), 'Nonmonotone load schedule')
    need(float(disp[frames[-1]])>0.04,'Cutoff too early to compare R5B')
    need(float(disp[frames[-1]])<=min(s['max_delta'] for s in training)+1e-8,
         'Requested boundary loads require extrapolation beyond healthy training data')
    out=root/'results'/TAG/'handoff';out.mkdir(parents=True,exist_ok=True)
    prefix='R5G_A_'+a.case+'_XY_AFFINE'
    csvpath=out/(prefix+'_U.csv'); rows=0;maxabs=0.
    with csvpath.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['frame','time_s','imposed_displacement_mm','node_label','x_mm','y_mm','z_mm','U1_mm','U2_mm','U3_mm'])
        for k in frames:
            delta=float(disp[k]); pred=np.zeros((300,3),dtype=np.float64)
            for weight,c in zip(w,training):pred+=float(weight)*interp(c,delta)
            need(np.isfinite(pred).all(),'NaNs in predicted boundary field')
            maxabs=max(maxabs,float(np.max(np.abs(pred))))
            for j,nid in enumerate(cutlabels):
                writer.writerow([int(k),'%.12g'%t[k],'%.12g'%delta,int(nid),
                                 *['%.12g'%v for v in cutxyz[j]],*['%.12g'%v for v in pred[j]]])
                rows+=1
    need(rows==300*len(frames),'Incomplete handoff')
    meta={'stage':'R5G-A first ONE-WAY non-oracle FE-surrogate test','case':a.case,
          'selected_model':'healthy-only material-affine surrogate','target_input_E1_MPa':rec[a.case]['E1_MPa'],
          'target_input_G13_MPa':rec[a.case]['G13_MPa'],
          'target_input_only':['material E1,G13','known applied displacement/time schedule'],
          'target_full_field_U_used_to_build':False,'target_cohesive_stresses_used_to_build':False,
          'train_cases':TRAIN,'train_npz_sha256':{c['case']:c['hash'] for c in training},
          'C0_lock_sha256':sha(lockpath),'ridge':a.ridge,'weights':dict(zip(TRAIN,map(float,w))),
          'output_csv':csvpath.name,'output_sha256':sha(csvpath),'frames':len(frames),
          'cut_nodes':300,'amplitude_curves':900,'last_time_s':float(t[frames[-1]]),
          'last_known_imposed_displacement_mm':float(disp[frames[-1]]),'max_predicted_U_abs_mm':maxabs,
          'all_training_case_max_healthy_delta_mm':{c['case']:c['max_delta'] for c in training},
          'caveat':'Not two-way force balanced or a graph-adaptive FE-NO solver.'}
    (out/(prefix+'_manifest.json')).write_text(json.dumps(meta,indent=2))
    print('BUILT non-oracle one-way handoff:',csvpath,'rows',rows,'end imposed',meta['last_known_imposed_displacement_mm'])
    print('TRANSFER ONLY handoff CSV+JSON to Windows. No target full-field values included.')

def audit(root,a):
    lock,rec,_=load_lock(root);need(a.case in VAL+TEST,'Locked held-out case required')
    pref='R5G_A_'+a.case+'_XY_AFFINE';src=root/'results'/TAG/'handoff'/(pref+'_U.csv')
    need(src.exists(),'First build the surrogate cut handoff')
    reference=root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/rec[a.case]['file']
    with np.load(reference,allow_pickle=False) as z:
        lab=z['node_labels'];xyz=z['coordinates_mm'];ind=geometry(lab,xyz)
        u=z['U_mm'][:,ind,:]
    errors=[]
    with src.open() as f:
        for row in csv.DictReader(f):
            k=int(row['frame']);nid=int(row['node_label'])
            # For this optional audit only, compare held-out full-FEM reference cut U.
            j=np.searchsorted(lab[ind],nid);need(j<len(ind) and lab[ind][j]==nid,'Cut label mismatch')
            p=np.array([float(row[x]) for x in ('U1_mm','U2_mm','U3_mm')]);errors.extend((p-u[k,j]).tolist())
    e=np.asarray(errors);print('OPTIONAL POST-HANDOFF boundary reference check: RMS U error',float(np.sqrt(np.mean(e*e))),
            'max',float(np.max(abs(e))),'; NOT USED to build any Abaqus boundary amplitude.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('selftest','check','build','audit-reference'),required=True)
    p.add_argument('--project',default='.')
    p.add_argument('--case',default='K11',choices=VAL+TEST)
    p.add_argument('--max-displacement',type=float,default=.045)
    p.add_argument('--max-frame',type=int,default=51)
    p.add_argument('--ridge',type=float,default=1.e-6)
    a=p.parse_args()
    if a.stage=='selftest':selftest()
    else:
        root=Path(a.project).expanduser().resolve()
        if a.stage=='check':
            lock,r,_=load_lock(root);print('LOCK PASS, selected case',a.case,'training fit cases',len(TRAIN))
            for name in TRAIN:
                need((root/'results'/'H5C9I_D10P_R5F_B2B'/'npz'/r[name]['file']).is_file(), 'Missing '+name)
            print('FILE CHECK PASS')
        elif a.stage=='build':run(root,a)
        else:audit(root,a)
