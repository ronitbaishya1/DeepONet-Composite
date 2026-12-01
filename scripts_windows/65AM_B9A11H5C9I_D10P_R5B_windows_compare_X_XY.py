from __future__ import print_function
import argparse,csv,json,math
from pathlib import Path
from collections import defaultdict

TAG='H5C9I_D10P_R5B'
REF='H5C9I_D10P_R1_nx144_CENTER_080'
JOBS={'X':'H5C9I_D10P_R5B_FE_LEFT_ORACLE_045',
      'XY':'H5C9I_D10P_R5B_FE_LEFT_XY_ORACLE_045'}
TN,TS,TT=20.,8.,8.

def die(s):raise RuntimeError(s)

def mesh(root,job):
    path=root/'H5C9I_D10P_R5B_MODELS'/(job+'.inp')
    if not path.is_file():die('Missing model '+str(path))
    rows=path.read_text(errors='replace').splitlines()
    begin=rows.index('*NODE')+1;coords={}
    for row in rows[begin:]:
        if row.startswith('*'):break
        p=[v.strip() for v in row.split(',')]
        coords[int(p[0])]=tuple(float(x) for x in p[1:4])
    coh=set();entry=False
    for row in rows:
        r=row.strip()
        if r.upper()=='*ELEMENT, TYPE=COH3D8':entry=True;continue
        if entry and r.startswith('*'):break
        if entry and r:coh.add(int(r.split(',')[0]))
    if len(coh)!=132:die('Wrong cohesive count in '+job)
    return coords,coh

def neweststep(odb):
    names=list(odb.steps.keys())
    if not names:die('No ODB steps')
    return odb.steps[names[-1]]

def nearest(step,time):
    frame=min(step.frames,key=lambda f:abs(float(f.frameValue)-time))
    if abs(float(frame.frameValue)-time)>0.00032:
        die('Reference ODB frame too far from t=%.8g'%time)
    return frame

def Ufield(frame):
    if 'U' not in frame.fieldOutputs.keys():die('Missing U field')
    return {int(v.nodeLabel):tuple(float(x) for x in v.data[:3])
           for v in frame.fieldOutputs['U'].values if hasattr(v,'nodeLabel')}

def RFfield(frame):
    if 'RF' not in frame.fieldOutputs.keys():return {}
    return {int(v.nodeLabel):tuple(float(x) for x in v.data[:3])
           for v in frame.fieldOutputs['RF'].values if hasattr(v,'nodeLabel')}

def stress_comp(v,labels):
    arr=[float(x) for x in v.data]
    if len(arr)==3:return arr[0],arr[1],arr[2]
    d={str(k).upper():x for k,x in zip(labels,arr)}
    if all(k in d for k in ('S33','S13','S23')):
        return d['S33'],d['S13'],d['S23']
    die('Unexpected cohesive S components '+str(labels))

def Sfield(frame,coh):
    if 'S' not in frame.fieldOutputs.keys():die('Missing cohesive stress S')
    fld=frame.fieldOutputs['S'];labels=fld.componentLabels
    out=defaultdict(list)
    for v in fld.values:
        if hasattr(v,'elementLabel') and int(v.elementLabel) in coh:
            sn,ss,st=stress_comp(v,labels)
            q=(max(sn,0.)/TN)**2+(ss/TS)**2+(st/TT)**2
            out[int(v.elementLabel)].append((sn,ss,st,q))
    if set(out)!=coh:die('Missing cohesive stresses: '+str(len(out))+' vs '+str(len(coh)))
    return {eid:tuple([sum(v[k] for v in vals)/len(vals) for k in range(3)]+[max(v[3] for v in vals)])
            for eid,vals in out.items()}

def write(path,rows):
    if not rows:die('No rows for '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def compare(root):
    from odbAccess import openOdb
    refpath=root/'results'/'H5C9I_D10P_R1'/'solver'/(REF+'.odb')
    if not refpath.is_file():die('Missing full ODB '+str(refpath))
    original={case:mesh(root,job) for case,job in JOBS.items()}
    xy=original['XY'][0]
    # Both models compared on IDENTICAL interior nodes (excluding the X- and Y-driven boundaries).
    common=set(n for n,(x,y,z) in xy.items() if 3.5+1e-7<x<9.0-1e-7 and y<3.0-1e-7)
    if len(common)!=2080:die('Unexpected common interior nodes '+str(len(common)))
    if not common.issubset(original['X'][0]):die('X baseline does not contain XY comparison nodes')
    xycoh=original['XY'][1]
    ref=openOdb(path=str(refpath),readOnly=True)
    output=[];stresses=[];stats=[];cut_rows=[]
    try:
        refstep=neweststep(ref)
        for case,job in JOBS.items():
            path=root/'results'/TAG/'solver'/(job+'.odb')
            if not path.is_file():die('Missing subdomain ODB '+str(path))
            odb=openOdb(path=str(path),readOnly=True)
            try:
                step=neweststep(odb)
                if len(step.frames)<3:die('Too few frames '+job)
                target=float(step.frames[-1].frameValue)
                for stage,fr in [('half',nearest(step,target*.5)),('end',step.frames[-1])]:
                    rf=nearest(refstep,float(fr.frameValue));u=Ufield(fr);ur=Ufield(rf)
                    if not all(n in u and n in ur for n in common):die('Missing common interior U')
                    diffs=[[],[],[]];magnitudes=[[],[],[]]
                    for n in sorted(common):
                        x,y,z=xy[n];a=u[n];b=ur[n]
                        row={'case':case,'stage':stage,'node_label':n,'x_mm':x,'y_mm':y,'z_mm':z,
                             'time_s':fr.frameValue,'reference_time_s':rf.frameValue}
                        for i in range(3):
                            d=a[i]-b[i];diffs[i].append(d);magnitudes[i].append(b[i])
                            row['U%d_ref_mm'%(i+1)]=b[i]
                            row['U%d_sub_mm'%(i+1)]=a[i]
                            row['err_U%d_mm'%(i+1)]=d
                        output.append(row)
                    m=original[case][0]
                    boundary={n for n,(x,y,z) in m.items() if abs(x-3.5)<1e-8 or abs(x-9.)<1e-8
                              or (case=='XY' and abs(y-3.)<1e-8)}
                    if not all(n in u and n in ur for n in boundary):die('Missing cut-boundary U')
                    errors=[max(abs(u[n][i]-ur[n][i]) for n in boundary) for i in range(3)]
                    row={'case':case,'stage':stage,'sub_time_s':fr.frameValue,
                         'reference_time_s':rf.frameValue,
                         'common_interior_nodes':len(common),'cut_nodes':len(boundary),
                         'max_boundary_U_error_mm':max(errors)}
                    for i in range(3):
                        rms=math.sqrt(sum(a*a for a in diffs[i])/len(diffs[i]))
                        denom=math.sqrt(sum(a*a for a in magnitudes[i])/len(magnitudes[i]))
                        row['U%d_RMSE_mm'%(i+1)]=rms
                        row['U%d_relative_RMSE'%(i+1)]=rms/denom if denom>1e-14 else None
                        row['U%d_max_abs_error_mm'%(i+1)]=max(abs(a) for a in diffs[i])
                    qref=Sfield(rf,xycoh);qsub=Sfield(fr,xycoh)
                    dQ=[];refQ=[]
                    for el in sorted(xycoh):
                        a=qsub[el];b=qref[el]
                        stresses.append({'case':case,'stage':stage,'element_label':el,
                                       't_normal_ref_MPa':b[0],'t_normal_sub_MPa':a[0],
                                       't_s_ref_MPa':b[1],'t_s_sub_MPa':a[1],
                                       't_t_ref_MPa':b[2],'t_t_sub_MPa':a[2],
                                       'Q_ref_max_ip':b[3],'Q_sub_max_ip':a[3]})
                        dQ.append(a[3]-b[3]);refQ.append(b[3])
                    row['Q_ref_max']=max(refQ);row['Q_sub_max']=max(qsub[e][3] for e in xycoh)
                    row['Q_RMSE']=math.sqrt(sum(t*t for t in dQ)/len(dQ))
                    row['Q_relative_RMSE']=row['Q_RMSE']/max(1e-12,math.sqrt(sum(t*t for t in refQ)/len(refQ)))
                    row['Q_hotspot_abs_error']=abs(row['Q_sub_max']-row['Q_ref_max'])
                    stats.append(row)
                    reactions=RFfield(fr)
                    # Avoid double-counting corners by assigning X-cut first, Y-cut second.
                    cuts={1:set(n for n,(x,y,z) in m.items() if abs(x-3.5)<1e-8),
                          2:set(n for n,(x,y,z) in m.items() if abs(x-9.)<1e-8)}
                    if case=='XY':cuts[3]=set(n for n,(x,y,z) in m.items()
                                             if abs(y-3.)<1e-8)-cuts[1]-cuts[2]
                    for cid,cs in cuts.items():
                        for i in range(3):
                            cut_rows.append({'case':case,'stage':stage,'cut_id':cid,'direction':i+1,
                                            'nodes':len(cs),'total_subdomain_cut_RF_N':sum(reactions.get(n,(0.,0.,0.))[i] for n in cs),
                                            'note':'Subdomain prescribed-node reactions, not original full-domain interface traction'})
                    print('CHECK',case,stage,'U2 relative RMSE',row['U2_relative_RMSE'],
                          'Q hotspot abs error',row['Q_hotspot_abs_error'])
            finally:odb.close()
    finally:ref.close()
    dest=root/'results'/TAG
    write(dest/'csv'/'R5B_X_XY_common_interior_displacement.csv',output)
    write(dest/'csv'/'R5B_X_XY_cohesive_stress_Q.csv',stresses)
    write(dest/'csv'/'R5B_X_XY_cut_reactions.csv',cut_rows)
    audit={'type':'oracle-driven subdomain comparison, NOT FE-NO coupling',
           'cases':JOBS,'common_interior_nodes':len(common),
           'cohesive_elements_compared':len(xycoh),
           'trial_normal_strength_MPa':TN,'trial_shear_strengths_MPa':[TS,TT],
           'statistics':stats,'no_computational_speedup_claim':True,
           'caveat':'Cut reaction RF cannot be treated as full-domain interface traction. Verify contact and energy separately.'}
    dest.joinpath('summaries').mkdir(parents=True,exist_ok=True)
    (dest/'summaries'/'R5B_X_XY_verification.json').write_text(json.dumps(audit,indent=2))
    print('EXTRACTION PASS',str(dest))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('selftest','inspect','extract'))
    p.add_argument('--root',default='.')
    a=p.parse_args();root=Path(a.root).resolve()
    count={case:(len(mesh(root,job)[0]),len(mesh(root,job)[1])) for case,job in JOBS.items()}
    if count!={'X':(3060,132),'XY':(2380,132)}:die('Unexpected input-model topology '+str(count))
    if a.stage=='selftest':
        print('R5B revised comparator SELFTEST PASS',count);return
    if a.stage=='inspect':
        from odbAccess import openOdb
        jobs=[root/'results'/'H5C9I_D10P_R1'/'solver'/(REF+'.odb')]
        jobs +=[root/'results'/TAG/'solver'/(job+'.odb') for job in JOBS.values()]
        for path in jobs:
            if not path.is_file():die('Missing ODB '+str(path))
            o=openOdb(path=str(path),readOnly=True)
            try:print('ODB',path.name,'frames',len(neweststep(o).frames),
                      'last_time',neweststep(o).frames[-1].frameValue)
            finally:o.close()
    else:compare(root)
if __name__=='__main__':main()
