from __future__ import print_function
"""Abaqus-only ODB exporter for R5G-A one-way surrogate-driven X-Y FE subdomain.
No reference full FEM ODB is accessed: independent reference comparison happens on Mac.
"""
import argparse,csv,json,math,re
from collections import defaultdict
from pathlib import Path
TAG='H5C9I_D10P_R5G_A'
STR=(20.,8.,8.)

def need(cond,msg):
    if not cond:raise RuntimeError(msg)

def write(path,rows):
    need(len(rows)>0,'Refusing empty file '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def mesh(path):
    need(path.is_file(),'Missing generated input '+str(path))
    co={}; coh=set();mode=''
    for s in path.read_text(errors='replace').splitlines():
        st=s.strip()
        if st.startswith('*'):
            mode='N' if st.upper()=='*NODE' else 'C' if st.upper()=='*ELEMENT, TYPE=COH3D8' else ''
            continue
        if not st or st.startswith('**'):continue
        p=[x.strip() for x in st.split(',')]
        if mode=='N' and len(p)>=4:co[int(p[0])]=tuple(map(float,p[1:4]))
        if mode=='C':coh.add(int(p[0]))
    need(len(coh)==132,'Wrong cohesive count')
    inside={n for n,(x,y,z) in co.items() if x>3.5+1e-7 and x<9.-1e-7 and y>=-1e-7 and y<3.-1e-7}
    cut={n for n,(x,y,z) in co.items() if (abs(x-3.5)<1e-7 or abs(x-9.)<1e-7 or abs(y-3.)<1e-7)
         and x>=3.5-1e-7 and x<=9+1e-7 and y>=-1e-7 and y<=3.+1e-7}
    need(len(inside)==2080 and len(cut)==300,'Unexpected 3D comparison sets '+str((len(inside),len(cut))))
    return co,coh,inside,cut

def fieldU(frame):
    need('U' in frame.fieldOutputs.keys(),'U is missing')
    return {int(v.nodeLabel):tuple(map(float,v.data[:3])) for v in frame.fieldOutputs['U'].values if hasattr(v,'nodeLabel')}

def fieldRF(frame):
    if 'RF' not in frame.fieldOutputs.keys():return {}
    return {int(v.nodeLabel):tuple(map(float,v.data[:3])) for v in frame.fieldOutputs['RF'].values if hasattr(v,'nodeLabel')}

def Sfield(frame,coh):
    need('S' in frame.fieldOutputs.keys(),'Stress S is missing')
    field=frame.fieldOutputs['S']; labels=[str(x).upper() for x in field.componentLabels];vals=defaultdict(list)
    for v in field.values:
        if not hasattr(v,'elementLabel') or int(v.elementLabel) not in coh:continue
        data=[float(x) for x in v.data]
        if len(data)==3:
            # Legacy cohesive-element output (S33,S13,S23) validated in R5F-B2B
            sn,st,ss=data
        else:
            d=dict(zip(labels,data));need(all(k in d for k in ('S33','S13','S23')),'Unknown cohesive stress ordering')
            sn,st,ss=(d['S33'],d['S13'],d['S23'])
        q=(max(sn,0.)/STR[0])**2+(st/STR[1])**2+(ss/STR[2])**2
        vals[int(v.elementLabel)].append((sn,st,ss,q))
    need(set(vals)==coh,'Missing cohesive stress element field, got '+str(len(vals)))
    return {el:(sum(t[0] for t in a)/len(a),sum(t[1] for t in a)/len(a),
                sum(t[2] for t in a)/len(a),max(t[3] for t in a)) for el,a in vals.items()}

def energies(step):
    keys=['ALLIE','ALLKE','ALLSE','ALLAE','ALLWK','ETOTAL'];out={}
    for region_key in step.historyRegions.keys():
        reg=step.historyRegions[region_key]
        for k in reg.historyOutputs.keys():
            if k in keys and k not in out:
                out[k]=[(float(x),float(y)) for x,y in reg.historyOutputs[k].data]
    times=sorted(set(t for a in out.values() for t,v in a));rows=[]
    if not times:return rows
    for ti in times:
        row={'time_s':ti}
        for key,values in out.items():
            row[key+'_Nmm']=min(values,key=lambda tv:abs(tv[0]-ti))[1]
        rows.append(row)
    return rows

def run(root,case,stage):
    src=root/'results'/TAG/'summaries'/('R5G_A_'+case+'_build.json')
    need(src.exists(),'Build audit missing: '+str(src))
    manifest=json.loads(src.read_text());job=manifest['job']
    co,coh,interior,cut=mesh(root/'H5C9I_D10P_R5G_A_MODELS'/(job+'.inp'))
    odbpath=root/'results'/TAG/'solver'/(job+'.odb')
    need(odbpath.exists(),'Solver ODB missing: '+str(odbpath))
    from odbAccess import openOdb
    odb=openOdb(path=str(odbpath),readOnly=True)
    try:
        steps=list(odb.steps.keys());need(steps,'No simulation step')
        step=odb.steps[steps[-1]];need(len(step.frames)>=3,'Too few saved frames')
        nframes=len(step.frames)
        end=float(step.frames[-1].frameValue)
        print('ODB',job,'frames',len(step.frames),'last step time',end)
        for k in ('U','RF','S'):
            print('OUTPUT FIELD',k,k in step.frames[-1].fieldOutputs.keys())
        need(abs(end-manifest['end_time_s'])<3e-4,'Solver ended at wrong time')
        if stage=='inspect':
            field=fieldU(step.frames[-1]);need(set(interior|cut).issubset(field),'Missing nodal displacement field')
            stress=Sfield(step.frames[-1],coh);print('INSPECT PASS',len(stress),'cohesive elements');return
        cutrows=[];urows=[];srows=[]
        sample_indices={int(round((len(step.frames)-1)*0.5)),len(step.frames)-1}
        # Every saved frame for cut force / sampled boundary work integration
        for k,fr in enumerate(step.frames):
            t=float(fr.frameValue);u=fieldU(fr);rf=fieldRF(fr)
            need(set(cut).issubset(u),'Missing cut U at time '+str(t))
            for n in sorted(cut):
                x,y,z=co[n];force=rf.get(n,(0.,0.,0.))
                name='X_LEFT' if abs(x-3.5)<1e-7 else ('X_RIGHT' if abs(x-9.)<1e-7 else 'Y_UPPER')
                cutrows.append(dict(frame=k,time_s=t,node_label=n,cut=name,x_mm=x,y_mm=y,z_mm=z,
                        U1_mm=u[n][0],U2_mm=u[n][1],U3_mm=u[n][2],
                        RF1_N=force[0],RF2_N=force[1],RF3_N=force[2]))
            if k in sample_indices:
                st='half' if k!=len(step.frames)-1 else 'end'
                need(set(interior).issubset(u),'Missing interior U at sample '+st)
                for n in sorted(interior):
                    x,y,z=co[n];v=u[n]
                    urows.append(dict(stage=st,time_s=t,node_label=n,x_mm=x,y_mm=y,z_mm=z,
                                      U1_mm=v[0],U2_mm=v[1],U3_mm=v[2]))
                ss=Sfield(fr,coh)
                for el,v in sorted(ss.items()):
                    srows.append(dict(stage=st,time_s=t,element_label=el,
                                      S33_MPa=v[0],S13_MPa=v[1],S23_MPa=v[2],Q_max_ip=v[3]))
        erows=energies(step)
    finally:odb.close()
    out=root/'results'/TAG/'csv'
    write(out/('R5G_A_'+case+'_interior_U.csv'),urows)
    write(out/('R5G_A_'+case+'_cohesive_S_Q.csv'),srows)
    write(out/('R5G_A_'+case+'_cut_RF_U_history.csv'),cutrows)
    if erows:write(out/('R5G_A_'+case+'_energy.csv'),erows)
    audit={'case':case,'job':job,'scope':'ONE-WAY surrogate-driven subdomain; no FE-NO traction equilibrium',
           'interior_nodes':len(interior),'cut_nodes':len(cut),'cohesive_elements':len(coh),
           'odb_frames':nframes,'output_rows':{'U':len(urows),'S':len(srows),'cut':len(cutrows)},
           'energy_history_present':bool(erows)}
    dest=root/'results'/TAG/'summaries';dest.mkdir(parents=True,exist_ok=True)
    (dest/('R5G_A_'+case+'_export.json')).write_text(json.dumps(audit,indent=2))
    print('EXTRACT PASS',json.dumps(audit,sort_keys=True))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['selftest','inspect','extract'])
    p.add_argument('--root',default='.');p.add_argument('--case',default='K11');a=p.parse_args()
    root=Path(a.root).resolve()
    if a.stage=='selftest':
        src=root/'results'/TAG/'summaries'/('R5G_A_'+a.case+'_build.json')
        need(src.exists(),'Must build input before geometry check')
        m=json.loads(src.read_text()); co,cc,inside,cut=mesh(root/'H5C9I_D10P_R5G_A_MODELS'/(m['job']+'.inp'))
        print('GEOMETRY SELFTEST PASS',len(inside),'interior',len(cut),'cut nodes',len(cc),'cohesive')
    else:run(root,a.case,a.stage)
