from __future__ import print_function
"""D10J: observe cross-width kinematics, nodal CPRESS and external-work/internal-energy gap.
Read-only extraction from existing D10G/D10H ODBs. Uses Abaqus Python/odbAccess.
"""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path

STEP = 'D10D_ELASTIC_CONTACT'
ENERGIES = ('ALLWK','ALLIE','ALLSE','ALLAE','ALLCD','ALLVD','ALLSD','ALLPD','ALLFD','ALLKE','ALLCCDW','ALLCCE','ALLCCSD','ETOTAL')
ZS = (0.0, 2.0, 4.0, 6.0, 8.0)
ROLES = ('left','load','right')


def model_paths(root, nx):
    if nx not in (96,144,192):
        raise RuntimeError('Only nx=96,144,192 supported')
    tag = 'H5C9I_D10H' if nx == 192 else 'H5C9I_D10G'
    job = '%s_nx%d_analytic_050' % (tag,nx)
    return (root/(tag+'_MODELS')/(job+'.inp'), root/'results'/tag/'solver'/(job+'.odb'),job)


def parse_input(inp, nx):
    if not inp.is_file():
        raise RuntimeError('Missing model: '+str(inp))
    nodes = {}
    rps = {}
    in_beam = False
    beam_done = False
    lines = inp.read_text(errors='replace').splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or s.startswith('**'):
            continue
        if s.startswith('*'):
            if s.upper() == '*NODE' and not beam_done:
                in_beam = True
                continue
            if in_beam:
                beam_done = True
            in_beam = False
            cap = s.upper().replace(' ','')
            for role in ROLES:
                if cap == '*NSET,NSET=RP_'+role.upper():
                    jj = i+1
                    while jj < len(lines) and (not lines[jj].strip() or lines[jj].lstrip().startswith('**')):
                        jj+=1
                    rps[role] = int(lines[jj].split(',')[0])
            continue
        if in_beam:
            a=[x.strip() for x in s.split(',')]
            if len(a)!=4:raise RuntimeError('Bad NODE '+s)
            nodes[int(a[0])] = tuple(float(v) for v in a[1:])
    if len(nodes)!=(nx+1)*90:
        raise RuntimeError('Unexpected beam node count: %d expected %d'%(len(nodes),(nx+1)*90))
    if set(rps)!=set(ROLES):raise RuntimeError('Invalid roller reference points '+str(rps))
    upper='\n'.join(lines).upper()
    if '*DAMAGE' in upper or 'TYPE=CYLINDER' not in upper or 'RP_LOAD, 2, 2, -0.05' not in upper:
        raise RuntimeError('Source is not the elastic analytical-roller baseline')
    lut={}
    for nid,(x,y,z) in nodes.items():
        key=(round(x,6),round(y,6),round(z,6))
        if key not in lut:lut[key]=nid
    req={}
    for place,x,y in (('top',12.,4.),('bottom',12.,0.),('left_support',4.,0.),('right_support',20.,0.)):
        for z in ZS:
            key=(round(x,6),round(y,6),round(z,6))
            if key not in lut:raise RuntimeError('Missing beam node at '+str(key))
            req[(place,int(z))]=lut[key]
    return nodes,rps,req


def energy_region(step):
    candidates=[]
    for name in step.historyRegions.keys():
        region=step.historyRegions[name]
        score=len(set(region.historyOutputs.keys()).intersection(ENERGIES))
        if score:candidates.append((score,str(name),region))
    if not candidates:return None,None
    candidates.sort(key=lambda p:p[0],reverse=True)
    return candidates[0][1],candidates[0][2]


def energy_at(region,name,t):
    if region is None or name not in region.historyOutputs.keys():return ''
    samples=region.historyOutputs[name].data
    if not samples:return ''
    times=[float(v[0]) for v in samples]
    pos=bisect.bisect_left(times,t)
    choices=[j for j in (pos-1,pos) if 0<=j<len(times)]
    if not choices:return ''
    j=min(choices,key=lambda k:abs(times[k]-t))
    if abs(times[j]-t)>2e-4:return ''
    return float(samples[j][1])


def contact_by_width(frame,nodes):
    ps={role:{} for role in ROLES}
    found=[]
    for name in frame.fieldOutputs.keys():
        k=str(name).upper()
        if not k.startswith('CPRESS'):continue
        found.append(str(name))
        role=None
        for r in ROLES:
            if 'SURF_'+r.upper() in k:role=r
        if role is None:continue
        for v in frame.fieldOutputs[name].values:
            nid=getattr(v,'nodeLabel',None)
            if nid not in nodes:continue
            try:p=float(v.data)
            except (TypeError,ValueError,OverflowError):continue
            if not math.isfinite(p) or p<0 or p>1e15:continue
            if p>ps[role].get(nid,0.0):ps[role][nid]=p
    out={}
    for role in ROLES:
        p=ps[role]
        out[role+'_contact_nodes']=sum(1 for v in p.values() if v>0)
        out[role+'_max_CPRESS_MPa']=max(p.values()) if p else 0.0
        for z in ZS:
            values=[v for nid,v in p.items() if abs(nodes[nid][2]-z)<1e-6]
            out[role+'_peak_p_z%d_MPa'%int(z)]=max(values) if values else 0.0
            out[role+'_active_n_z%d'%int(z)]=sum(1 for v in values if v>0)
    return out,found


def export(root,nx,stage):
    inp,odbfile,job=model_paths(root,nx)
    nodes,rps,req=parse_input(inp,nx)
    if stage=='selftest':
        print('SELFTEST PASS',job,'beam nodes',len(nodes),'sampling points',len(req),'ODB exists',odbfile.is_file())
        return
    if not odbfile.is_file():raise RuntimeError('Missing ODB '+str(odbfile))
    from odbAccess import openOdb
    odb=openOdb(path=str(odbfile),readOnly=True)
    try:
        if STEP not in odb.steps.keys():raise RuntimeError('Missing step '+STEP)
        step=odb.steps[STEP]
        frames=step.frames
        ername,eregion=energy_region(step)
        if not frames:raise RuntimeError('No ODB frames')
        final=frames[-1]
        if stage=='inspect':
            print('INSPECT',job,'frames',len(frames),'last time',final.frameValue)
            print('FIELDS',[str(k) for k in final.fieldOutputs.keys() if str(k).upper().startswith('CPRESS')])
            print('ENERGY REGION',ername,'OUTPUTS',list(eregion.historyOutputs.keys()) if eregion else [])
            return
        if abs(float(final.frameValue)-1.0)>1e-5:raise RuntimeError('Incomplete ODB '+job)
        rows=[]
        for frame in frames:
            tm=float(frame.frameValue)
            fields=frame.fieldOutputs
            if 'U' not in fields.keys() or 'RF' not in fields.keys():raise RuntimeError('U/RF absent')
            selected=set(req.values())
            selected.add(rps['load'])
            uv={v.nodeLabel:tuple(float(x) for x in v.data) for v in fields['U'].values if v.nodeLabel in selected}
            rf={v.nodeLabel:tuple(float(x) for x in v.data) for v in fields['RF'].values if v.nodeLabel in rps.values()}
            if any(n not in uv for n in selected) or any(n not in rf for n in rps.values()):
                raise RuntimeError('Missing sampled U/RF nodes at t=%s'%str(tm))
            row={'step_time':tm,'U2_load_mm':uv[rps['load']][1],
                 'RF2_load_N':rf[rps['load']][1],
                 'RF2_left_N':rf[rps['left']][1],
                 'RF2_right_N':rf[rps['right']][1],
                 'force_balance_N':sum(rf[n][1] for n in rps.values())}
            for (place,z),nid in req.items():
                for component in (2,3):
                    row['U%d_%s_z%d_mm'%(component,place,z)]=uv[nid][component-1]
            edge0=row['U3_top_z0_mm'];edge8=row['U3_top_z8_mm']
            even=(edge0+edge8)*0.5
            odd=(edge8-edge0)*0.5
            row['top_U3_width_odd_mm']=odd
            row['top_U3_width_even_mm']=even
            row['top_U3_even_over_edge_max']=abs(even)/max(abs(edge0),abs(edge8),1e-12)
            row['top_U2_edge_difference_mm']=row['U2_top_z8_mm']-row['U2_top_z0_mm']
            p,_=contact_by_width(frame,nodes)
            row.update(p)
            for e in ENERGIES:row[e]=energy_at(eregion,e,tm)
            w=row.get('ALLWK',''); ie=row.get('ALLIE','')
            row['work_minus_internal_Nmm']=(w-ie) if w!='' and ie!='' else ''
            row['work_internal_gap_pct']=(100.*(w-ie)/abs(w)) if w!='' and ie!='' and abs(w)>1e-12 else ''
            if rows:
                row['delta_force_magnitude_N']=abs(row['RF2_load_N'])-abs(rows[-1]['RF2_load_N'])
                row['delta_internal_energy_Nmm']=ie-rows[-1]['ALLIE'] if ie!='' and rows[-1]['ALLIE']!='' else ''
            else:
                row['delta_force_magnitude_N']=''
                row['delta_internal_energy_Nmm']=''
            rows.append(row)
        dest=root/'results'/'H5C9I_D10J'
        csvpath=dest/'csv'/('D10J_nx%d_width_energy.csv'%nx)
        csvpath.parent.mkdir(parents=True,exist_ok=True)
        with csvpath.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
            writer.writeheader();writer.writerows(rows)
        drop=[r for r in rows if isinstance(r['delta_force_magnitude_N'],float) and r['delta_force_magnitude_N']< -1e-5]
        negative_ie=[r for r in rows if isinstance(r['delta_internal_energy_Nmm'],float) and r['delta_internal_energy_Nmm']< -1e-5]
        mid=[r for r in rows if .041<=abs(r['U2_load_mm'])<=.046]
        summary={'job':job,'nx':nx,'source':'Existing Abaqus ODB, no re-solve',
                 'frames':len(rows),'last_force_N':abs(rows[-1]['RF2_load_N']),
                 'last_work_Nmm':rows[-1]['ALLWK'],'last_internal_energy_Nmm':rows[-1]['ALLIE'],
                 'last_energy_gap_pct_work':rows[-1]['work_internal_gap_pct'],
                 'negative_force_increments':len(drop),'negative_internal_energy_increments':len(negative_ie),
                 'largest_force_drop_N':min([r['delta_force_magnitude_N'] for r in drop] or [0.]),
                 'largest_internal_energy_drop_Nmm':min([r['delta_internal_energy_Nmm'] for r in negative_ie] or [0.]),
                 'event_max_abs_even_component_mm':max([abs(r['top_U3_width_even_mm']) for r in mid] or [0.]),
                 'event_max_abs_odd_component_mm':max([abs(r['top_U3_width_odd_mm']) for r in mid] or [0.]),
                 'energy_region':ername,
                 'note':'Odd edge U3 reflects symmetric width dilation; even edge U3 may reflect lateral sway. These are indicators, not proof of buckling. Nodal CPRESS is not force.'}
        s=dest/'summaries'/('D10J_nx%d_ODB_audit.json'%nx)
        s.parent.mkdir(parents=True,exist_ok=True)
        s.write_text(json.dumps(summary,indent=2))
        print('EXTRACT PASS',job,'force',round(summary['last_force_N'],4),'gap %',round(summary['last_energy_gap_pct_work'],4),
              'force drops',len(drop),'internal energy drops',len(negative_ie))
    finally:
        odb.close()


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--root',default='.')
    a.add_argument('--stage',choices=['selftest','inspect','extract'],required=True)
    a.add_argument('--models',default='96,144,192')
    v=a.parse_args()
    nxs=[int(x.strip()) for x in v.models.split(',') if x.strip()]
    if not nxs or any(n not in (96,144,192) for n in nxs):raise RuntimeError('Use --models 96,144,192')
    for nx in nxs:export(Path(v.root).resolve(),nx,v.stage)

if __name__=='__main__':main()
