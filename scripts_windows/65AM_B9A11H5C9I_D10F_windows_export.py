from __future__ import print_function
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

STEP='D10D_ELASTIC_CONTACT'
ROLES=('RP_LEFT','RP_LOAD','RP_RIGHT')
JOBPREFIX='H5C9I_D10F_nx{nx}_gauge_050'
D10E='H5C9I_D10E_nx96_gauge_050'

def model_paths(root,nx):
    if nx==96:
        return (D10E,root/'H5C9I_D10F_MODELS'/(D10E+'_REFERENCE.inp'),
                root/'results'/'H5C9I_D10E'/'solver')
    job=JOBPREFIX.format(nx=nx)
    return job,root/'H5C9I_D10F_MODELS'/(job+'.inp'),root/'results'/'H5C9I_D10F'/'solver'

def parse_input(path,nx):
    if not path.is_file():raise RuntimeError('Missing input: '+str(path))
    lines=path.read_text(errors='replace').splitlines()
    nodeblocks=0;etype=None;nodes={};elems={};rps={}
    for i,line in enumerate(lines):
        s=line.strip()
        if not s or s.startswith('**'):continue
        if s.startswith('*'):
            u=s.upper()
            if u=='*NODE':
                nodeblocks+=1;etype='beam_nodes' if nodeblocks==1 else None
            elif u.startswith('*ELEMENT, TYPE=C3D8I'):etype='ply'
            elif u.startswith('*ELEMENT'):etype=None
            else:etype=None
            m=re.match(r'^\*NSET,\s*NSET=(RP_LEFT|RP_LOAD|RP_RIGHT)$',u)
            if m:
                v=lines[i+1].strip();rps[m.group(1)]=int(v.split(',')[0])
            continue
        if etype=='beam_nodes':
            p=[v.strip() for v in s.split(',')];nodes[int(p[0])]=tuple(float(v) for v in p[1:4])
        elif etype=='ply':
            p=[int(v) for v in s.split(',')];elems[p[0]]=tuple(p[1:])
    assert len(nodes)==(nx+1)*5*18,(nx,len(nodes))
    assert len(elems)==nx*4*16,(nx,len(elems))
    if set(rps)!=set(ROLES) or len(set(rps.values()))!=3:
        raise RuntimeError('RP IDs invalid')
    if '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE' not in lines:
        raise RuntimeError('Unexpected contact formulation')
    if 'RP_LOAD, 2, 2, -0.05' not in lines or '*DAMAGE' in '\n'.join(lines).upper():
        raise RuntimeError('Unexpected load or damage law')
    centers={eid:tuple(sum(nodes[n][j] for n in conn)/8.0 for j in range(3)) for eid,conn in elems.items()}
    return {'nodes':nodes,'elems':elems,'centers':centers,'rps':rps,
            'node_center': ((0*5+0)*(nx+1)+nx//2+1),'gauge_node':nx+1}

def region_for(odb,label):
    matches=[odb.rootAssembly.nodeSets[k] for k in odb.rootAssembly.nodeSets.keys()
             if 'REFERENCE_POINT' in str(k).upper() and re.search(r'(?<!\d)'+str(label)+r'\s*$',str(k))]
    if len(matches)!=1:raise RuntimeError('RP label %d matched %d assembly sets'%(label,len(matches)))
    return matches[0]

def rp_val(field,reg,label,component):
    vv=[v for v in field.getSubset(region=reg).values if v.nodeLabel==label]
    if len(vv)!=1:raise RuntimeError('Missing RP field at %d'%label)
    return float(vv[0].data[component])

def node_val(field,label,component):
    vv=[v for v in field.values if v.nodeLabel==label]
    if len(vv)!=1:raise RuntimeError('Missing beam node field %d'%label)
    return float(vv[0].data[component])

def pressures(frame,mesh):
    coords=mesh['nodes'];data={};sources={};unmatched=0
    for key in frame.fieldOutputs.keys():
        if not str(key).upper().startswith('CPRESS'):continue
        f=frame.fieldOutputs[key]
        for v in f.values:
            try:q=float(v.data)
            except (TypeError,ValueError,OverflowError):continue
            if not math.isfinite(q) or q<0 or q>=1e20:continue
            label=getattr(v,'nodeLabel',None)
            if label not in coords:
                unmatched+=1;continue
            xyz=coords[label]
            if abs(xyz[1]-0.0)<1.e-6:
                kind='left_support' if xyz[0]<12 else 'right_support'
            elif abs(xyz[1]-4.0)<1.e-6:kind='upper_load'
            else:continue
            # Multiple pair-specific CPRESS fields may refer to same node;
            # max avoids summing same pressure twice. Values are diagnostic, not integrated forces.
            if label not in data or q>data[label]['CPRESS_MPa']:
                data[label]={'node':label,'x_mm':xyz[0],'y_mm':xyz[1],
                             'z_mm':xyz[2],'roller':kind,'CPRESS_MPa':q}
                sources[label]=str(key)
    result=list(data.values())
    result.sort(key=lambda r:(r['roller'],r['x_mm'],r['z_mm']))
    return result,{'CPRESS_field_keys':[str(k) for k in frame.fieldOutputs.keys() if str(k).upper().startswith('CPRESS')],
                   'unmatched_roller_or_other_values':unmatched,
                   'matched_beam_surface_nodes':len(result),'positive_nodes':sum(r['CPRESS_MPa']>1.e-9 for r in result)}

def stress_profile(frame,mesh):
    fo=frame.fieldOutputs
    if 'S' not in fo:raise RuntimeError('No stress S output')
    edata=defaultdict(list)
    for v in fo['S'].values:
        e=v.elementLabel
        if e not in mesh['centers']:continue
        vals=tuple(float(x) for x in v.data)
        if len(vals)!=6 or not all(math.isfinite(x) for x in vals):continue
        edata[e].append(vals)
    bins=defaultdict(list)
    for eid,sets in edata.items():
        x,y,z=mesh['centers'][eid]
        if abs(y-2.0)>0.50:continue
        ply='below_interface' if y<2 else 'above_interface'
        ix=min(23,max(0,int(x)))
        avg=[sum(row[k] for row in sets)/float(len(sets)) for k in range(6)]
        bins[(ply,ix)].append(avg)
    rows=[]
    for (ply,ix),values in sorted(bins.items()):
        row={'ply_side':ply,'x_bin_start_mm':ix,'x_bin_center_mm':ix+0.5,'element_count':len(values)}
        for j,c in enumerate(('S11','S22','S33','S12','S13','S23')):
            vals=[v[j] for v in values]; ab=sorted(abs(v) for v in vals)
            row[c+'_mean_MPa']=sum(vals)/len(vals)
            row[c+'_p95_abs_MPa']=ab[max(0,int(math.ceil(.95*len(ab)))-1)]
        rows.append(row)
    if not rows:raise RuntimeError('No interface-adjacent stress samples')
    return rows,len(edata)

def save_csv(path,rows):
    if not rows:raise RuntimeError('No rows for '+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()));writer.writeheader();writer.writerows(rows)
    print('SAVED:',path)

def inspect_or_extract(root,nx,write):
    from odbAccess import openOdb
    job,inp,solver=model_paths(root,nx)
    mesh=parse_input(inp,nx)
    odbfile=solver/(job+'.odb');sta=solver/(job+'.sta')
    if not odbfile.is_file():raise RuntimeError('Missing completed ODB: '+str(odbfile))
    if not sta.is_file() or 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='replace').upper():
        raise RuntimeError('Simulation not complete: '+str(sta))
    odb=openOdb(str(odbfile),readOnly=True)
    try:
        if STEP not in odb.steps:raise RuntimeError('Missing step '+STEP)
        frames=odb.steps[STEP].frames
        regs={role:region_for(odb,mesh['rps'][role]) for role in ROLES}
        hist=[]
        for frame in frames:
            f=frame.fieldOutputs
            if 'RF' not in f or 'U' not in f:raise RuntimeError('No U/RF at time %s'%frame.frameValue)
            row={'step_time':float(frame.frameValue)}
            for role in ROLES:
                row[role+'_U2_mm']=rp_val(f['U'],regs[role],mesh['rps'][role],1)
                row[role+'_RF2_N']=rp_val(f['RF'],regs[role],mesh['rps'][role],1)
            row['RF2_sum_N']=sum(row[role+'_RF2_N'] for role in ROLES)
            row['U2_center_bottom_mm']=node_val(f['U'],mesh['node_center'],1)
            row['U3_center_bottom_mm']=node_val(f['U'],mesh['node_center'],2)
            row['RF3_gauge_N']=node_val(f['RF'],mesh['gauge_node'],2)
            beam_u3=[abs(float(v.data[2])) for v in f['U'].values if v.nodeLabel in mesh['nodes']]
            if not beam_u3:raise RuntimeError('Beam U3 missing')
            row['max_abs_U3_beam_mm']=max(beam_u3)
            # Aggregate full-frame CPRESS after every recorded increment, not from a single node.
            validp=[]
            for k in f.keys():
                if not str(k).upper().startswith('CPRESS'):continue
                for v in f[k].values:
                    try:q=float(v.data)
                    except (TypeError,ValueError,OverflowError):continue
                    if math.isfinite(q) and 0<=q<1e20:validp.append(q)
            row['max_CPRESS_MPa']=max(validp) if validp else None
            hist.append(row)
        if len(hist)<2:raise RuntimeError('Insufficient frames')
        last=hist[-1]
        if abs(last['RP_LOAD_U2_mm']+0.05)>5e-4:raise RuntimeError('Incorrect U2 final')
        if abs(last['RP_LOAD_RF2_N'])<1e-3:raise RuntimeError('No load transfer')
        if abs(last['RF2_sum_N'])>max(.05,.001*abs(last['RP_LOAD_RF2_N'])):
            raise RuntimeError('Force imbalance > diagnostic threshold')
        contact,cinv=pressures(frames[-1],mesh)
        stresses,ecount=stress_profile(frames[-1],mesh)
        if cinv['positive_nodes']==0:raise RuntimeError('No beam-node CPRESS: inspect contact field/region')
        summary={'nx':nx,'job':job,'frames':len(hist),'final':last,'contact_inventory':cinv,
                 'stress_elements_with_values':ecount,
                 'scope':'Elastic-only axial sensitivity; DO NOT use stress peaks as delamination strengths',
                 'source':'Actual Abaqus ODB output'}
        print('PASS:',job,'U2=',last['RP_LOAD_U2_mm'],'RF2=',last['RP_LOAD_RF2_N'],
              'CPRESS max=',last['max_CPRESS_MPa'],'beam CPRESS nodes=',cinv['positive_nodes'],
              'force sum=',last['RF2_sum_N'])
        if write:
            r=root/'results'/'H5C9I_D10F';c=r/'csv';s=r/'summaries';s.mkdir(parents=True,exist_ok=True)
            # All exports, INCLUDING nx96 reference output, reside in D10F results.
            label='D10F_nx%d'%nx
            save_csv(c/(label+'_history.csv'),hist)
            save_csv(c/(label+'_contact_nodes.csv'),contact)
            save_csv(c/(label+'_interface_stress_bins.csv'),stresses)
            (s/(label+'_ODB_audit.json')).write_text(json.dumps(summary,indent=2))
    finally:odb.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--stage',required=True,choices=['selftest','inspect','extract'])
    p.add_argument('--models',default='96,144',help='Comma-separated: 96,144,192. 96 reads existing D10E ODB')
    a=p.parse_args();root=Path(a.root).resolve();nxs=[int(s) for s in a.models.split(',') if s.strip()]
    if any(n not in (96,144,192) for n in nxs):raise RuntimeError('Only 96/144/192 available')
    for nx in nxs:
        if a.stage=='selftest':
            job,path,_=model_paths(root,nx);mesh=parse_input(path,nx)
            print('SELFTEST PASS:',job,'beam nodes',len(mesh['nodes']),'solids',len(mesh['elems']),
                  'RPs',mesh['rps'],'gauge',mesh['gauge_node'])
        else:inspect_or_extract(root,nx,a.stage=='extract')

if __name__=='__main__':main()
