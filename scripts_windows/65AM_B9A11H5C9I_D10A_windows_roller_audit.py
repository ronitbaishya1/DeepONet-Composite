#!/usr/bin/env python3
"""D10A: non-destructive 3Point.inp roller/contact audit and optional ODB export.
All outputs -> ODBS/results/H5C9I_D10A. Requires Abaqus Python only for ODB stages.
"""
from __future__ import print_function
import argparse, collections, csv, hashlib, json, os, re, sys
from pathlib import Path

STEP='H5C9I_D10A'
KEY_RX=re.compile(r'^\s*\*([^*][^,\r\n]*)(.*)')

def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf-8')

def parse_opts(rest):
    parts=[x.strip() for x in rest.split(',') if x.strip()]
    d={}
    for p in parts:
        if '=' in p:
            k,v=p.split('=',1);d[k.strip().upper().replace(' ','')]=v.strip()
        else:d[p.upper().replace(' ','')]=True
    return d

def expand_includes(path,seen=None):
    path=Path(path).resolve();seen=set() if seen is None else seen
    if path in seen:raise RuntimeError('Recursive *INCLUDE: '+str(path))
    if not path.is_file():raise FileNotFoundError('Input or included file not found: '+str(path))
    seen.add(path)
    content=path.read_text(encoding='utf-8-sig',errors='replace')
    lines=[];files=[{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}]
    for raw in content.splitlines():
        m=KEY_RX.match(raw)
        if m and m.group(1).strip().upper()=='INCLUDE':
            opt=parse_opts(m.group(2));loc=opt.get('INPUT') or opt.get('FILE')
            if not loc:raise RuntimeError('Unsupported *INCLUDE without INPUT: '+raw)
            extra,ff=expand_includes(path.parent/loc.strip('"\''),seen)
            lines+=extra;files+=ff
        else:lines.append(raw)
    seen.remove(path)
    return lines,files

def blocks_from(lines):
    blocks=[];b=None
    for i,line in enumerate(lines,1):
        m=KEY_RX.match(line)
        if m:
            if b is not None:blocks.append(b)
            b={'name':m.group(1).strip().upper(),'options':parse_opts(m.group(2)),
               'header':line.strip(),'line':i,'data':[]}
        elif b is not None and line.strip() and not line.lstrip().startswith('**'):
            b['data'].append(line.strip())
    if b is not None:blocks.append(b)
    return blocks

def scan(path):
    lines,files=expand_includes(path)
    blocks=blocks_from(lines)
    types=collections.Counter(b['name'] for b in blocks)
    selected=['MATERIAL','SURFACE','RIGID BODY','CONTACT PAIR','CONTACT','SURFACE INTERACTION',
              'CONTACT PROPERTY ASSIGNMENT','BOUNDARY','CLOAD','DLOAD','STEP','STATIC','DYNAMIC',
              'NODE','ELEMENT','NSET','ELSET','AMPLITUDE','ASSEMBLY','INSTANCE','END INSTANCE']
    summary=[]
    for b in blocks:
        if b['name'] in selected:
            summary.append({'kind':b['name'],'line':b['line'],'name':b['options'].get('NAME') or b['options'].get('NSET') or b['options'].get('ELSET') or '',
             'type':str(b['options'].get('TYPE') or ''),'ref_node':str(b['options'].get('REFNODE') or ''),
             'header':b['header'],'data_lines':len(b['data'])})
    rollers=[]
    for b in blocks:
        if b['name']=='RIGID BODY':
            rollers.append({'kind':'rigid_body','header':b['header'],'options':b['options']})
        if b['name']=='SURFACE' and b['options'].get('TYPE','').upper() in ['CYLINDER','REVOLUTION']:
            rollers.append({'kind':'analytic_surface','header':b['header'],'options':b['options'],
                            'first_data_rows':b['data'][:12]})
    material=[];current=None
    for b in blocks:
        if b['name']=='MATERIAL':
            current={'name':b['options'].get('NAME','UNKNOWN'),'elastic_type':None,'elastic_values':[]}
            material.append(current)
        elif b['name']=='ELASTIC' and current is not None:
            current['elastic_type']=b['options'].get('TYPE','ISOTROPIC')
            for row in b['data'][:3]:
                for token in row.split(','):
                    try:current['elastic_values'].append(float(token.strip()))
                    except ValueError:pass
    contact_num=sum(types.get(x,0) for x in ['CONTACT','CONTACT PAIR','CONTACT PROPERTY ASSIGNMENT'])
    # Input-file nodes may be part-local coordinates; not a reliable global roller location.
    node_ct=sum(len(b['data']) for b in blocks if b['name']=='NODE')
    source=Path(path).resolve()
    data={'stage':STEP,'source_file':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
          'included_files':files,'keyword_counts':dict(types),'node_data_rows':node_ct,
          'materials':material,'rigid_and_analytical_surfaces':rollers,
          'surfaces':[{'header':b['header'],'options':b['options'],'first_data_rows':b['data'][:4]} for b in blocks if b['name']=='SURFACE'],
          'step_names':[b['options'].get('NAME','UNNAMED') for b in blocks if b['name']=='STEP'],
          'boundary_blocks':[{'header':b['header'],'first_data_rows':b['data'][:12]} for b in blocks if b['name']=='BOUNDARY'],
          'contact_blocks':[{'header':b['header'],'first_data_rows':b['data'][:6]} for b in blocks if b['name'] in ['CONTACT','CONTACT PAIR','CONTACT PROPERTY ASSIGNMENT']],
          'candidate_roller_features':[x for x in summary if re.search(r'roll|indenter|support|load|pin|punch|cyl|rigid',x['header'],re.I)],
          'transfer_ready':False,'transfer_note':('Audit only. Input is NOT automatically grafted: donor surface coordinates, '
            'orientation, mesh/assembly transformations and BCs require verification on D9B geometry.'),
          'has_rigid_body':types.get('RIGID BODY',0)>0,'has_contact':contact_num>0,'has_analytic_cylinder':any(r['kind']=='analytic_surface' and r['options'].get('TYPE','').upper()=='CYLINDER' for r in rollers)}
    return data,summary

def write_csv(path,rows,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def list_odb(odb_path,out):
    from odbAccess import openOdb
    odb=openOdb(str(odb_path),readOnly=True)
    try:
        assembly=odb.rootAssembly
        ans={'odb':str(odb_path),'steps':[], 'assembly_node_sets':sorted(str(x) for x in assembly.nodeSets.keys()),
             'instances':{}}
        for name,instance in assembly.instances.items():
            ans['instances'][str(name)]={'node_sets':sorted(str(x) for x in instance.nodeSets.keys()),'node_count':len(instance.nodes)}
        for name,step in odb.steps.items():
            frames=step.frames
            ans['steps'].append({'name':str(name),'frames':len(frames),
                'last_field_outputs':sorted(str(x) for x in frames[-1].fieldOutputs.keys()) if frames else [],
                'history_regions':sorted(str(x) for x in step.historyRegions.keys())[:30]})
        write_json(out,ans)
        print('ODB INSPECT PASS:',str(out))
        for s in ans['steps']:print(' STEP',s['name'],'frames',s['frames'])
        print('Assembly NSET names:',', '.join(ans['assembly_node_sets'][:30]))
        for name,info in ans['instances'].items():print('Instance',name,'sets:',','.join(info['node_sets'][:30]))
    finally:odb.close()

def get_nset(odb,requested):
    hits=[];a=odb.rootAssembly
    for key,value in a.nodeSets.items():
        if str(key).lower()==requested.lower():hits.append(('ASSEMBLY',value))
    for k,inst in a.instances.items():
        for key,value in inst.nodeSets.items():
            if str(key).lower()==requested.lower():hits.append((str(k),value))
    if len(hits)!=1:raise RuntimeError('Expected one NSET named '+requested+'; found '+str(len(hits))+'. Run --stage odb-inspect for available names.')
    return hits[0]

def odb_export(odb_path,set_name,step_name,out):
    from odbAccess import openOdb
    odb=openOdb(str(odb_path),readOnly=True)
    try:
        found,region=get_nset(odb,set_name)
        if step_name:
            step=odb.steps[step_name]
            steps=[(step_name,step)]
        else:steps=list(odb.steps.items())
        rows=[]
        for sname,step in steps:
            for fi,frame in enumerate(step.frames):
                fields=frame.fieldOutputs
                if 'RF' not in fields or 'U' not in fields:continue
                rf=fields['RF'].getSubset(region=region).values
                u=fields['U'].getSubset(region=region).values
                if not rf or not u:continue
                # Mean loading-node displacement and summed vertical force.
                rows.append({'step':str(sname),'frame':fi,'time':float(frame.frameValue),
                 'deflection_mm':-sum(float(v.data[2]) for v in u)/len(u),
                 'reaction_N':-sum(float(v.data[2]) for v in rf),
                 'source_region':found,'load_set':set_name,'num_force_values':len(rf),'num_displacement_values':len(u)})
        if not rows:raise RuntimeError('No RF/U nodal data for '+set_name+'. Run ODB inspect; check outputs and step.')
        write_csv(out,rows,['step','frame','time','deflection_mm','reaction_N','source_region','load_set','num_force_values','num_displacement_values'])
        print('ODB EXPORT PASS:',out,'rows',len(rows),'region',found)
    finally:odb.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['selftest','inspect','odb-inspect','odb-export'])
    p.add_argument('--root',default='.')
    p.add_argument('--inp',default='3Point.inp')
    p.add_argument('--odb',default='3Point.odb')
    p.add_argument('--load-set')
    p.add_argument('--step')
    a=p.parse_args();root=Path(a.root).resolve();out=root/'results'/STEP
    if a.stage=='selftest':
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            fake=Path(d)/'3Point.inp';fake.write_text('*HEADING\nDummy\n*NODE\n1,0,0,0\n*MATERIAL, NAME=GlassEpoxy\n*ELASTIC, TYPE=ENGINEERING CONSTANTS\n1,1,1,0.1,0.1,0.1,1,1\n1\n*SURFACE, TYPE=CYLINDER, NAME=LOADING_ROLLER\n0,0,0,1,0,0\n0,1,0\nSTART,0,0\nLINE,1,1\n*RIGID BODY, ANALYTICAL SURFACE=LOADING_ROLLER, REF NODE=1\n*CONTACT PAIR, INTERACTION=CONTACT_PROP\nLOADING_ROLLER,TOP\n*STEP, NAME=BENDING\n*STATIC\n1,1\n*END STEP\n')
            obj,summary=scan(fake)
            assert obj['has_rigid_body'] and obj['has_contact'] and obj['has_analytic_cylinder']
            assert obj['step_names']==['BENDING'] and len(obj['materials'])==1
        print('SELFTEST PASS: source parsing and safety checks')
    elif a.stage=='inspect':
        path=root/a.inp
        if not path.is_file():raise RuntimeError('Missing original donor file: '+str(path)+'\nCopy existing 3Point.inp to ODBS root; do NOT rename it.')
        data,rows=scan(path)
        j=out/'summaries'/'D10A_donor_audit.json'
        write_json(j,data)
        write_csv(out/'csv'/'D10A_keyword_inventory.csv',rows,['kind','line','name','type','ref_node','header','data_lines'])
        print('INSPECT PASS:',j)
        print('Material names:',', '.join(m['name'] for m in data['materials']))
        print('Steps:',', '.join(data['step_names']))
        print('Rigid bodies:',len([r for r in data['rigid_and_analytical_surfaces'] if r['kind']=='rigid_body']))
        print('Analytic rollers:',len([r for r in data['rigid_and_analytical_surfaces'] if r['kind']=='analytic_surface']))
        print('Surface count:',len(data['surfaces']),'contact definitions:',len(data['contact_blocks']))
        print('NOTE: donor geometry has NOT been transferred to D9B. Inspect JSON before grafting contact.')
    elif a.stage=='odb-inspect':
        file=root/a.odb
        if not file.is_file():raise RuntimeError('ODB missing: '+str(file))
        list_odb(file,out/'summaries'/'D10A_donor_odb_inventory.json')
    else:
        if not a.load_set:raise RuntimeError('Pass --load-set with an actual loading reference-node set from odb-inspect')
        file=root/a.odb
        if not file.is_file():raise RuntimeError('ODB missing: '+str(file))
        odb_export(file,a.load_set,a.step,out/'csv'/'D10A_donor_roller_force.csv')
if __name__=='__main__':main()
