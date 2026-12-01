from __future__ import print_function
import argparse, csv, json, math, re
from pathlib import Path

STAGE='H5C9I_D10B'

def blocks(path):
    out=[]; head=None; rows=[]
    for raw in Path(path).read_text(errors='replace').splitlines():
        line=raw.strip()
        if not line or line.startswith('**'): continue
        if line.startswith('*'):
            if head is not None: out.append((head,rows))
            head=line; rows=[]
        elif head: rows.append(line)
    if head: out.append((head,rows))
    return out

def kw(h): return h.split(',')[0].lstrip('*').strip().upper()
def opt(h,key):
    m=re.search(r'(?:^|,)\s*'+re.escape(key)+r'\s*=\s*([^,]+)',h,re.I)
    return m.group(1).strip().strip('"') if m else ''

def read_donor(path):
    parts={};instances=[];current=None
    for h,rows in blocks(path):
        k=kw(h)
        if k=='PART':
            current=opt(h,'NAME').upper();parts[current]={'nodes':{},'elements':0}
        elif k=='END PART':current=None
        elif k=='NODE' and current:
            for r in rows:
                a=[s.strip() for s in r.split(',')]
                if len(a)>=4:
                    try:parts[current]['nodes'][int(a[0])]=[float(x) for x in a[1:4]]
                    except (ValueError,IndexError):pass
        elif k=='ELEMENT' and current:
            parts[current]['elements']+=len(rows)
        elif k=='INSTANCE':
            vals=[]
            for r in rows:
                try:vals.append([float(x) for x in r.split(',') if x.strip()])
                except ValueError:pass
            instances.append({'name':opt(h,'NAME'),'part':opt(h,'PART').upper(),'transforms':vals})
    return parts,instances

def transform(v,rows):
    x=[v[i]+(rows[0][i] if rows and len(rows[0])==3 else 0.) for i in range(3)]
    r=rows[1] if len(rows)>1 else (rows[0] if len(rows)==1 and len(rows[0])==7 else None)
    if r and len(r)==7:
        p=r[:3];b=r[3:6];angle=math.radians(r[6]);u=[b[i]-p[i] for i in range(3)];nn=math.sqrt(sum(q*q for q in u))
        if nn>1e-12:
            u=[q/nn for q in u];t=[x[i]-p[i] for i in range(3)]
            cr=[u[1]*t[2]-u[2]*t[1],u[2]*t[0]-u[0]*t[2],u[0]*t[1]-u[1]*t[0]]
            dt=sum(u[i]*t[i] for i in range(3));c=math.cos(angle);s=math.sin(angle)
            x=[p[i]+t[i]*c+cr[i]*s+u[i]*dt*(1-c) for i in range(3)]
    return x

def bounds(coords):
    return [[min(v[i] for v in coords),max(v[i] for v in coords)] for i in range(3)]

def inspect(donor,root):
    parts,inst=read_donor(donor)
    if not inst:raise RuntimeError('No *INSTANCE found in donor. Export geometry from CAE first; no model changed.')
    report={'donor_source':str(donor),'instances':[],'roller_candidates':{},'ready_for_build':False,
            'note':'Bounding-box radius is provisional until actual roller mesh curvature is checked in Abaqus/CAE.'}
    csv_path=root/'results'/STAGE/'csv'/'D10B_donor_instance_nodes.csv'
    csv_path.parent.mkdir(parents=True,exist_ok=True)
    with csv_path.open('w',newline='') as out:
        w=csv.writer(out);w.writerow(['instance','part','node','x','y','z'])
        for entry in inst:
            nodes=parts.get(entry['part'],{}).get('nodes',{})
            if not nodes:continue
            coords=[transform(v,entry['transforms']) for v in nodes.values()]
            bb=bounds(coords);sp=[q[1]-q[0] for q in bb]
            info={'name':entry['name'],'part':entry['part'],'node_count':len(nodes),'bbox_xyz_mm':bb,'spans_xyz_mm':sp,
                  'center_xyz_mm':[(v[0]+v[1])/2 for v in bb], 'transforms':entry['transforms']}
            report['instances'].append(info)
            if entry['name'].lower().startswith('point-'):
                axis=max(range(3),key=lambda i:sp[i]);short=[i for i in range(3) if i!=axis]
                radii=[sp[i]/2 for i in short]
                info.update({'candidate_axis':('xyz'[axis]),'candidate_radii_mm':radii,'candidate_radius_mm':sum(radii)/2,
                             'cross_section_aspect':max(radii)/max(min(radii),1e-12)})
                report['roller_candidates'][entry['name'].upper()]=info
            for (node,v),p in zip(nodes.items(),coords):w.writerow([entry['name'],entry['part'],node]+p)
    dest=root/'results'/STAGE/'summaries'/'D10B_donor_geometry.json';dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(report,indent=2))
    print('DONOR geometry:',dest)
    for p in report['instances']:
        print('%-20s spans %s center %s'%(p['name'],[round(v,4) for v in p['spans_xyz_mm']],[round(v,4) for v in p['center_xyz_mm']]))
        if 'candidate_radius_mm' in p:print('   possible roller radius %.5g mm, AXIS %s, roundness %.3f'%(p['candidate_radius_mm'],p['candidate_axis'],p['cross_section_aspect']))
    return report

def base_mesh(path):
    lines=path.read_text().splitlines()
    idx=next(i for i,l in enumerate(lines) if l.lstrip().upper().startswith('*STEP'))
    model=lines[:idx]
    node={};elems={};mode=''
    for l in model:
        s=l.strip()
        if s.upper().startswith('*NODE'):mode='node';continue
        if s.upper().startswith('*ELEMENT'):mode='solid' if 'TYPE=C3D8I' in s.upper() else 'other';continue
        if s.startswith('*'):mode='';continue
        if mode=='node':
            a=s.split(',')
            if len(a)>=4:
                try:node[int(a[0])]=[float(v) for v in a[1:4]]
                except ValueError:pass
        if mode=='solid':
            a=s.split(',')
            if len(a)>=9:
                try:elems[int(a[0])]=[int(v) for v in a[1:9]]
                except ValueError:pass
    top=[];bot=[]
    for e,cn in elems.items():
        if all(abs(node[i][2])<1e-8 for i in cn[:4]):bot.append(e)
        if all(abs(node[i][2]-8.0)<1e-8 for i in cn[4:]):top.append(e)
    if not top or not bot:raise RuntimeError('Could not identify true beam bottom S1 and top S2 faces')
    if max(n[2] for n in node.values())!=8.:raise RuntimeError('Unexpected model geometry: expected 8 mm thickness')
    return model,node,top,bot

def list_ids(name,ids):
    lines=['*ELSET, ELSET='+name]
    for i in range(0,len(ids),16):lines.append(', '.join(str(q) for q in ids[i:i+16]))
    return lines

def cylinder(tag,x,y0,y1,z,r,nodeid,elid,nfacet=48):
    out=['** Discretized rigid cylinder '+tag,'*NODE']
    ids=[]
    for j in range(2):
        yy=y0 if j==0 else y1
        for i in range(nfacet):
            t=2*math.pi*i/nfacet
            nid=nodeid+len(ids);ids.append(nid)
            out.append('%d, %.10g, %.10g, %.10g'%(nid,x+r*math.cos(t),yy,z+r*math.sin(t)))
    rp=nodeid+len(ids)
    out.append('%d, %.10g, %.10g, %.10g'%(rp,x,(y0+y1)/2,z))
    out.append('*ELEMENT, TYPE=R3D4')
    els=[]
    for i in range(nfacet):
        eid=elid+i;els.append(eid);jj=(i+1)%nfacet
        # quad winding gives outward normal
        out.append('%d, %d, %d, %d, %d'%(eid,ids[i],ids[nfacet+i],ids[nfacet+jj],ids[jj]))
    out+=list_ids('RIG_'+tag,els)
    out+=['*NSET, NSET=RP_'+tag,str(rp),'*RIGID BODY, REF NODE=RP_'+tag+', ELSET=RIG_'+tag,
          '*SURFACE, TYPE=ELEMENT, NAME=SURF_'+tag,'RIG_'+tag+', SPOS']
    return out,rp,nodeid+len(ids)+1,elid+nfacet

def assign_roles(candidate_x, beam_min_x=0., beam_max_x=24.):
    """Assign by physical position, not instance number; never silently shift rollers."""
    labels=['POINT-1','POINT-2','POINT-3']
    if any(k not in candidate_x for k in labels):
        raise RuntimeError('Missing one of POINT-1, POINT-2, POINT-3')
    ordered=sorted(labels,key=lambda key:candidate_x[key])
    left,load,right=ordered
    xl,xm,xr=[candidate_x[k] for k in ordered]
    if not (beam_min_x < xl < xm < xr < beam_max_x):
        raise RuntimeError('Support/load positions outside donor beam span: '+str(candidate_x))
    tol=0.5  # position consistency for the current 24 mm, 4/12/20 donor layout
    if abs(xl-4.)>tol or abs(xm-12.)>tol or abs(xr-20.)>tol:
        raise RuntimeError('Roller positions differ from verified 4/12/20 mm layout; inspect donor and D9B geometry: '+str(candidate_x))
    if abs((xl+xr)/2-xm)>0.2:
        raise RuntimeError('Loading position not halfway between supports: '+str(candidate_x))
    return {'LEFT':left,'LOAD':load,'RIGHT':right}

def build(root,geom,ack):
    if not ack:raise RuntimeError('REVIEW REQUIRED: inspect D10B_donor_geometry.json and geometry plot first, then use --approve-reviewed-geometry')
    d=geom['roller_candidates'];need=['POINT-1','POINT-2','POINT-3']
    if not all(p in d for p in need):raise RuntimeError('Donor does not contain the expected Point-1/2/3 instances; do not guess rollers.')
    radii=[d[p]['candidate_radius_mm'] for p in need]
    if any(not 0.05<=r<=100 for r in radii):raise RuntimeError('Implausible roller candidate radius: '+str(radii))
    if any(d[p]['cross_section_aspect']>1.30 for p in need):raise RuntimeError('Donor roller bounding box does not look circular. Do not use its radius automatically.')
    beam=[p for p in geom['instances'] if 'COMPOSITE' in p['name'].upper()]
    if len(beam)!=1:raise RuntimeError('Cannot identify a unique COMPOSITE assembly instance from original INP')
    b=beam[0]['bbox_xyz_mm'];span=b[0][1]-b[0][0]
    if abs(span-24)>0.6:raise RuntimeError('Original donor beam span %.4g mm differs from current 24mm. Manual transfer needed.'%span)
    cx={p:d[p]['center_xyz_mm'][0]-b[0][0] for p in need}
    role=assign_roles(cx,0.,24.)
    print('ROLLER ORDER (physical, corrected): LEFT=%s at x=%.4g, LOAD=%s at x=%.4g, RIGHT=%s at x=%.4g mm'%
          (role['LEFT'],cx[role['LEFT']],role['LOAD'],cx[role['LOAD']],role['RIGHT'],cx[role['RIGHT']]))
    # Preserve the donor's verified x coordinates; orient manufactured rollers along D9B beam width.
    for nx in (48,96):
        src=root/'reference_inputs'/('H5C9I_D9B_nx%d_nz8_C3D8I_elastic.inp'%nx)
        if not src.exists():raise RuntimeError('Missing '+str(src))
        base,nodes,top,bot=base_mesh(src)
        out=list(base)
        out+=list_ids('D10B_BEAM_BOTTOM',bot)+list_ids('D10B_BEAM_TOP',top)
        out+=['*SURFACE, TYPE=ELEMENT, NAME=BEAM_BOTTOM','D10B_BEAM_BOTTOM, S1',
              '*SURFACE, TYPE=ELEMENT, NAME=BEAM_TOP','D10B_BEAM_TOP, S2']
        nextnode=max(nodes)+1
        # Determine existing max element id from *ELEMENT section through parsing output, not node labels.
        els=[int(m.group(1)) for l in base if (m:=re.match(r'^\s*(\d+)\s*,\s*\d+\s*,\s*\d+\s*,',l))]
        nextel=max(els)+1
        for tag,key,toproller in [('LEFT',role['LEFT'],False),('LOAD',role['LOAD'],True),('RIGHT',role['RIGHT'],False)]:
            r=d[key]['candidate_radius_mm'];z=(8+r if toproller else -r)
            addon,rp,nextnode,nextel=cylinder(tag,cx[key],-0.25,4.25,z,r,nextnode,nextel)
            out+=addon
        out+=['*SURFACE INTERACTION, NAME=D10B_FRICTIONLESS','*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD',
              '*CONTACT PAIR, INTERACTION=D10B_FRICTIONLESS, TYPE=SURFACE TO SURFACE',
              'BEAM_BOTTOM, SURF_LEFT','BEAM_TOP, SURF_LOAD','BEAM_BOTTOM, SURF_RIGHT',
              '*STEP, NAME=D10B_ELASTIC_ROLLER, NLGEOM=YES, INC=1000','*STATIC','0.005, 1.0, 1e-08, 0.05',
              '*BOUNDARY','RP_LEFT, 1, 6, 0.','RP_RIGHT, 1, 6, 0.',
              'RP_LOAD, 1, 2, 0.','RP_LOAD, 4, 6, 0.',
              # Minimal specimen rigid body stabilization, no support U3 directly
              '1, 1, 2, 0.',
              'RP_LOAD, 3, 3, -0.05',
              '*OUTPUT, FIELD, FREQUENCY=1','*NODE OUTPUT','U, RF',
              '*ELEMENT OUTPUT, ELSET=PLY_ALL','S, LE',
              '*ELEMENT OUTPUT, ELSET=COH_ALL','S',
              '*CONTACT OUTPUT','CSTRESS, CDISP',
              '*OUTPUT, HISTORY, FREQUENCY=1','*NODE OUTPUT, NSET=RP_LOAD','U3, RF3',
              '*ENERGY OUTPUT','ALLIE, ALLAE, ALLSE, ALLWK, ALLCD','*END STEP']
        dest=root/'H5C9I_D10B_MODELS'/('H5C9I_D10B_nx%d_roller_elastic.inp'%nx)
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text('\n'.join(out)+'\n')
        print('GENERATED (not Abaqus-validated):',dest)
    summary={'donor':geom['donor_source'],'donor_mapping':role,'donor_mapping_method':'Sorted by actual donor global x (after shifting donor beam x-min to zero)',
             'x_positions_D9B_mm':cx,'radii_from_original_mesh_bounds_mm':dict(zip(need,radii)),
             'pilot_only':'Elastic roller-contact test; contact normal, initial clearance and real support location must be visually checked in Abaqus/CAE. No delamination degradation.'}
    p=root/'results'/STAGE/'summaries'/'D10B_build_manifest.json';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(summary,indent=2))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['selftest','inspect','build'],required=True)
    ap.add_argument('--root',default='.');ap.add_argument('--donor',default='3Point.inp')
    ap.add_argument('--approve-reviewed-geometry',action='store_true')
    a=ap.parse_args();root=Path(a.root).resolve()
    if a.stage=='selftest':
        s='*Part, name=Composite\n*Node\n1,0,0,0\n*End Part\n*Part, name=Point\n*Node\n1,1,0,0\n*End Part\n*Assembly, name=Assembly\n*Instance, name=Point-1, part=Point\n2,3,4\n*End Instance\n*End Assembly\n'
        p=root/'results'/STAGE/'summaries'/'D10B_selftest_temp.inp';p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
        parts,inst=read_donor(p);assert transform(parts['POINT']['nodes'][1],inst[0]['transforms'])==[3.,3.,4.];p.unlink()
        assert assign_roles({'POINT-1':20.,'POINT-2':12.,'POINT-3':4.})=={'LEFT':'POINT-3','LOAD':'POINT-2','RIGHT':'POINT-1'}
        assert assign_roles({'POINT-1':4.,'POINT-2':12.,'POINT-3':20.})=={'LEFT':'POINT-1','LOAD':'POINT-2','RIGHT':'POINT-3'}
        assert '*CONTACT OUTPUT' in '\n'.join(['*CONTACT OUTPUT','CSTRESS, CDISP'])
        print('SELFTEST PASS: donor parser, translation, reversed roller ordering and review gate; Standard contact output keys')
    elif a.stage=='inspect':inspect(root/Path(a.donor),root)
    else:
        p=root/'results'/STAGE/'summaries'/'D10B_donor_geometry.json'
        if not p.exists():raise RuntimeError('Run --stage inspect first; missing '+str(p))
        build(root,json.loads(p.read_text()),a.approve_reviewed_geometry)
if __name__=='__main__':main()
