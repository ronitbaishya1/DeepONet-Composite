from __future__ import print_function
import argparse, json, math, re
from pathlib import Path

STEP='H5C9I_D10D'
CASES=[(48,'noadjust',0.0),(48,'adjust003',0.03),(96,'adjust003',0.03)]

def parse_source(p):
    text=p.read_text(errors='replace').splitlines()
    stop=next(i for i,s in enumerate(text) if s.startswith('** Discretized rigid cylinder LEFT'))
    prefix=[s for s in text[:stop] if not (s.startswith('** D9B:') or s.startswith('** Not a roller model;') or s.startswith('** Units: N, mm, MPa. 3-point LINE'))]
    if not any(s.startswith('*ELEMENT, TYPE=C3D8I') for s in prefix):
        raise RuntimeError('Source is not the expected C3D8I model')
    if not any(s.startswith('*ELEMENT, TYPE=COH3D8') for s in prefix):
        raise RuntimeError('Cohesive interface was not found')
    if not any(s.strip().upper()=='D10B_BEAM_BOTTOM, S1' for s in prefix):
        raise RuntimeError('Beam bottom S1 definition changed: audit needed')
    if not any(s.strip().upper()=='D10B_BEAM_TOP, S2' for s in prefix):
        raise RuntimeError('Beam top S2 definition changed: audit needed')
    return prefix

def transform_prefix(lines):
    lines=list(lines)
    in_nodes=False; n=0; material_orientations=0
    nodes={}
    for i,s in enumerate(lines):
        if s.startswith('*') and not s.startswith('**'):
            in_nodes=s.strip().upper()=='*NODE'
            if s.upper().startswith('*ORIENTATION,'):
                material_orientations+=1
                if i+1>=len(lines):raise RuntimeError('Missing orientation values')
                lines[i+1]='1., 0., 0., 0., 0., -1.'
            continue
        if in_nodes:
            parts=[v.strip() for v in s.split(',')]
            if len(parts)!=4:raise RuntimeError('Unexpected beam node format on line '+str(i+1))
            idx=int(parts[0]);x,y,z=map(float,parts[1:]);nodes[idx]=(x,z/2.0,8.0-2.0*y)
            lines[i]='%d, %.10g, %.10g, %.10g'%(idx,x,z/2.0,8.0-2.0*y)
            n+=1
    if n<400 or material_orientations!=2:raise RuntimeError('Unexpected source node count or material orientations')
    xs=[v[0] for v in nodes.values()];ys=[v[1] for v in nodes.values()];zs=[v[2] for v in nodes.values()]
    bb=[[min(a),max(a)] for a in (xs,ys,zs)]
    if any(abs(a-b)>1e-6 for (lo,hi),(a,b) in zip(bb,[(0,24),(0,4),(0,8)]) for a,b in [(a,b)] if abs(lo-a)>1e-6 or abs(hi-b)>1e-6):
        raise RuntimeError('Unexpected output bounding box '+str(bb))
    return lines,nodes,bb

def rigid(name,cx,cy,next_node,next_elem,nseg=48):
    # R3D4 connectivity has outward normals for counterclockwise x-y circumference.
    rp=next_node+2*nseg; steps=['** D10D %s analytical-size discretized rigid cylinder; radius 3 mm'%name,'*NODE']
    verts=[]
    for z in (-0.25,8.25):
        rr=[]
        for j in range(nseg):
            t=2*math.pi*j/nseg
            nid=next_node+len(verts)
            rr.append(nid);verts.append(nid)
            steps.append('%d, %.10g, %.10g, %.10g'%(nid,cx+3*math.cos(t),cy+3*math.sin(t),z))
    steps.append('%d, %.10g, %.10g, %.10g'%(rp,cx,cy,4.0))
    steps.append('*ELEMENT, TYPE=R3D4')
    eids=[]
    for j in range(nseg):
        eid=next_elem+j;eids.append(eid);jp=(j+1)%nseg
        steps.append('%d, %d, %d, %d, %d'%(eid,next_node+j,next_node+jp,next_node+nseg+jp,next_node+nseg+j))
    steps.extend(['*ELSET, ELSET=RIG_'+name])
    for i in range(0,len(eids),16):steps.append(', '.join(map(str,eids[i:i+16])))
    steps+=['*NSET, NSET=RP_'+name,str(rp),'*RIGID BODY, REF NODE=RP_'+name+', ELSET=RIG_'+name,
            '*SURFACE, TYPE=ELEMENT, NAME=SURF_'+name,'RIG_'+name+', SPOS']
    return steps,rp,rp+1,next_elem+nseg

def create(src,nx,tag,adjust,out):
    base=parse_source(src);base,nodes,bb=transform_prefix(base)
    used_nodes=list(nodes.keys())
    elem=[]
    for l in base:
        if re.match(r'^\d+\s*,',l) and l.count(',')>=8:
            try:elem.append(int(l.split(',')[0]))
            except Exception:pass
    # Find highest prior element label robustly by scanning element blocks only.
    elements=[];in_element=False
    for line in base:
        if line.startswith('*') and not line.startswith('**'):
            in_element=line.upper().startswith('*ELEMENT,');continue
        if in_element and line.lstrip()[:1].isdigit():elements.append(int(line.split(',')[0]))
    nodeid=max(used_nodes)+1;elemid=max(elements)+1
    roller=[]; rpmap={}
    for name,cx,cy in [('LEFT',4.,-3.),('LOAD',12.,7.),('RIGHT',20.,-3.)]:
        r,rp,nodeid,elemid=rigid(name,cx,cy,nodeid,elemid)
        roller+=r;rpmap[name]=rp
    adj=', ADJUST=%.5g'%adjust if adjust>0 else ''
    tail=[
        '*SURFACE INTERACTION, NAME=D10D_FRICTIONLESS',
        '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD',
        '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=SURFACE TO SURFACE'+adj,
        'BEAM_BOTTOM, SURF_LEFT','BEAM_TOP, SURF_LOAD','BEAM_BOTTOM, SURF_RIGHT',
        '*STEP, NAME=D10D_ELASTIC_CONTACT, NLGEOM=YES, INC=2000',
        '*STATIC','0.001, 1., 1e-09, 0.025',
        '*BOUNDARY',
        'RP_LEFT, 1, 6, 0.','RP_RIGHT, 1, 6, 0.',
        'RP_LOAD, 1, 1, 0.','RP_LOAD, 3, 6, 0.',
        # Prevent free rigid translation in x and width z, but do not pin bending y.
        '1, 1, 1, 0.','1, 3, 3, 0.',
        'RP_LOAD, 2, 2, -0.05',
        '*OUTPUT, FIELD, FREQUENCY=1','*NODE OUTPUT','U, RF',
        '*ELEMENT OUTPUT, ELSET=PLY_ALL','S, LE',
        '*ELEMENT OUTPUT, ELSET=COH_ALL','S',
        '*CONTACT OUTPUT','CSTRESS, CDISP',
        '*OUTPUT, HISTORY, FREQUENCY=1',
        '*NODE OUTPUT, NSET=RP_LOAD','U2, RF2',
        '*ENERGY OUTPUT','ALLIE, ALLAE, ALLSE, ALLWK, ALLCD',
        '*END STEP'
    ]
    out.parent.mkdir(parents=True,exist_ok=True)
    header=[
        '** D10D TEST: geometric roller engagement only; NO progressive damage',
        '** Beam 24x4x8 mm; bending y, width z; donor roller radius 3mm, axes parallel z',
        '** Source '+src.name+'; glass-epoxy constants and cohesive elasticity preserved',
        '** Source beam coordinates rotated/rescaled to preserve two ply interface topology',
        '** Roller tangency: support y=0, load y=4; contact adjust=%g mm'%adjust,
        '** Local material 2-axis rotated consistently into beam width z.',
        '** Compare noadjust and adjust003 only to diagnose initial contact engagement.'
    ]
    out.write_text('\n'.join(header+base+roller+tail)+'\n')
    return {'job':out.stem,'file':out.name,'source':src.name,'nx':nx,'contact_adjust_mm':adjust,
            'beam_bbox_xyz_mm':bb,'model_bending_axis':'y','load_dof':2,'roller_axis':'z','roller_radius_mm':3.,
            'rp_labels':rpmap,'transformed_beam_nodes':len(nodes),'new_rigid_nodes':3*97,
            'warning':'Unverified pilot: run Abaqus datacheck and inspect surface normals before interpreting results.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['selftest','build'],required=True);p.add_argument('--root',default='.')
    a=p.parse_args();root=Path(a.root).resolve();out=root/'H5C9I_D10D_MODELS'
    if a.stage=='selftest':
        for nx in (48,96):
            src=root/'H5C9I_D10B_MODELS'/('H5C9I_D10B_nx%d_roller_elastic.inp'%nx)
            if not src.exists():raise RuntimeError('Missing source '+str(src))
            base,nodes,bb=transform_prefix(parse_source(src));print('CHECK nx%d beam %s; nodes %d; material orientations 2'%(nx,bb,len(nodes)))
        print('SELFTEST PASS. Original inputs not modified.');return
    manifest=[]
    for nx,tag,adjust in CASES:
        src=root/'H5C9I_D10B_MODELS'/('H5C9I_D10B_nx%d_roller_elastic.inp'%nx)
        if not src.exists():raise RuntimeError('Missing source '+str(src))
        dest=out/('H5C9I_D10D_nx%d_%s.inp'%(nx,tag));manifest.append(create(src,nx,tag,adjust,dest));print('BUILT:',dest)
    path=root/'results'/STEP/'summaries'/'D10D_build_manifest.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'cases':manifest,'note':'Data checks required; no Abaqus simulation performed by this builder.'},indent=2))
    print('MANIFEST:',path)
if __name__=='__main__':main()
