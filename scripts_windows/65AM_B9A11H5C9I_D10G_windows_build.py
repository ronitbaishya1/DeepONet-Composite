from __future__ import print_function
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

TAG = 'H5C9I_D10G'
NXS = (96, 144, 192)
ROLES = (('LEFT',4.,-3.,1),('LOAD',12.,7.,-1),('RIGHT',20.,-3.,1))


def fail(s):
    raise RuntimeError(s)


def get_section(lines, start, stop):
    i = next((i for i,v in enumerate(lines) if v.startswith(start)), None)
    j = next((j for j,v in enumerate(lines) if v.startswith(stop)), None)
    if i is None or j is None or j <= i: fail('Cannot identify source block %s / %s' % (start,stop))
    return i,j


def beam_nodes(lines):
    i = lines.index('*NODE')+1
    out = {}
    while i < len(lines) and not lines[i].startswith('*'):
        ss=[q.strip() for q in lines[i].split(',')]
        if len(ss)>=4:out[int(ss[0])]=tuple(float(v) for v in ss[1:4])
        i+=1
    return out


def mesh_counts(lines):
    blocks={}
    for typ in ('C3D8I','COH3D8'):
        marker='*ELEMENT, TYPE='+typ
        i=lines.index(marker)+1; j=i
        while j < len(lines) and not lines[j].startswith('*'):j+=1
        blocks[typ]=lines[i:j]
    return blocks


def read_rps(lines):
    out={}
    for role,_,_,_ in ROLES:
        target='*NSET, NSET=RP_'+role
        i=lines.index(target)
        out[role]=int(lines[i+1].strip().split(',')[0])
    return out


def hash_blks(lines):
    i,j=get_section(lines,'*MATERIAL, NAME=PLY_MAT','*ELSET, ELSET=D10B_BEAM_BOTTOM')
    return hashlib.sha256('\n'.join(lines[i:j]).encode()).hexdigest()


def get_audit(lines,nx):
    nodes=beam_nodes(lines);blks=mesh_counts(lines);rps=read_rps(lines)
    if len(nodes)!=(nx+1)*5*18:fail('Wrong beam node count at nx%d: %d'%(nx,len(nodes)))
    if len(blks['C3D8I'])!=nx*4*16 or len(blks['COH3D8'])!=nx*4:fail('Wrong mesh element counts')
    if '*DAMAGE' in '\n'.join(lines).upper():fail('Unexpected damage definition')
    if lines.count('*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE')!=1:fail('Source contact formulation changed')
    if 'RP_LOAD, 2, 2, -0.05' not in lines:fail('Source displacement not -0.05 mm')
    if len(set(rps.values()))!=3:fail('Reference-point node labels collide')
    return nodes,rps,{'nx':nx,'beam_nodes':len(nodes),'solid_elements':len(blks['C3D8I']),
                     'cohesive_elements':len(blks['COH3D8']),'rps':rps,
                     'material_block_sha256':hash_blks(lines)}


def new_analytical_surfaces(rps):
    result=['** D10G smooth analytical-cylinder contact diagnostic',
            '** The y-centers are +/-3 mm from beam faces: exact initial tangency.',
            '** z-generator is infinite; original faceted roller extended from -0.25 to 8.25 mm.']
    h=math.sqrt(3.**2-0.75**2)
    for role,x,y,sgn in ROLES:
        rp=rps[role];surf='SURF_'+role
        result += ['*NODE','%d, %.12g, %.12g, 4.'%(rp,x,y),
                   '*NSET, NSET=RP_'+role,str(rp),
                   '*SURFACE, TYPE=CYLINDER, NAME='+surf,
                   '%.12g, %.12g, 4., %.12g, %.12g, 4.'%(x,y,x+1.,y),
                   '%.12g, %.12g, 3.'%(x,y)]
        if sgn==1:
            # s from left to right => local e3 cross tangent => outward +Y
            result += ['START, -0.75, %.12g'%h,'CIRCL, 0.75, %.12g, 0., 0.'%h]
        else:
            # s from right to left => outward -Y
            result += ['START, 0.75, %.12g'%(-h),'CIRCL, -0.75, %.12g, 0., 0.'%(-h)]
        result += ['*RIGID BODY, ANALYTICAL SURFACE=%s, REF NODE=RP_%s'%(surf,role)]
    result += ['*SURFACE INTERACTION, NAME=D10D_FRICTIONLESS',
               '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD',
               '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE',
               'BEAM_BOTTOM, SURF_LEFT','BEAM_TOP, SURF_LOAD','BEAM_BOTTOM, SURF_RIGHT']
    return result


def analytic(src,nx):
    lines=src.splitlines();nodes,rps,manifest=get_audit(lines,nx)
    i,j=get_section(lines,'** D10D LEFT','*STEP, NAME=D10D_ELASTIC_CONTACT')
    # Keep exact solids/cohesive elements/material/beam surfaces/step, replace roller geometry only.
    result=lines[:i] + new_analytical_surfaces(rps) + lines[j:]
    result[1:1]=['** D10G smooth roller diagnostic; NOT verified by Abaqus yet']
    value='\n'.join(result)+'\n'
    if value.count('*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE')!=1:fail('Contact pair count')
    if '*ELEMENT, TYPE=R3D4' in value:fail('Faceted roller elements survived')
    if sum(v.startswith('*SURFACE, TYPE=CYLINDER') for v in result)!=3:fail('Wrong analytical surface count')
    if 'RP_LOAD, 2, 2, -0.05' not in result:fail('Loading BC lost')
    manifest.update({'test':'smooth_rollers','target_deflection_mm':-.05,
                     'roller_radius_mm':3.,'analytical_arc_halfwidth_mm':.75,
                     'note':'Centres exactly tangent. This changes faceted centre locations by about 0.006423 mm.'})
    return value,manifest


def patch_nset(nodes,ycenter,xcenter):
    ids=[i for i,(x,y,z) in nodes.items() if abs(y-ycenter)<1.e-9 and abs(x-xcenter)<.50000001]
    if not ids:fail('No nodes found in loading/support patch')
    xs=[nodes[i][0] for i in ids]
    if abs(min(xs)-(xcenter-.5))>1.e-6 or abs(max(xs)-(xcenter+.5))>1.e-6:
        fail('Physical support patch not identical across meshes')
    return ids


def patch(src,nx):
    lines=src.splitlines();nodes,rps,manifest=get_audit(lines,nx)
    i,j=get_section(lines,'** D10D LEFT','*STEP, NAME=D10D_ELASTIC_CONTACT')
    # Strictly a control experiment: clamp U2 only over fixed 1-mm-width strips.
    # Force-vs-displacement will NOT equal roller-contact bending.
    sets={'D10G_PATCH_LEFT':patch_nset(nodes,0.,4.),
          'D10G_PATCH_RIGHT':patch_nset(nodes,0.,20.),
          'D10G_PATCH_LOAD':patch_nset(nodes,4.,12.)}
    pre=lines[:i];additional=['** D10G contact-independent fixed-width Dirichlet patch control']
    for key,labels in sets.items():
        additional.append('*NSET, NSET='+key)
        for k in range(0,len(labels),16): additional.append(', '.join(str(v) for v in labels[k:k+16]))
    # The old faceted roller blocks and contact pairs are removed entirely.
    step=['*STEP, NAME=D10G_PATCH_BENDING, NLGEOM=YES, INC=2000',
          '*STATIC','0.0001, 1., 1e-09, 0.01',
          '*BOUNDARY','D10G_PATCH_LEFT, 2, 2, 0.',
          'D10G_PATCH_RIGHT, 2, 2, 0.',
          'D10G_PATCH_LOAD, 2, 2, -0.05',
          '1, 1, 1, 0.','1, 3, 3, 0.',
          '%d, 3, 3, 0.'%(nx+1),
          '*OUTPUT, FIELD, FREQUENCY=1','*NODE OUTPUT','U, RF',
          '*ELEMENT OUTPUT, ELSET=PLY_ALL','S, LE',
          '*ELEMENT OUTPUT, ELSET=COH_ALL','S',
          '*ENERGY OUTPUT','ALLIE, ALLAE, ALLSE, ALLWK, ALLCD',
          '*END STEP']
    result=pre+additional+step;value='\n'.join(result)+'\n'
    if 'RP_LOAD' in value or '*CONTACT PAIR' in value:fail('Rigid roller contact survived patch build')
    manifest.update({'test':'fixed_width_patch_control','patch_width_mm':1.,
                     'patch_sizes':{k:len(v) for k,v in sets.items()},
                     'note':'NOT a three-point roller model. Mesh diagnostic only; fixed-width displacement/support patches.'})
    return value,manifest


def build(root,write=True):
    src=root/'H5C9I_D10G_SOURCE';models=root/'H5C9I_D10G_MODELS'
    summary=root/'results'/TAG/'summaries';records=[]
    original_sha=[]
    for nx in NXS:
        fp=src/('D10F_source_nx%d.inp'%nx)
        if not fp.exists():fail('Missing source '+str(fp))
        s=fp.read_text();lines=s.splitlines();nodes,rps,m=get_audit(lines,nx)
        print('SOURCE PASS: nx%d %d nodes; material %s'%(nx,len(nodes),m['material_block_sha256'][:14]))
        original_sha.append(m['material_block_sha256'])
        if nx==192: continue # nx192 held aside until both initial tests are reviewed.
        for method,func in (('analytic',analytic),('patch',patch)):
            out,rec=func(s,nx)
            target=models/('H5C9I_D10G_nx%d_%s_050.inp'%(nx,method))
            rec['file']=target.name;rec['sha256']=hashlib.sha256(out.encode()).hexdigest()
            records.append(rec)
            if write:
                models.mkdir(parents=True,exist_ok=True)
                target.write_text(out)
            else:
                if not target.is_file() or target.read_text()!=out:fail('Staged model differs from source-based regeneration: '+target.name)
            print('MODEL PASS:',target.name,rec['sha256'][:14])
    if len(set(original_sha))!=1:fail('D10F source material cards differ across meshes')
    if write:
        summary.mkdir(parents=True,exist_ok=True)
        (summary/'D10G_build_audit.json').write_text(json.dumps(records,indent=2))
    return records


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default='.')
    ap.add_argument('--stage',choices=['selftest','build'],required=True)
    args=ap.parse_args()
    build(Path(args.root).resolve(),write=args.stage=='build')

if __name__=='__main__':main()
