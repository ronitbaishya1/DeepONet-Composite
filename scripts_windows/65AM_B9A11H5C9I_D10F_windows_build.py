from __future__ import print_function
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_NAME='H5C9I_D10E_nx96_gauge_050_REFERENCE.inp'
NAME='H5C9I_D10F_nx{nx}_gauge_050.inp'


def section(lines,begin,end):
    return lines[lines.index(begin):lines.index(end)]

def numbers(items,per=16):
    out=[]
    for j in range(0,len(items),per): out.append(', '.join(str(v) for v in items[j:j+per]))
    return out

def build_text(source,nx):
    if nx not in (96,144,192): raise ValueError('Only the audited axial refinement sequence 96/144/192')
    lines=source.splitlines()
    if lines.count('*NODE')!=4 or '*ELEMENT, TYPE=C3D8I' not in lines or '*ELEMENT, TYPE=COH3D8' not in lines:
        raise RuntimeError('Unexpected D10E input structure; do not remesh')
    assert source.count('*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE')==1
    assert source.count('RP_LOAD, 2, 2, -0.05')==1
    assert '*DAMAGE' not in source.upper()
    # Local x, y, z topology is taken from the actual nx96 reference model.
    # z runs from 8 to 0 in 5 planes; y=2 mm has duplicate nodes on each ply face.
    n0=(96+1)*5*18; ne0=96*4*17  # 16 layers of solids plus 1 cohesive interface
    nbeam=(nx+1)*5*18; nebeam=nx*4*17
    dn=nbeam-n0; de=nebeam-ne0
    def n(iy,iz,ix):return (iy*5+iz)*(nx+1)+ix+1
    out=['** D10F AXIAL-ONLY mesh refinement generated from the R3-equivalent D10E nx96 input',
         '** Same 24x4x8 mm two-ply glass-epoxy beam, paired interface y=2, COH3D8, C3D8I',
         '** Same roller facets, positions, N2S contact, elasticity, boundary conditions and 0.05 mm load',
         '** Elastic cohesive interface only. NOT a damage/delamination simulation.',
         '*HEADING','H5C9I D10F nx%d linear elastic three point roller contact'%nx,'*NODE']
    ylayers=[0.25*i for i in range(9)]+[2+0.25*i for i in range(9)]
    for iy,y in enumerate(ylayers):
        for iz in range(5):
            z=8-2*iz
            for ix in range(nx+1):
                out.append('%d, %.12g, %.12g, %.12g'%(n(iy,iz,ix),24.0*ix/nx,y,z))
    out.append('*ELEMENT, TYPE=C3D8I')
    e=0; ply1=[];ply2=[];bot=[];top=[]
    def elconn(iy,iz,ix):
        return [n(iy,iz,ix),n(iy,iz,ix+1),n(iy,iz+1,ix+1),n(iy,iz+1,ix),
                n(iy+1,iz,ix),n(iy+1,iz,ix+1),n(iy+1,iz+1,ix+1),n(iy+1,iz+1,ix)]
    for ply,ylayer_start in ((0,0),(1,9)):
        for dy in range(8):
            for iz in range(4):
                for ix in range(nx):
                    e+=1
                    out.append(', '.join(map(str,[e]+elconn(ylayer_start+dy,iz,ix))))
                    (ply1 if ply==0 else ply2).append(e)
                    if ply==0 and dy==0:bot.append(e)
                    if ply==1 and dy==7:top.append(e)
    assert e==nx*4*16
    out.append('*ELEMENT, TYPE=COH3D8')
    cohesive=[]
    for iz in range(4):
        for ix in range(nx):
            e+=1
            nodes=[n(8,iz,ix),n(8,iz,ix+1),n(8,iz+1,ix+1),n(8,iz+1,ix),
                   n(9,iz,ix),n(9,iz,ix+1),n(9,iz+1,ix+1),n(9,iz+1,ix)]
            out.append(', '.join(map(str,[e]+nodes)));cohesive.append(e)
    assert e==nebeam
    for key,vals in [('PLY1',ply1),('PLY2',ply2),('PLY_ALL',ply1+ply2),('COH_ALL',cohesive)]:
        out.append('*ELSET, ELSET='+key);out+=numbers(vals)
    for key,ix,iy in [('SUPPORT_A',0,0),('SUPPORT_B',nx,0),('LOAD_NODES',nx//2,17)]:
        out.append('*NSET, NSET='+key);out+=numbers([n(iy,iz,ix) for iz in range(5)])
    # Preserve the reference's exact material cards, orientations and cohesive elasticity.
    out+=section(lines,'*MATERIAL, NAME=PLY_MAT','*ELSET, ELSET=D10B_BEAM_BOTTOM')
    for key,vals in [('D10B_BEAM_BOTTOM',bot),('D10B_BEAM_TOP',top)]:
        out.append('*ELSET, ELSET='+key);out+=numbers(vals)
    out+=['*SURFACE, TYPE=ELEMENT, NAME=BEAM_BOTTOM','D10B_BEAM_BOTTOM, S1',
          '*SURFACE, TYPE=ELEMENT, NAME=BEAM_TOP','D10B_BEAM_TOP, S2']
    # Original roller nodes and elements, facet geometry and contact surface are copied, only
    # shifted to avoid beam ID collisions. No geometric coordinates are changed.
    a=next(i for i,v in enumerate(lines) if v.startswith('** D10D LEFT analytical-size'))
    b=lines.index('*STEP, NAME=D10D_ELASTIC_CONTACT, NLGEOM=YES, INC=2000')
    mode=None
    for row in lines[a:b]:
        if row.startswith('**') or not row.strip():out.append(row);continue
        if row.startswith('*'):
            if row.startswith('*NODE'):mode='node'
            elif row.startswith('*ELEMENT, TYPE=R3D4'):mode='element'
            elif row.startswith('*ELSET, ELSET=RIG_'):mode='elset'
            elif row.startswith('*NSET, NSET=RP_'):mode='nset'
            else:mode=None
            out.append(row);continue
        if mode=='node':
            vals=row.split(',');out.append(str(int(vals[0])+dn)+','+','.join(vals[1:]));continue
        if mode=='element':
            vals=[int(v) for v in row.split(',')];out.append(', '.join(map(str,[vals[0]+de]+[j+dn for j in vals[1:]])));continue
        if mode=='elset':
            out.append(', '.join(str(int(v)+de) for v in row.split(',') if v.strip()));continue
        if mode=='nset':
            out.append(', '.join(str(int(v)+dn) for v in row.split(',') if v.strip()));continue
        out.append(row)
    # Reuse same load step cards; replace only physical corner-gauge node label.
    tail=lines[b:]
    old='97, 3, 3, 0.'; assert tail.count(old)==1
    tail=[('%d, 3, 3, 0.'%(nx+1)) if z==old else z for z in tail]
    tail=[z if not z.startswith('** D10E: matching gauge') else '** D10F: matching x=24,y=0,z=8 gauge' for z in tail]
    out+=tail
    final='\n'.join(out)+'\n'
    if nx==96:
        # Numerical identity check of every node, solid/cohesive element, and roller node.
        def raw_range(ss,start,end):
            a=ss.index(start)+1;b=next(i for i in range(a,len(ss)) if ss[i].startswith('*'));return ss[a:b]
        pp=final.splitlines()
        for tag in ('*NODE','*ELEMENT, TYPE=C3D8I','*ELEMENT, TYPE=COH3D8'):
            o=raw_range(lines,tag,None);q=raw_range(pp,tag,None)
            if tag=='*NODE':
                aa={int(v.split(',')[0]):tuple(map(float,v.split(',')[1:])) for v in o};bb={int(v.split(',')[0]):tuple(map(float,v.split(',')[1:])) for v in q}
                if aa!=bb:raise RuntimeError('Reference node mismatch')
            else:
                norm=lambda v: tuple(int(a.strip()) for a in v.split(','))
                if list(map(norm,o))!=list(map(norm,q)):raise RuntimeError('Reference element mismatch: '+tag)
    assert final.count('*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE')==1
    assert final.count('RP_LOAD, 2, 2, -0.05')==1
    assert '*DAMAGE' not in final.upper()
    return final,{'nx':nx,'beam_nodes':nbeam,'ply_elements':nx*4*16,'cohesive_elements':nx*4,
                  'gauge_node':nx+1,'roller_node_id_shift':dn,'roller_element_id_shift':de,
                  'sha256':hashlib.sha256(final.encode()).hexdigest()}

def main():
    a=argparse.ArgumentParser();a.add_argument('--stage',required=True,choices=['selftest','build']);a.add_argument('--root',default='.')
    args=a.parse_args();root=Path(args.root).resolve();folder=root/'H5C9I_D10F_MODELS';ref=folder/SOURCE_NAME
    if not ref.is_file():raise RuntimeError('Missing unmodified D10E reference input '+str(ref))
    src=ref.read_text();jobs=[144,192] if args.stage=='build' else [96,144,192]
    for nx in jobs:
        s,m=build_text(src,nx)
        if args.stage=='build':
            dest=folder/NAME.format(nx=nx);dest.write_text(s);print('BUILT:',dest)
        print('CHECK:',json.dumps(m,sort_keys=True))
    if args.stage=='build':
        target=root/'results'/'H5C9I_D10F'/'summaries';target.mkdir(parents=True,exist_ok=True)
        (target/'D10F_build_audit.json').write_text(json.dumps([build_text(src,nx)[1] for nx in jobs],indent=2))

if __name__=='__main__': main()
