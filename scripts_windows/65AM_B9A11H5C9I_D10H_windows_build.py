from __future__ import print_function
import argparse
import hashlib
import json
import math
from pathlib import Path

TAG = 'H5C9I_D10H'
NX = 192
ROLES = (('LEFT', 4., -3., 1), ('LOAD', 12., 7., -1), ('RIGHT', 20., -3., 1))


def section(lines, begin, end):
    a = next((i for i, x in enumerate(lines) if x.startswith(begin)), None)
    b = next((i for i, x in enumerate(lines) if x.startswith(end)), None)
    if a is None or b is None or b <= a:
        raise RuntimeError('Missing or unordered source section: %s .. %s' % (begin, end))
    return a, b


def beam_nodes(lines):
    i = lines.index('*NODE')+1
    nodes = {}
    while i < len(lines) and not lines[i].startswith('*'):
        p = [x.strip() for x in lines[i].split(',')]
        if len(p) >= 4:
            nodes[int(p[0])] = tuple(float(v) for v in p[1:4])
        i += 1
    return nodes


def element_count(lines, element):
    a = lines.index('*ELEMENT, TYPE=' + element) + 1
    b = a
    while b < len(lines) and not lines[b].startswith('*'):
        b += 1
    return b - a


def build_text(source):
    lines = source.splitlines()
    nodes = beam_nodes(lines)
    if len(nodes) != (NX+1)*5*18:
        raise RuntimeError('Unexpected beam nodes: ' + str(len(nodes)))
    if element_count(lines, 'C3D8I') != NX*4*16 or element_count(lines, 'COH3D8') != NX*4:
        raise RuntimeError('Source mesh is not the approved D10F nx192 mesh')
    if '*DAMAGE' in source.upper() or lines.count('*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE') != 1:
        raise RuntimeError('Source contains damage or unexpected contact')
    if 'RP_LOAD, 2, 2, -0.05' not in lines:
        raise RuntimeError('Unexpected applied displacement')
    rps = {}
    for role, _, _, _ in ROLES:
        idx = lines.index('*NSET, NSET=RP_' + role)
        rps[role] = int(lines[idx+1].split(',')[0])
    if len(set(rps.values())) != 3:
        raise RuntimeError('Duplicate roller reference nodes')
    start, end = section(lines, '** D10D LEFT', '*STEP, NAME=D10D_ELASTIC_CONTACT')
    audit_a, audit_b = section(lines, '*MATERIAL, NAME=PLY_MAT', '*ELSET, ELSET=D10B_BEAM_BOTTOM')
    material_hash = hashlib.sha256('\n'.join(lines[audit_a:audit_b]).encode()).hexdigest()
    r = ['** H5C9I D10H nx192 smooth analytical roller continuation from D10F',
         '** Elastic plies and elastic cohesive interface; NO damage or delamination',
         '** Same analytical-cylinder contact geometry and 0.05 mm loading as D10G nx96/nx144']
    h = math.sqrt(3.**2 - 0.75**2)
    for role, x, y, sign in ROLES:
        rp = rps[role]
        r += ['*NODE', '%d, %.12g, %.12g, 4.' % (rp, x, y),
              '*NSET, NSET=RP_'+role, str(rp),
              '*SURFACE, TYPE=CYLINDER, NAME=SURF_'+role,
              '%.12g, %.12g, 4., %.12g, %.12g, 4.' % (x,y,x+1.,y),
              '%.12g, %.12g, 3.' % (x,y)]
        if sign == 1:
            r += ['START, -0.75, %.12g'%h, 'CIRCL, 0.75, %.12g, 0., 0.'%h]
        else:
            r += ['START, 0.75, %.12g'%(-h), 'CIRCL, -0.75, %.12g, 0., 0.'%(-h)]
        r += ['*RIGID BODY, ANALYTICAL SURFACE=SURF_%s, REF NODE=RP_%s'%(role,role)]
    r += ['*SURFACE INTERACTION, NAME=D10D_FRICTIONLESS',
          '*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD',
          '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE',
          'BEAM_BOTTOM, SURF_LEFT', 'BEAM_TOP, SURF_LOAD', 'BEAM_BOTTOM, SURF_RIGHT']
    result = '\n'.join(lines[:start] + r + lines[end:]) + '\n'
    if '*ELEMENT, TYPE=R3D4' in result or result.count('*SURFACE, TYPE=CYLINDER') != 3:
        raise RuntimeError('Roller conversion did not complete')
    if '*DAMAGE' in result.upper() or 'RP_LOAD, 2, 2, -0.05' not in result:
        raise RuntimeError('Unintended physics modification')
    return result, {'nx':NX, 'beam_nodes':len(nodes), 'solid_elements':NX*4*16,
                    'cohesive_elements':NX*4, 'roller_radius_mm':3.,
                    'load_displacement_mm':-.05, 'rps':rps,
                    'material_block_sha256':material_hash,
                    'physics':'Elastic cohesive interface; no active damage',
                    'test':'smooth analytical rollers, axial nx192'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root', default='.')
    p.add_argument('--stage', required=True, choices=['selftest','build'])
    a=p.parse_args()
    root=Path(a.root).resolve()
    src=root/(TAG+'_SOURCE')/'D10F_source_nx192.inp'
    dest=root/(TAG+'_MODELS')/(TAG+'_nx192_analytic_050.inp')
    if not src.is_file():raise RuntimeError('Missing source file: '+str(src))
    content, audit=build_text(src.read_text())
    audit['source_sha256']=hashlib.sha256(src.read_bytes()).hexdigest()
    audit['model_sha256']=hashlib.sha256(content.encode()).hexdigest()
    if a.stage=='selftest':
        if not dest.is_file() or dest.read_text()!=content:
            raise RuntimeError('Staged model missing or not identical to regenerated source; use --stage build')
        print('SELFTEST PASS:',dest.name, 'beam nodes',audit['beam_nodes'])
    else:
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(content)
        summary=root/'results'/TAG/'summaries'
        summary.mkdir(parents=True,exist_ok=True)
        (summary/'D10H_build_audit.json').write_text(json.dumps(audit,indent=2))
        print('BUILD PASS:',dest,'SHA256',audit['model_sha256'])

if __name__=='__main__':main()
