from __future__ import print_function
import argparse
import csv
import json
import re
from pathlib import Path

STEP = 'D10D_ELASTIC_CONTACT'
JOB = 'H5C9I_D10E_nx96_gauge_050'
ROLES = ('RP_LEFT', 'RP_LOAD', 'RP_RIGHT')


def parse_input(path):
    lines = path.read_text(errors='replace').splitlines()
    nsets = {}
    for i, line in enumerate(lines):
        match = re.match(r'^\*NSET\s*,\s*NSET\s*=\s*(RP_(?:LEFT|LOAD|RIGHT))\s*$', line.strip(), re.I)
        if match:
            values = []
            for following in lines[i + 1:]:
                if following.lstrip().startswith('*'):
                    break
                values.extend(int(v) for v in following.split(',') if v.strip())
            if len(values) != 1:
                raise RuntimeError('Expected single RP label: ' + line)
            nsets[match.group(1).upper()] = values[0]
    if set(nsets) != set(ROLES) or len(set(nsets.values())) != 3:
        raise RuntimeError('RPs absent/duplicate')
    block = None
    beam_nodes = {}
    ply_elems = set()
    for line in lines:
        s = line.strip()
        if s.startswith('**') or not s:
            continue
        if s.startswith('*'):
            u = s.upper()
            if u == '*NODE' and not beam_nodes:
                block = 'NODE'
            elif u.startswith('*ELEMENT, TYPE=C3D8I'):
                block = 'PLY'
            else:
                block = None
            continue
        if block == 'NODE':
            p = s.split(',')
            if len(p) != 4:
                raise RuntimeError('Invalid beam node row: ' + s)
            beam_nodes[int(p[0])] = tuple(float(v) for v in p[1:])
        elif block == 'PLY':
            ply_elems.add(int(s.split(',')[0]))
    if len(beam_nodes) < 5000 or not ply_elems:
        raise RuntimeError('Unexpected nx96 beam mesh')
    def at(x, y, z):
        found = [n for n, a in beam_nodes.items() if max(abs(a[0] - x), abs(a[1] - y), abs(a[2] - z)) < 1e-7]
        if len(found) != 1:
            raise RuntimeError('Cannot resolve unique beam node at '+str((x,y,z)))
        return found[0]
    gauge = at(24,0,8)
    center = at(12,0,8)
    if gauge != 97 or not re.search(r'\b97,\s*3,\s*3,\s*0\.', '\n'.join(lines)):
        raise RuntimeError('D10E gauge mismatch')
    if '*CONTACT PAIR, INTERACTION=D10D_FRICTIONLESS, TYPE=NODE TO SURFACE' not in lines:
        raise RuntimeError('Incorrect contact card')
    if '*DAMAGE' in path.read_text(errors='replace').upper():
        raise RuntimeError('Not elastic-only as expected')
    return {'rp_labels':nsets, 'beam_nodes':beam_nodes,
            'ply_elems':ply_elems, 'center_node':center, 'gauge_node':gauge}


def region_for(odb, label):
    matches = []
    for key in odb.rootAssembly.nodeSets.keys():
        if 'REFERENCE_POINT' in str(key).upper() and re.search(r'(?<!\d)' + str(label) + r'\s*$', str(key)):
            matches.append(odb.rootAssembly.nodeSets[key])
    if len(matches) != 1:
        raise RuntimeError('ODB reference point %d matched %d sets' % (label,len(matches)))
    return matches[0]


def at_rp(output, region, label, dof):
    data = [v for v in output.getSubset(region=region).values if v.nodeLabel == label]
    if len(data) != 1:
        raise RuntimeError('Missing/nonunique RP component for label %d' %label)
    return float(data[0].data[dof])


def at_node(output, label, dof):
    data = [v for v in output.values if v.nodeLabel == label]
    if len(data) != 1:
        raise RuntimeError('Missing/nonunique beam node %d field' % label)
    return float(data[0].data[dof])


def max_pressure(frame):
    values = []
    total = 0
    for key in frame.fieldOutputs.keys():
        if not str(key).upper().startswith('CPRESS'):
            continue
        for v in frame.fieldOutputs[key].values:
            try:
                q = float(v.data)
                if 0 <= q < 1.e20:
                    total += 1
                    values.append(q)
            except (TypeError, ValueError, OverflowError):
                pass
    if not values:
        return None, 0
    return max(values), total


def extract(root, write):
    from odbAccess import openOdb
    inp = root / 'H5C9I_D10E_MODELS' / (JOB+'.inp')
    directory = root / 'results' / 'H5C9I_D10E'
    odbfile = directory / 'solver' / (JOB+'.odb')
    stafile = directory / 'solver' / (JOB+'.sta')
    if not inp.is_file():
        raise RuntimeError('Missing model: '+str(inp))
    mesh = parse_input(inp)
    if not odbfile.is_file():
        raise RuntimeError('Missing ODB; run full Abaqus analysis first: '+str(odbfile))
    if not stafile.is_file() or 'COMPLETED SUCCESSFULLY' not in stafile.read_text(errors='replace').upper():
        raise RuntimeError('Abaqus solver not confirmed complete: '+str(stafile))
    odb = openOdb(str(odbfile),readOnly=True)
    try:
        if STEP not in odb.steps:
            raise RuntimeError('Missing step '+STEP)
        regs = {r:region_for(odb,mesh['rp_labels'][r]) for r in ROLES}
        rows = []
        beam_labels = set(mesh['beam_nodes'])
        for frame in odb.steps[STEP].frames:
            fo=frame.fieldOutputs
            if 'U' not in fo or 'RF' not in fo:
                raise RuntimeError('Field outputs U,RF missing in frame')
            U=fo['U']; RF=fo['RF'];row={'step_time':float(frame.frameValue)}
            for role in ROLES:
                row[role+'_U2_mm']=at_rp(U,regs[role],mesh['rp_labels'][role],1)
                row[role+'_RF2_N']=at_rp(RF,regs[role],mesh['rp_labels'][role],1)
            row['RF2_sum_N']=sum(row[role+'_RF2_N'] for role in ROLES)
            row['max_CPRESS_MPa'],row['CPRESS_samples']=max_pressure(frame)
            row['U2_center_bottom_mm']=at_node(U,mesh['center_node'],1)
            row['U3_center_bottom_mm']=at_node(U,mesh['center_node'],2)
            row['RF3_gauge_N']=at_node(RF,mesh['gauge_node'],2)
            beam_u3 = [abs(float(v.data[2])) for v in U.values if v.nodeLabel in beam_labels]
            if not beam_u3:
                raise RuntimeError('Beam U3 output missing')
            row['max_abs_U3_beam_mm']=max(beam_u3)
            val=[]
            if 'S' in fo:
                val=[abs(float(v.data[1])) for v in fo['S'].values if v.elementLabel in mesh['ply_elems']]
            row['max_abs_S22_reported_MPa']=max(val) if val else None
            rows.append(row)
        if len(rows)<2:raise RuntimeError('Too few frames')
        end=rows[-1]; load=end['RP_LOAD_U2_mm']; force=end['RP_LOAD_RF2_N']
        if abs(load+0.05)>5.e-4:raise RuntimeError('Incorrect final U2: %.7g mm' % load)
        if abs(force)<1.e-4:raise RuntimeError('Zero final reaction, do not compare stiffness')
        if end['max_CPRESS_MPa'] is None or end['max_CPRESS_MPa']<=0:
            raise RuntimeError('No sustained CPRESS')
        if abs(end['RF2_sum_N'])>max(0.02,0.001*abs(force)):
            raise RuntimeError('Final force imbalance %.6g N'%end['RF2_sum_N'])
        print('PASS:',JOB,'frames',len(rows),'U2',load,'RF2',force,'CPRESS',end['max_CPRESS_MPa'],'force sum',end['RF2_sum_N'])
        if write:
            csvdir=directory/'csv';summarydir=directory/'summaries'
            csvdir.mkdir(parents=True,exist_ok=True);summarydir.mkdir(parents=True,exist_ok=True)
            path=csvdir/(JOB+'_history.csv')
            with path.open('w',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
                wr.writeheader();wr.writerows(rows)
            summary={
                'job':JOB,'step':STEP,'frames':len(rows),'final':end,
                'model':{'nodes':len(beam_labels),'ply_elements':len(mesh['ply_elems']),
                         'rp_labels':mesh['rp_labels'],'gauge_node':mesh['gauge_node'],
                         'center_node':mesh['center_node']},
                'scope':'axial mesh sensitivity, elastic cohesive model; no delamination',
                'source':'Abaqus ODB, not synthetic data'
            }
            jout=summarydir/(JOB+'_summary.json')
            jout.write_text(json.dumps(summary,indent=2))
            print('SAVED:',path,'and',jout)
    finally:
        odb.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=('selftest','inspect','extract'),required=True)
    p.add_argument('--root',default='.')
    a=p.parse_args();root=Path(a.root).expanduser().resolve()
    if a.stage=='selftest':
        inp=root/'H5C9I_D10E_MODELS'/(JOB+'.inp')
        mesh=parse_input(inp)
        print('SELFTEST PASS: beam nodes',len(mesh['beam_nodes']),'ply elements',len(mesh['ply_elems']),
              'center node',mesh['center_node'],'gauge node',mesh['gauge_node'],
              'RP labels',mesh['rp_labels'])
        return
    extract(root,write=a.stage=='extract')

if __name__=='__main__':main()
