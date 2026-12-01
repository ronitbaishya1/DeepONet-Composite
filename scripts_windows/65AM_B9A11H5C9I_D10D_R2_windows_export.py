from __future__ import print_function
import argparse
import csv
import json
import re
from pathlib import Path

JOB = 'H5C9I_D10D_R2_n2s_gauge_probe'
STEP = 'D10D_ELASTIC_CONTACT'
ROLES = ('RP_LEFT', 'RP_LOAD', 'RP_RIGHT')


def labels_from_inp(path):
    lines = path.read_text(errors='replace').splitlines()
    role_labels = {}
    nmin_roller = None
    for i, line in enumerate(lines):
        if line.strip().upper() == '*ELEMENT, TYPE=R3D4' and nmin_roller is None:
            # The first rigid roller *NODE section begins just before this block.
            pass
        m = re.match(r'^\*NSET\s*,\s*NSET\s*=\s*(RP_(?:LEFT|LOAD|RIGHT))\s*$', line, re.I)
        if m:
            vals = []
            for following in lines[i+1:]:
                if following.lstrip().startswith('*'):
                    break
                vals.extend(int(x.strip()) for x in following.split(',') if x.strip())
            if len(vals) != 1:
                raise RuntimeError('Bad reference-point set in input: '+line)
            role_labels[m.group(1).upper()] = vals[0]
    if set(role_labels) != set(ROLES) or len(set(role_labels.values())) != 3:
        raise RuntimeError('Missing or duplicate reference-point labels: %s' % role_labels)
    # In this generated model, the first roller node is explicitly 4411.
    if '4411,' not in '\n'.join(lines):
        raise RuntimeError('Expected original beam/roller node numbering was changed; refuse to export')
    return role_labels


def reference_region(odb, label):
    matches = []
    for name in odb.rootAssembly.nodeSets.keys():
        if 'REFERENCE_POINT' in str(name).upper() and re.search(r'(?<!\d)'+str(label)+r'\s*$', str(name)):
            matches.append((str(name), odb.rootAssembly.nodeSets[name]))
    if len(matches) != 1:
        raise RuntimeError('Ambiguous RP node %s: %s' % (label, [v[0] for v in matches]))
    return matches[0]


def rp_component(field, region, label, component):
    vals = [v for v in field.getSubset(region=region).values if v.nodeLabel == label]
    if len(vals) != 1:
        raise RuntimeError('RP node %s not uniquely present in ODB field' % label)
    return float(vals[0].data[component])


def nodal_component(field, label, component):
    vals = [v for v in field.values if v.nodeLabel == label]
    if len(vals) != 1:
        raise RuntimeError('Beam node %s not uniquely present in nodal field (%d found)' % (label,len(vals)))
    return float(vals[0].data[component])


def pressure(frame):
    vals=[]
    for name in frame.fieldOutputs.keys():
        if not str(name).strip().upper().startswith('CPRESS'):
            continue
        for entry in frame.fieldOutputs[name].values:
            try:
                p=float(entry.data)
                if 0 <= p < 1e20:vals.append(p)
            except (ValueError,TypeError):
                continue
    return max(vals) if vals else 0.0


def run(root, stage):
    from odbAccess import openOdb
    inp=root/'H5C9I_D10D_R2_MODELS'/(JOB+'.inp')
    result=root/'results'/'H5C9I_D10D_R2'
    solver=result/'solver'
    csv_dir=result/'csv'
    summ=result/'summaries'
    for folder in (csv_dir,summ):folder.mkdir(parents=True,exist_ok=True)
    path=solver/(JOB+'.odb')
    sta=solver/(JOB+'.sta')
    if not inp.exists():raise RuntimeError('Missing '+str(inp))
    if not path.exists():raise RuntimeError('Missing '+str(path))
    if not sta.exists() or 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='replace').upper():
        raise RuntimeError('Abaqus job did not complete successfully; inspect .msg and .sta')
    labels=labels_from_inp(inp)
    odb=openOdb(str(path),readOnly=True)
    try:
        if STEP not in odb.steps:raise RuntimeError('Missing expected step '+STEP)
        regs={r:reference_region(odb,labels[r]) for r in ROLES}
        frames=odb.steps[STEP].frames
        rows=[]
        for frame in frames:
            fields=frame.fieldOutputs
            if 'U' not in fields or 'RF' not in fields:raise RuntimeError('Missing U/RF fields')
            U,RF=fields['U'],fields['RF']
            row={'step_time':float(frame.frameValue)}
            for role in ROLES:
                label=labels[role];region=regs[role][1]
                row[role+'_U2_mm']=rp_component(U,region,label,1)
                row[role+'_RF2_N']=rp_component(RF,region,label,1)
            row['RF2_sum_N']=sum(row[r+'_RF2_N'] for r in ROLES)
            row['max_CPRESS_MPa']=pressure(frame)
            row['U2_node25_mm']=nodal_component(U,25,1)
            row['U3_node25_mm']=nodal_component(U,25,2)
            row['U3_node49_mm']=nodal_component(U,49,2)
            row['RF3_gauge_node49_N']=nodal_component(RF,49,2)
            # Beam nodes are 1..4410 in the unchanged input.
            row['max_abs_U3_beam_mm']=max(abs(float(v.data[2])) for v in U.values if 1<=v.nodeLabel<=4410)
            rows.append(row)
        if len(rows)<2:raise RuntimeError('Missing frames')
        if abs(rows[-1]['RP_LOAD_U2_mm']+0.005)>0.0001:
            raise RuntimeError('Unexpected final load displacement (not -0.005mm); refuse to export')
        print('JOB:',JOB,'frames=',len(rows),'U2=',rows[-1]['RP_LOAD_U2_mm'], 'RF2=', rows[-1]['RP_LOAD_RF2_N'])
        print('CONTACT:',rows[-1]['max_CPRESS_MPa'],'MPa; U3 max:',rows[-1]['max_abs_U3_beam_mm'], 'gauge RF3:',rows[-1]['RF3_gauge_node49_N'])
        if stage=='extract':
            dest=csv_dir/(JOB+'_audit.csv')
            with dest.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
                writer.writeheader();writer.writerows(rows)
            info={'job':JOB,'frames':len(rows),'final':rows[-1], 'RP_labels':labels,
                  'description':'Minimal U3 gauge test on beam node 49, compare against unchanged R1 N2S probe'}
            (summ/'D10D_R2_export_summary.json').write_text(json.dumps(info,indent=2))
            print('SAVED:',dest)
    finally:odb.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['selftest','inspect','extract'],required=True)
    p.add_argument('--root',default='.')
    a=p.parse_args()
    if a.stage=='selftest':
        assert JOB.endswith('_n2s_gauge_probe')
        assert 'RP_LOAD' in ROLES
        print('SELFTEST PASS')
    else:
        run(Path(a.root).resolve(),a.stage)

if __name__=='__main__':main()
