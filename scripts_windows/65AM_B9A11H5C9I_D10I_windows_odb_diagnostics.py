from __future__ import print_function
import argparse
import bisect
import csv
import json
import math
import re
from pathlib import Path

STEP_NAME = 'D10D_ELASTIC_CONTACT'
ROLES = ('left', 'load', 'right')
ENERGIES = ('ALLIE', 'ALLAE', 'ALLSE', 'ALLWK', 'ALLCD', 'ALLKE')


def locations(root, nx):
    if nx not in (96, 144, 192):
        raise ValueError('Supported analytical models: nx96, nx144, nx192')
    tag = 'H5C9I_D10H' if nx == 192 else 'H5C9I_D10G'
    job = '%s_nx%d_analytic_050' % (tag, nx)
    return (tag, job, root / (tag + '_MODELS') / (job + '.inp'),
            root / 'results' / tag / 'solver' / (job + '.odb'))


def read_input(path, nx):
    if not path.is_file():
        raise RuntimeError('Missing input: ' + str(path))
    lines = path.read_text(errors='replace').splitlines()
    nodes = {}
    in_first_nodes = False
    first_block_finished = False
    rps = {}
    for i, raw in enumerate(lines):
        s = raw.strip()
        if not s or s.startswith('**'):
            continue
        if s.startswith('*'):
            if s.upper() == '*NODE' and not first_block_finished:
                in_first_nodes = True
                continue
            if in_first_nodes:
                first_block_finished = True
            in_first_nodes = False
            m = re.match(r'^\*NSET,\s*NSET=(RP_LEFT|RP_LOAD|RP_RIGHT)\s*$', s, re.I)
            if m:
                j = i+1
                while j < len(lines) and (not lines[j].strip() or lines[j].strip().startswith('**')):
                    j += 1
                rps[m.group(1).lower().split('_')[1]] = int(lines[j].split(',')[0])
            continue
        if in_first_nodes:
            values = [v.strip() for v in s.split(',')]
            if len(values) != 4:
                raise RuntimeError('Bad beam-node row ' + s)
            nodes[int(values[0])] = tuple(float(v) for v in values[1:])
    if len(nodes) != (nx+1)*90 or set(rps) != set(ROLES):
        raise RuntimeError('Node counts/RP names do not match analytic model: %d %s' % (len(nodes), rps))
    upper = '\n'.join(lines).upper()
    if 'TYPE=CYLINDER' not in upper or '*DAMAGE' in upper or 'RP_LOAD, 2, 2, -0.05' not in upper:
        raise RuntimeError('Unexpected contact, load, or active damage')
    # The model uses 24 x 4 x 8 mm, including the same out-of-plane gauge.
    return nodes, rps


def role_from_field(field_name, xyz):
    name = field_name.upper()
    for role in ROLES:
        if 'SURF_' + role.upper() in name:
            return role
    x, y, z = xyz
    if abs(y-4.0) < 1e-7:
        return 'load'
    if abs(y) < 1e-7:
        return 'left' if x < 12 else 'right'
    return None


def frame_pressure(frame, nodes):
    grouped = {r: {} for r in ROLES}
    contact_fields = []
    for name in frame.fieldOutputs.keys():
        if not str(name).upper().startswith('CPRESS'):
            continue
        contact_fields.append(str(name))
        field = frame.fieldOutputs[name]
        for value in field.values:
            nid = getattr(value, 'nodeLabel', None)
            if nid not in nodes:
                continue
            try:
                press = float(value.data)
            except (ValueError, TypeError, OverflowError):
                continue
            if not math.isfinite(press) or press <= 0.0 or press > 1e15:
                continue
            role = role_from_field(str(name), nodes[nid])
            if role is not None:
                grouped[role][nid] = max(press, grouped[role].get(nid, 0.0))
    out = {}
    for role in ROLES:
        g = grouped[role]
        xs = [nodes[nid][0] for nid in g]
        wsum = sum(g.values())
        out[role+'_positive_CPRESS_nodes'] = len(g)
        out[role+'_peak_CPRESS_MPa'] = max(g.values()) if g else 0.0
        out[role+'_x_min_mm'] = min(xs) if xs else ''
        out[role+'_x_max_mm'] = max(xs) if xs else ''
        out[role+'_x_pressure_centroid_mm'] = sum(nodes[n][0]*p for n,p in g.items())/wsum if wsum else ''
    return out, contact_fields


def energy_region(step):
    ranked = []
    for name in step.historyRegions.keys():
        region = step.historyRegions[name]
        names = set(region.historyOutputs.keys())
        score = len(names.intersection(ENERGIES))
        if score:
            ranked.append((score, str(name), region))
    if not ranked:
        return None, None
    ranked.sort(key=lambda t: t[0], reverse=True)
    return ranked[0][1], ranked[0][2]


def history_at(region, key, t):
    if region is None or key not in region.historyOutputs:
        return ''
    samples = region.historyOutputs[key].data
    if not samples:
        return ''
    times = [float(z[0]) for z in samples]
    j = bisect.bisect_left(times, t)
    choices = [k for k in (j-1,j) if 0 <= k < len(times)]
    if not choices:
        return ''
    k = min(choices, key=lambda v:abs(times[v]-t))
    # Field and history output are requested once per increment.
    if abs(times[k]-t) > 2e-4:
        return ''
    return float(samples[k][1])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError('Cannot save empty rows')
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(root, nx, stage):
    from odbAccess import openOdb
    tag, job, inp, odbpath = locations(root, nx)
    nodes, rps = read_input(inp, nx)
    if not odbpath.is_file():
        raise RuntimeError('Missing ODB: ' + str(odbpath))
    odb = openOdb(path=str(odbpath), readOnly=True)
    try:
        if STEP_NAME not in odb.steps:
            raise RuntimeError('Expected step ' + STEP_NAME)
        step = odb.steps[STEP_NAME]
        frames = step.frames
        ername, er = energy_region(step)
        if not frames:
            raise RuntimeError('No ODB frames')
        if stage == 'inspect':
            print('INSPECT:',job,'frames',len(frames),'end',float(frames[-1].frameValue))
            print('Contact fields:',[str(k) for k in frames[-1].fieldOutputs.keys() if str(k).upper().startswith('CPRESS')])
            print('Energy region:',ername,'keys',list(er.historyOutputs.keys()) if er else [])
            return
        if abs(float(frames[-1].frameValue)-1) > 1e-5:
            raise RuntimeError('ODB incomplete (frameValue != 1): ' + job)
        gauge = nx+1  # beam x=24, y=0, z=8
        rows=[]
        for frame in frames:
            udata = {}
            for value in frame.fieldOutputs['U'].values:
                if value.nodeLabel in nodes:
                    udata[value.nodeLabel] = value.data
            rdata = {}
            for value in frame.fieldOutputs['RF'].values:
                if value.nodeLabel in rps.values() or value.nodeLabel == gauge:
                    rdata[value.nodeLabel] = value.data
            if any(rps[k] not in rdata for k in ROLES):
                raise RuntimeError('RP RF missing at frame time %.8g'%float(frame.frameValue))
            if rps['load'] not in {v.nodeLabel for v in frame.fieldOutputs['U'].values}:
                raise RuntimeError('RP load displacement missing')
            loadu = next(float(v.data[1]) for v in frame.fieldOutputs['U'].values if v.nodeLabel == rps['load'])
            rfs = {k:float(rdata[rps[k]][1]) for k in ROLES}
            maximum_n = max(udata, key=lambda n:abs(float(udata[n][2])))
            contact, names = frame_pressure(frame, nodes)
            t = float(frame.frameValue)
            row = {'step_time':t,'U2_load_mm':loadu,'RF2_load_N':rfs['load'],
                   'RF2_left_N':rfs['left'],'RF2_right_N':rfs['right'],
                   'RF2_balance_N':sum(rfs.values()),
                   'RF2_balance_pct':100*abs(sum(rfs.values()))/max(abs(rfs['load']),1e-9),
                   'max_abs_U3_beam_mm':abs(float(udata[maximum_n][2])),
                   'U3_max_node':maximum_n,'U3_max_x_mm':nodes[maximum_n][0],
                   'U3_max_y_mm':nodes[maximum_n][1], 'U3_max_z_mm':nodes[maximum_n][2],
                   'U3_max_signed_mm':float(udata[maximum_n][2]),
                   'RF3_gauge_N':float(rdata[gauge][2]) if gauge in rdata else ''}
            row.update(contact)
            for en in ENERGIES:
                row[en] = history_at(er, en, t)
            if row['ALLAE'] != '' and row['ALLIE'] != '' and abs(row['ALLIE']) > 1e-12:
                row['artificial_energy_over_internal_pct'] = 100.*abs(row['ALLAE'])/abs(row['ALLIE'])
            else:
                row['artificial_energy_over_internal_pct'] = ''
            rows.append(row)
        out=root/'results'/'H5C9I_D10I'
        write_csv(out/'csv'/('D10I_nx%d_frame_diagnostics.csv'%nx),rows)
        drops=[]
        for prev,nxt in zip(rows[:-1],rows[1:]):
            dF=abs(nxt['RF2_load_N'])-abs(prev['RF2_load_N'])
            if dF < -1e-6:
                drops.append({'u_mm':abs(nxt['U2_load_mm']),'delta_force_N':dF,'time':nxt['step_time']})
        largest=max(rows,key=lambda r:r['max_abs_U3_beam_mm'])
        audit={'source':'Actual Abaqus ODB, no new solve','job':job,'nx':nx,'frames':len(rows),
               'final_reaction_N':abs(rows[-1]['RF2_load_N']),
               'force_decrease_count':len(drops),'largest_force_drop_increment':min(drops,key=lambda d:d['delta_force_N']) if drops else None,
               'max_U3_event':{'u_mm':abs(largest['U2_load_mm']), 'U3_mm':largest['max_abs_U3_beam_mm'],
                               'node':largest['U3_max_node'], 'xyz_mm':[largest['U3_max_x_mm'],largest['U3_max_y_mm'],largest['U3_max_z_mm']]},
               'energy_region':ername,'captured_energy_names':[k for k in ENERGIES if rows[-1][k] != ''],
               'contact_fields_final':names,
               'note':'Contact CPRESS count/centroid are node-based diagnostics, not integrated roller reaction forces.'}
        dest=out/'summaries'/('D10I_nx%d_ODB_audit.json'%nx)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(audit,indent=2))
        print('EXTRACT PASS:',job,'drops',len(drops),'largest U3',largest['max_abs_U3_beam_mm'],
              'energy',audit['captured_energy_names'])
    finally:
        odb.close()


def main():
    a=argparse.ArgumentParser()
    a.add_argument('--stage',required=True,choices=['selftest','inspect','extract'])
    a.add_argument('--root',default='.')
    a.add_argument('--models',default='192')
    args=a.parse_args()
    root=Path(args.root).resolve()
    nxs=[int(x.strip()) for x in args.models.split(',') if x.strip()]
    if not nxs or any(n not in (96,144,192) for n in nxs):
        raise RuntimeError('Use --models 192 or --models 96,144,192')
    for nx in nxs:
        tag,job,inp,odb=locations(root,nx)
        nodes,rps=read_input(inp,nx)
        if args.stage=='selftest':
            print('SELFTEST PASS:',job,'beam nodes',len(nodes),'RPs',rps,'ODB found',odb.is_file())
        else:
            analyze(root,nx,args.stage)

if __name__=='__main__':
    main()
