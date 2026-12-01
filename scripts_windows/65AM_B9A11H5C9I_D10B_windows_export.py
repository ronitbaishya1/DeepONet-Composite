from __future__ import print_function
import argparse
import csv
import json
import re
from pathlib import Path

JOBS = [
    'H5C9I_D10B_nx48_roller_elastic',
    'H5C9I_D10B_nx96_roller_elastic',
]
STEP = 'D10B_ELASTIC_ROLLER'


def ref_labels_from_inp(path):
    lines = path.read_text(errors='replace').splitlines()
    labels = {}
    wanted = ('RP_LEFT', 'RP_LOAD', 'RP_RIGHT')
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line.upper().startswith('*NSET,'):
            continue
        m = re.search(r'(?:^|,)\s*NSET\s*=\s*([^,\s]+)', line, re.I)
        if not m or m.group(1).upper() not in wanted:
            continue
        name = m.group(1).upper()
        values = []
        for following in lines[i + 1:]:
            clean = following.strip()
            if clean.startswith('*'):
                break
            for item in clean.split(','):
                item = item.strip()
                if item:
                    try:
                        values.append(int(item))
                    except ValueError:
                        raise RuntimeError('Non-numeric label in %s: %s' % (name, item))
        if len(values) != 1:
            raise RuntimeError('%s must define exactly one reference node; got %s' % (name, values))
        labels[name] = values[0]
    missing = [x for x in wanted if x not in labels]
    if missing:
        raise RuntimeError('Missing reference-point sets in %s: %s' % (str(path), missing))
    if len(set(labels.values())) != 3:
        raise RuntimeError('Duplicate reference node labels: %s' % labels)
    return labels


def prescribed_load_u3(path):
    lines = path.read_text(errors='replace').splitlines()
    in_step = False
    in_bc = False
    found = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith('**'):
            continue
        if line.startswith('*'):
            if line.upper().startswith('*STEP'):
                in_step = STEP in line.upper()
            if line.upper().startswith('*END STEP'):
                in_step = False
            in_bc = in_step and line.upper().startswith('*BOUNDARY')
            continue
        if in_bc:
            vals = [x.strip() for x in line.split(',')]
            if len(vals) >= 4 and vals[0].upper() == 'RP_LOAD':
                if int(vals[1]) <= 3 <= int(vals[2]):
                    found.append(float(vals[3]))
    if len(found) != 1 or abs(found[0]) < 1e-12:
        raise RuntimeError('Expected one nonzero imposed RP_LOAD U3 in %s; got %s' % (path, found))
    return found[0]


def candidate_regions(odb, label):
    assembly = odb.rootAssembly
    possible = []
    scopes = [('assembly', assembly.nodeSets)]
    for name in assembly.instances.keys():
        scopes.append(('instance:' + str(name), assembly.instances[name].nodeSets))
    for scope, sets in scopes:
        for name in sets.keys():
            clean = str(name).strip().upper()
            is_explicit = clean in ('RP_LOAD', 'RP_LEFT', 'RP_RIGHT')
            is_generated = ('REFERENCE_POINT' in clean and re.search(r'(?<!\d)%d\s*$' % label, clean))
            if is_explicit or is_generated:
                possible.append((scope, str(name), sets[name]))
    return possible


def node_component(field, region, expected_label, component):
    vals = list(field.getSubset(region=region).values)
    matches = [v for v in vals if int(v.nodeLabel) == int(expected_label)]
    if len(matches) != 1:
        raise RuntimeError('Expected exactly one node %d in reference region; found %d' % (expected_label, len(matches)))
    if len(matches[0].data) <= component:
        raise RuntimeError('Field component index %d is unavailable at reference node %d' % (component, expected_label))
    return float(matches[0].data[component])


def find_load_region(odb, label, frame):
    candidates = []
    if 'U' not in frame.fieldOutputs:
        raise RuntimeError('Final frame has no U field output; cannot validate reference point')
    for scope, name, region in candidate_regions(odb, label):
        try:
            u = node_component(frame.fieldOutputs['U'], region, label, 2)
        except (KeyError, ValueError, RuntimeError, IndexError):
            continue
        candidates.append((scope, name, region, u))
    # Prefer Abaqus's generated, label-specific set; avoid silently choosing another RP.
    specific = [x for x in candidates if 'REFERENCE_POINT' in x[1].upper()]
    if specific:
        candidates = specific
    if len(candidates) != 1:
        inv = list(odb.rootAssembly.nodeSets.keys())
        raise RuntimeError('Unable to uniquely identify RP_LOAD label %d. Candidates %s; assembly sets %s' %
                           (label, [(x[0], x[1], x[3]) for x in candidates], inv))
    return candidates[0]


def report_all_rps(odb, frame, labels):
    print('Assembly NSET inventory:', list(odb.rootAssembly.nodeSets.keys()))
    for role in ('RP_LEFT', 'RP_LOAD', 'RP_RIGHT'):
        label = labels[role]
        matches = []
        for scope, name, region in candidate_regions(odb, label):
            try:
                u = node_component(frame.fieldOutputs['U'], region, label, 2)
                rf = node_component(frame.fieldOutputs['RF'], region, label, 2)
                matches.append((scope, name, u, rf))
            except (KeyError, ValueError, RuntimeError, IndexError):
                pass
        print('  %s label=%d: %s' % (role, label, matches))


def run(root, stage):
    solver = root / 'results' / 'H5C9I_D10B' / 'solver'
    models = root / 'H5C9I_D10B_MODELS'
    csv_dir = root / 'results' / 'H5C9I_D10B' / 'csv'
    summary_dir = root / 'results' / 'H5C9I_D10B' / 'summaries'
    csv_dir.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    from odbAccess import openOdb
    for name in JOBS:
        inp = models / (name + '.inp')
        if not inp.is_file():
            raise RuntimeError('Missing model input: %s' % inp)
        rp_labels = ref_labels_from_inp(inp)
        expected_u3 = prescribed_load_u3(inp)
        odb_path = solver / (name + '.odb')
        if not odb_path.is_file():
            fallback = models / (name + '.odb')
            if fallback.is_file():
                odb_path = fallback
            else:
                raise RuntimeError('No ODB for %s in %s or %s' % (name, solver, models))
        sta = odb_path.with_suffix('.sta')
        if not sta.is_file() or 'COMPLETED SUCCESSFULLY' not in sta.read_text(errors='replace').upper():
            raise RuntimeError('Cannot verify successful job completion: %s' % sta)
        odb = openOdb(str(odb_path), readOnly=True)
        try:
            if STEP not in odb.steps:
                raise RuntimeError('Missing step %s in %s' % (STEP, name))
            frames = odb.steps[STEP].frames
            if len(frames) < 2:
                raise RuntimeError('Not enough analysis frames in %s' % name)
            final = frames[-1]
            if 'U' not in final.fieldOutputs or 'RF' not in final.fieldOutputs:
                raise RuntimeError('Final frame missing U or RF field output in %s' % name)
            print('\nJOB:', name, 'Frames:', len(frames))
            print('Input RP labels:', rp_labels, 'Prescribed U3:', expected_u3)
            report_all_rps(odb, final, rp_labels)
            scope, setname, region, final_u3 = find_load_region(odb, rp_labels['RP_LOAD'], final)
            tolerance = max(abs(expected_u3) * 0.01, 0.0005)
            if abs(final_u3 - expected_u3) > tolerance:
                raise RuntimeError('RP_LOAD set %s (label %d) U3=%.8g but prescribed U3=%.8g. Refusing export.' %
                                   (setname, rp_labels['RP_LOAD'], final_u3, expected_u3))
            print('Verified loading point: %s / %s; final U3 = %.8g mm' % (scope, setname, final_u3))
            if stage == 'inspect':
                continue
            rows = []
            for fr in frames:
                if 'U' not in fr.fieldOutputs or 'RF' not in fr.fieldOutputs:
                    if fr is frames[0]:
                        print('NOTE: initial frame has no U/RF fields; skipping it.')
                        continue
                    raise RuntimeError('A non-initial frame is missing U/RF in %s' % name)
                u3 = node_component(fr.fieldOutputs['U'], region, rp_labels['RP_LOAD'], 2)
                rf3 = node_component(fr.fieldOutputs['RF'], region, rp_labels['RP_LOAD'], 2)
                rows.append([float(fr.frameValue), u3, rf3, abs(rf3)])
            if len(rows) < 2:
                raise RuntimeError('Too few extracted rows for %s' % name)
            path = csv_dir / (name + '_RP_history.csv')
            with path.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['step_time', 'RP_load_U3_mm', 'RP_load_RF3_N', 'abs_RP_load_RF3_N'])
                writer.writerows(rows)
            record = dict(job=name, odb=str(odb_path), input=str(inp),
                          input_rp_labels=rp_labels, odb_load_set=setname, odb_load_set_scope=scope,
                          expected_final_u3_mm=expected_u3, measured_final_u3_mm=final_u3,
                          final_reaction_force_signed_N=rows[-1][2],
                          final_reaction_force_magnitude_N=rows[-1][3],
                          frames_exported=len(rows), csv_file=str(path))
            summary = summary_dir / (name + '_export_mapping.json')
            summary.write_text(json.dumps(record, indent=2))
            print('EXPORTED:', path, '| last U3:', rows[-1][1], '| last |RF3|:', rows[-1][3])
            print('MAPPING:', summary)
        finally:
            odb.close()


def selftest():
    import tempfile
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'test.inp'
        p.write_text('*NSET, NSET=RP_LEFT\n4507\n*NSET, NSET=RP_LOAD\n4604\n*NSET, NSET=RP_RIGHT\n4701\n*STEP, NAME=D10B_ELASTIC_ROLLER\n*BOUNDARY\nRP_LOAD, 3, 3, -0.05\n*END STEP\n')
        assert ref_labels_from_inp(p)['RP_LOAD'] == 4604
        assert abs(prescribed_load_u3(p) + 0.05) < 1e-10
    class FVal:
        def __init__(self, label, data):
            self.nodeLabel = label
            self.data = data
    class FOutput:
        def __init__(self, vals):
            self.values = vals
        def getSubset(self, region):
            return FOutput([v for v in self.values if v.nodeLabel == region.label])
    class Region:
        def __init__(self, label):
            self.label = label
    region = Region(4604)
    fields = {'U': FOutput([FVal(4507, (0,0,0)), FVal(4604, (0,0,-0.05)), FVal(4701, (0,0,0))]),
              'RF': FOutput([FVal(4507, (0,0,100)), FVal(4604, (0,0,-200)), FVal(4701, (0,0,100))])}
    odb = SimpleNamespace(rootAssembly=SimpleNamespace(nodeSets={
        'REFERENCE_POINT_PART-1-1    4507': Region(4507),
        'REFERENCE_POINT_PART-1-1    4604': region,
        'REFERENCE_POINT_PART-1-1    4701': Region(4701)}, instances={}))
    candidate = find_load_region(odb, 4604, SimpleNamespace(fieldOutputs=fields))
    assert candidate[1].strip().endswith('4604')
    assert node_component(fields['U'], region, 4604, 2) == -0.05
    assert node_component(fields['RF'], region, 4604, 2) == -200
    print('SELFTEST PASS: input RP mapping and ODB generated reference-point set resolution')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['selftest', 'inspect', 'extract'], required=True)
    p.add_argument('--root', default='.')
    a = p.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        run(Path(a.root).resolve(), a.stage)

if __name__ == '__main__':
    main()
