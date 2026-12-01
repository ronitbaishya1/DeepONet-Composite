"""Export the K11 R5G-B2B cut displacement/reaction histories with Abaqus Python."""
import argparse
import csv
import json
import hashlib
import math
import os
from pathlib import Path
from collections import defaultdict

STAGE = 'H5C9I_D10P_R5G_B2B'


def vector(field, nodes):
    result = {}
    for value in field.values:
        n = getattr(value, 'nodeLabel', None)
        if n not in nodes:
            continue
        if n in result:
            raise ValueError(f'Duplicate ODB node label {n}')
        data = value.dataDouble if str(value.precision) == 'DOUBLE_PRECISION' else value.data
        v = tuple(float(x) for x in data)
        if len(v) != 3 or not all(math.isfinite(x) for x in v):
            raise ValueError(f'Invalid nodal value for {field.name} at {n}')
        result[n] = v
    if result.keys() != nodes:
        raise ValueError(f'Incomplete {field.name} for the cut nodes')
    return result


def cohesive_last_frame(frame, labels):
    field = frame.fieldOutputs['S']
    names = tuple(str(name).upper() for name in field.componentLabels)
    wanted = ('S33', 'S13', 'S23')
    rows = defaultdict(list)
    for value in field.values:
        n = getattr(value, 'elementLabel', None)
        if n not in labels:
            continue
        data = value.dataDouble if str(value.precision) == 'DOUBLE_PRECISION' else value.data
        data = tuple(float(x) for x in data)
        if len(data) == 3:
            if set(wanted).issubset(names):
                sn, st, ss = (data[names.index(k)] for k in wanted)
            else:
                # Cohesive stress ordering used in the verified R5G-A extraction.
                sn, st, ss = data
        else:
            sn, st, ss = (data[names.index(k)] for k in wanted)
        if not all(math.isfinite(x) for x in (sn, st, ss)):
            raise ValueError(f'Invalid cohesive stresses for element {n}')
        q = (max(sn, 0.)/20.)**2 + (st/8.)**2 + (ss/8.)**2
        rows[n].append((sn, st, ss, q))
    if rows.keys() != labels:
        raise ValueError('Incomplete cohesive output at the local final frame')
    for n, values in sorted(rows.items()):
        averaged = [sum(record[i] for record in values) / len(values) for i in range(3)]
        yield n, *averaged, max(record[3] for record in values)


def export(run, manifest, out):
    from odbAccess import openOdb

    job = run['job']
    sta = out / 'solver' / (job + '.sta')
    status = sta.read_text(errors='replace').upper()
    if 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' not in status or '***ERROR' in status:
        raise RuntimeError(f'The Abaqus solve for {job} must complete first')
    domains = manifest['required_solver_domains']
    if f'DECOMPOSED INTO {domains} DOMAINS' not in status:
        raise RuntimeError(f'{job}: expected a {domains}-domain solve in {sta}')
    if 'SINGLE PRECISION PACKAGE AND EXPLICIT EXECUTABLES' not in status:
        raise RuntimeError(f'{job}: expected the reference single-precision solver setup')
    odb = openOdb(path=str(out / 'solver' / (job + '.odb')), readOnly=True)
    labels = manifest['node_labels']
    nodes = set(labels)
    expected = manifest['frame_times_s']
    destination = out / 'csv' / (job + '_cut_RF_U.csv')
    pending = destination.with_suffix('.tmp')
    try:
        if len(odb.steps) != 1 or run['step'] not in odb.steps:
            raise RuntimeError(f'Unexpected analysis step in {job}')
        frames = odb.steps[run['step']].frames
        if len(frames) != len(expected):
            raise RuntimeError(f'{job}: expected {len(expected)} frames, got {len(frames)}')
        with pending.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['frame', 'time_s', 'node_label', 'U1_mm', 'U2_mm', 'U3_mm',
                             'RF1_N', 'RF2_N', 'RF3_N'])
            for i, frame in enumerate(frames):
                t = float(frame.frameValue)
                if not math.isfinite(t) or abs(t - expected[i]) > 2.e-7:
                    raise RuntimeError(f'{job}: frame {i} time differs from the paired reference')
                u = vector(frame.fieldOutputs['U'], nodes)
                f = vector(frame.fieldOutputs['RF'], nodes)
                writer.writerows((i, t, n, *u[n], *f[n]) for n in labels)
        if run['role'] == 'LOCAL':
            stress_path = out / 'csv' / (job + '_cohesive_end.csv')
            stress_rows = list(cohesive_last_frame(frames[-1], set(manifest['local_cohesive_elements'])))
            with stress_path.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['element_label','S33_MPa','S13_MPa','S23_MPa','Q_max_ip'])
                writer.writerows(stress_rows)
        os.replace(pending, destination)
    finally:
        odb.close()
        if pending.exists():
            pending.unlink()
    print(f'EXPORTED {job}: {len(expected)} frames, {len(labels)} nodes')


def main(root, job):
    models = root / (STAGE + '_MODELS')
    out = root / 'results' / STAGE
    plan = models / 'R5GB2B_K11_plan.json'
    manifest = json.loads(plan.read_text())
    runs = [run for run in manifest['jobs'] if job is None or run['job'] == job]
    if not runs:
        raise ValueError(f'Unknown paired job {job}')
    for run in runs:
        deck = models / (run['job'] + '.inp')
        if hashlib.sha256(deck.read_bytes().replace(b'\r\n',b'\n')).hexdigest() != run['input_sha256']:
            raise ValueError(f'Input deck differs from the plan: {deck}')
    (out / 'csv').mkdir(parents=True, exist_ok=True)
    for run in runs:
        export(run, manifest, out)
    (out / 'R5GB2B_K11_plan.json').write_text(plan.read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--job')
    args = parser.parse_args()
    main(args.root.resolve(), args.job)
