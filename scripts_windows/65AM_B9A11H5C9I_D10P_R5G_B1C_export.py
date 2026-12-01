"""Export the K11 R5G-B1C cut displacement/reaction histories with Abaqus Python."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

STAGE = 'H5C9I_D10P_R5G_B1C'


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
        raise RuntimeError(f'{job}: expected the B1B single-precision solver setup')
    odb = openOdb(path=str(out / 'solver' / (job + '.odb')), readOnly=True)
    labels = manifest['node_labels']
    nodes = set(labels)
    expected = manifest['frame_times_s']
    destination = out / 'csv' / (job + '_cut_RF_U.csv')
    pending = destination.with_suffix('.tmp')
    try:
        if len(odb.steps) != 1 or 'R5GB1_EXTERIOR_045' not in odb.steps:
            raise RuntimeError(f'Unexpected exterior step in {job}')
        frames = odb.steps['R5GB1_EXTERIOR_045'].frames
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
        os.replace(pending, destination)
    finally:
        odb.close()
        if pending.exists():
            pending.unlink()
    print(f'EXPORTED {job}: {len(expected)} frames, {len(labels)} nodes')


def main(root, job):
    models = root / (STAGE + '_MODELS')
    out = root / 'results' / STAGE
    plan = models / 'R5GB1C_K11_plan.json'
    manifest = json.loads(plan.read_text())
    runs = [run for run in manifest['jobs'] if job is None or run['job'] == job]
    if not runs:
        raise ValueError(f'Unknown probe job {job}')
    (out / 'csv').mkdir(parents=True, exist_ok=True)
    for run in runs:
        export(run, manifest, out)
    (out / 'R5GB1C_K11_plan.json').write_text(plan.read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--job')
    args = parser.parse_args()
    main(args.root.resolve(), args.job)
