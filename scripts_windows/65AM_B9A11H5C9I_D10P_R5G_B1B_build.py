"""Build the fixed-geometry K11 exterior displacement perturbation decks."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

STAGE = 'H5C9I_D10P_R5G_B1B'
BASE = 'H5C9I_D10P_R5G_B1A_K11_EXTERIOR_DIRICHLET_045_CONTACT_FIXED'
AMPLITUDE = re.compile(
    r'(?m)^(\*AMPLITUDE, NAME=R5GB1_N(\d+)_U([123])[^\n]*\n)([^*]+)'
)


def read_handoff(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    labels = sorted({int(row['node_label']) for row in rows})
    if len(labels) != 300 or len(rows) != 52 * len(labels):
        raise ValueError('Expected 52 frames and 300 cut nodes in K11 handoff')
    rows.sort(key=lambda row: (int(row['frame']), int(row['node_label'])))
    times, values = [], []
    for frame in range(52):
        batch = rows[frame * 300:(frame + 1) * 300]
        if [(int(r['frame']), int(r['node_label'])) for r in batch] != [
            (frame, n) for n in labels
        ]:
            raise ValueError('Invalid frame/node pairing in K11 handoff')
        times.append(float(batch[0]['time_s']))
        if any(float(row['time_s']) != times[-1] for row in batch):
            raise ValueError('Inconsistent time within handoff frame')
        values.append([[float(row[f'U{i}_mm']) for i in (1, 2, 3)] for row in batch])
    times = np.asarray(times)
    u = np.asarray(values)
    if (not np.isfinite(u).all() or not np.isfinite(times).all()
            or times[0] != 0 or np.any(np.diff(times) <= 0)
            or not np.isclose(times[-1], 0.0255, rtol=0, atol=1.e-6)):
        raise ValueError('Invalid K11 handoff values or time range')
    return labels, times, u


def write_identical(path, value):
    if path.exists() and path.read_text() != value:
        raise FileExistsError(f'Existing file differs: {path}')
    if not path.exists():
        path.write_text(value)


def build(root, destination, amplitude):
    source = root / 'H5C9I_D10P_R5G_B1A_MODELS' / (BASE + '.inp')
    handoff = root / 'results' / 'H5C9I_D10P_R5G_A' / 'handoff' / 'R5G_A_K11_XY_AFFINE_U.csv'
    deck = source.read_text()
    if 'SURF_RIGHT, BEAM_BOTTOM_RIGHT\n' not in deck or 'SURF_RIGHT, BEAM_BOTTOM\n' in deck:
        raise ValueError('The B1A input must be the corrected K11 exterior deck')
    labels, times, u = read_handoff(handoff)
    label_index = {label: i for i, label in enumerate(labels)}
    required = {(n, i) for n in labels for i in range(3)}
    found = set()
    for match in AMPLITUDE.finditer(deck):
        node, dof = int(match[2]), int(match[3]) - 1
        if (node, dof) in found or (node, dof) not in required:
            raise ValueError('Unexpected amplitude node or DOF in B1A input')
        table = np.array([float(v) for v in match[4].replace('\n', ',').split(',')
                          if v.strip()]).reshape(-1, 2)
        if (table.shape != (52, 2) or not np.allclose(table[:, 0], times, atol=2.e-12, rtol=0)
                or not np.allclose(table[:, 1], u[:, label_index[node], dof], atol=2.e-12, rtol=0)):
            raise ValueError(f'B1A input disagrees with K11 handoff at node {node}, DOF {dof + 1}')
        found.add((node, dof))
    if found != required:
        raise ValueError('Missing B1A cut amplitudes')
    trace = u.reshape(len(times), -1)
    _, singular, modes = np.linalg.svd(trace - trace.mean(axis=0), full_matrices=False)
    rms_scale = np.sqrt(len(labels))
    basis = modes[:2].copy()
    for mode in basis:
        if mode[np.argmax(np.abs(mode))] < 0.:
            mode *= -1.
    # Smooth from zero displacement, velocity and acceleration at the start.
    tau = times / times[-1]
    envelope = tau**3 * (10. + tau * (-15. + 6. * tau))
    models = destination / (STAGE + '_MODELS')
    models.mkdir(parents=True, exist_ok=True)
    jobs = []
    for index, mode in enumerate(basis, start=1):
        for sign, label in ((1, 'PLUS'), (-1, 'MINUS')):
            job = f'R5GB1B_K11_M{index}_{label}'
            du = sign * amplitude * rms_scale * envelope[:, None] * mode[None, :]
            perturbed = (trace + du).reshape(u.shape)

            def change(match):
                n, dof = label_index[int(match[2])], int(match[3]) - 1
                pairs = [f'{t:.12g}, {value:.14g}' for t, value in zip(times, perturbed[:, n, dof])]
                return match[1] + '\n'.join(', '.join(pairs[i:i + 4])
                                              for i in range(0, len(pairs), 4)) + '\n'

            changed, count = AMPLITUDE.subn(change, deck)
            if count != 900:
                raise ValueError(f'{job}: expected 900 modified amplitudes, got {count}')
            write_identical(models / (job + '.inp'), changed)
            jobs.append(dict(job=job, mode=index, sign=sign))

    manifest = {
        'stage': STAGE, 'case': 'K11', 'baseline_job': BASE, 'jobs': jobs,
        'dof_order': 'ascending node labels, U1/U2/U3 within each node',
        'node_labels': labels, 'frame_times_s': times.tolist(),
        'basis_rows': basis.tolist(), 'envelope': envelope.tolist(),
        'end_probe_rms_mm': amplitude,
        'mode_snapshot_energy_fractions': ((singular[:2]**2) / (singular**2).sum()).tolist(),
        'basis_source': 'Centered nominal K11 B1A affine trace, for a K11 directional pilot',
        'baseline_deck_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    write_identical(models / 'R5GB1B_K11_plan.json', json.dumps(manifest, indent=2) + '\n')
    print(f'Wrote {len(jobs)} perturbation decks to {models}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--destination', type=Path, default=Path('.'))
    parser.add_argument('--rms-mm', type=float, default=0.0004)
    args = parser.parse_args()
    if not np.isfinite(args.rms_mm) or args.rms_mm <= 0:
        parser.error('--rms-mm must be finite and positive')
    build(args.root.resolve(), args.destination.resolve(), args.rms_mm)
