"""Measure the K11 exterior force response in the two probed interface directions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STAGE = 'H5C9I_D10P_R5G_B1B'
BASELINE = Path('results/H5C9I_D10P_R5G_B1A/csv/R5G_B1A_K11_exterior_cut_RF_U.csv')
CHANNELS = ('U1_mm', 'U2_mm', 'U3_mm', 'RF1_N', 'RF2_N', 'RF3_N')


def load_trace(path, times, labels):
    with path.open(newline='') as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: (int(r['frame']), int(r['node_label'])))
    expected = [(frame, label) for frame in range(len(times)) for label in labels]
    if [(int(r['frame']), int(r['node_label'])) for r in rows] != expected:
        raise ValueError(f'{path.name}: invalid frame/node pairing')
    t = np.array([float(r['time_s']) for r in rows]).reshape(len(times), len(labels))
    if not np.allclose(t, times[:, None], atol=2.e-7, rtol=0):
        raise ValueError(f'{path.name}: time misalignment')
    values = np.array([[float(r[name]) for name in CHANNELS] for r in rows])
    if not np.isfinite(values).all():
        raise ValueError(f'{path.name}: nonfinite displacement or force')
    return tuple(values[:, a:b].reshape(len(times), -1) for a, b in ((0, 3), (3, 6)))


def percentage(numerator, denominator):
    return 100 * numerator / np.maximum(denominator, np.finfo(float).eps)


def audit(project):
    out = project / 'results' / STAGE
    plan = json.loads((out / 'R5GB1B_K11_plan.json').read_text())
    phi = np.array(plan['basis_rows']).T
    times = np.array(plan['frame_times_s'])
    labels = plan['node_labels']
    envelope = np.array(plan['envelope'])
    if phi.shape != (len(labels) * 3, 2) or not np.allclose(phi.T @ phi, np.eye(2), atol=1.e-10):
        raise ValueError('Invalid orthonormal K11 probe basis')
    baseline_u, baseline_f = load_trace(project / BASELINE, times, labels)
    expected_runs = {(i, sign) for i in (1, 2) for sign in (-1, 1)}
    runs = {(r['mode'], r['sign']): r['job'] for r in plan['jobs']}
    if len(plan['jobs']) != 4 or runs.keys() != expected_runs:
        raise ValueError('Expected exactly two signed probes per mode')
    traces = {key: load_trace(out / 'csv' / (job + '_cut_RF_U.csv'), times, labels)
              for key, job in runs.items()}
    du, df, u_mid, f_mid = [], [], [], []
    for i in (1, 2):
        up, fp = traces[i, 1]
        um, fm = traces[i, -1]
        du.append(0.5 * (up - um))
        df.append(0.5 * (fp - fm))
        u_mid.append(0.5 * (up + um) - baseline_u)
        f_mid.append(0.5 * (fp + fm) - baseline_f)
    du, df, u_mid, f_mid = (np.stack(v, axis=-1) for v in (du, df, u_mid, f_mid))
    measured_q = phi.T @ du
    orthogonal = du - phi @ measured_q
    nominal_step = plan['end_probe_rms_mm'] * np.sqrt(len(labels)) * envelope
    # Start-up points have vanishing perturbations and cannot resolve a tangent.
    eligible = envelope >= 0.1
    cond = np.linalg.cond(measured_q[eligible])
    if not np.isfinite(cond).all() or np.any(cond > 1.e6):
        raise ValueError('Measured perturbations do not span the two probe coordinates')
    response = np.linalg.solve(measured_q[eligible].transpose(0, 2, 1),
                               df[eligible].transpose(0, 2, 1)).transpose(0, 2, 1)
    reduced = phi.T @ response
    asymmetry = percentage(np.linalg.norm(reduced - reduced.transpose(0, 2, 1), axis=(1, 2)),
                           np.linalg.norm(reduced, axis=(1, 2)))
    leakage = percentage(np.linalg.norm(orthogonal[eligible], axis=1), np.linalg.norm(du[eligible], axis=1))
    nonlinear = percentage(np.linalg.norm(f_mid[eligible], axis=1), np.linalg.norm(df[eligible], axis=1))
    u_bias = np.linalg.norm(u_mid[eligible], axis=1) / np.sqrt(len(labels))
    force = np.linalg.norm(df[eligible], axis=1) / np.sqrt(len(labels))
    abs_step = np.linalg.norm(du[eligible], axis=1) / np.sqrt(len(labels))
    rows = []
    for j, frame in enumerate(np.flatnonzero(eligible)):
        rows.append({
            'frame': int(frame), 'time_s': times[frame], 'ramp': envelope[frame],
            'nominal_half_step_q_mm': nominal_step[frame], 'measured_q_condition': cond[j],
            **{f'K{i + 1}{k + 1}_N_per_mm': reduced[j, i, k] for i in range(2) for k in range(2)},
            'reduced_asymmetry_pct': asymmetry[j],
            **{f'mode{i + 1}_{name}': values[j, i]
               for name, values in [('orthogonal_u_pct', leakage), ('force_midpoint_pct', nonlinear),
                                    ('u_midpoint_rms_mm', u_bias), ('u_halfstep_rms_mm', abs_step),
                                    ('f_halfstep_rms_N', force)]
               for i in range(2)},
        })
    summary = {
        'scope': 'K11 two-direction exterior response along the smooth-ramped probe histories',
        'frames_analyzed': len(rows), 'final': rows[-1],
        'max_force_midpoint_pct_by_mode': nonlinear.max(axis=0).tolist(),
        'max_orthogonal_u_pct_by_mode': leakage.max(axis=0).tolist(),
        'max_measured_q_condition': float(cond.max()),
        'note': 'Force response includes contact and history; midpoint error includes bias relative to B1A.',
    }
    (out / 'summaries').mkdir(parents=True, exist_ok=True)
    (out / 'plots').mkdir(parents=True, exist_ok=True)
    with (out / 'csv' / 'R5GB1B_K11_directional_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out / 'R5GB1B_K11_directional_response.npz',
                        times_s=times[eligible], node_labels=labels, phi=phi,
                        q_halfstep_mm=measured_q[eligible], nodal_force_response_N_per_mm=response,
                        reduced_force_response_N_per_mm=reduced)
    (out / 'summaries' / 'R5GB1B_K11_decision.json').write_text(json.dumps(summary, indent=2) + '\n')

    tx = times[eligible] * 1000
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for i in range(2):
        for j in range(2):
            axes[0].plot(tx, reduced[:, i, j], label=f'K{i + 1}{j + 1}')
    axes[0].set(xlabel='Step time (ms)', ylabel='Projected force response (N/mm)')
    axes[0].legend()
    for i in range(2):
        axes[1].plot(tx, nonlinear[:, i], label=f'Mode {i + 1} force midpoint')
        axes[1].plot(tx, leakage[:, i], '--', label=f'Mode {i + 1} off-basis displacement')
    axes[1].set(xlabel='Step time (ms)', ylabel='Relative discrepancy (%)')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=.25)
    figure.savefig(out / 'plots' / 'R5GB1B_K11_directional_force_response.png', dpi=175)
    plt.close(figure)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path('.'))
    args = parser.parse_args()
    audit(args.project.resolve())
