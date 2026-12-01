"""Validate the K11 exterior POD force response on a held-out mixed displacement ramp."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STAGE = 'H5C9I_D10P_R5G_B1C'
B1B = 'H5C9I_D10P_R5G_B1B'
TAG = 'R5GB1C_K11'
CHANNELS = ('U1_mm', 'U2_mm', 'U3_mm', 'RF1_N', 'RF2_N', 'RF3_N')


def read_trace(directory, job, times, labels):
    path = directory / 'csv' / (job + '_cut_RF_U.csv')
    with path.open(newline='') as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: (int(row['frame']), int(row['node_label'])))
    expected = [(frame, node) for frame in range(len(times)) for node in labels]
    if [(int(row['frame']), int(row['node_label'])) for row in rows] != expected:
        raise ValueError(f'{path}: frame or node labels differ from the plan')
    t = np.array([float(row['time_s']) for row in rows]).reshape(len(times), len(labels))
    if not np.allclose(t, times[:, None], atol=2.e-7, rtol=0):
        raise ValueError(f'{path}: frame times differ from the plan')
    x = np.array([[float(row[key]) for key in CHANNELS] for row in rows])
    if not np.isfinite(x).all():
        raise ValueError(f'{path}: nonfinite displacement or force')
    return tuple(x[:, sl].reshape(len(times), -1) for sl in (slice(0, 3), slice(3, 6)))


def rms(x, num_nodes):
    return np.linalg.norm(x, axis=-1) / np.sqrt(num_nodes)


def percent(error, reference):
    ratio = np.full_like(np.asarray(error, dtype=float), np.nan)
    np.divide(error, reference, out=ratio, where=np.asarray(reference) > 1.e-12)
    return 100 * ratio


def work(force, displacement):
    du = np.diff(displacement, axis=0)
    return np.r_[0., np.cumsum(np.sum(0.5 * (force[:-1] + force[1:]) * du, axis=1))]


def directional_fit(pairs, phi, mask):
    signs = tuple(np.stack([0.5 * (p[i] - m[i]) for p, m in pairs], axis=-1)[mask]
                  for i in (0, 1))
    q = phi.T @ signs[0]
    condition = np.linalg.cond(q)
    if not np.isfinite(condition).all() or np.any(condition > 1.e6):
        raise ValueError('Measured calibration perturbations do not span the two POD modes')
    response = np.linalg.solve(q.transpose(0, 2, 1), signs[1].transpose(0, 2, 1)).transpose(0, 2, 1)
    return response, condition


def run(project):
    out = project / 'results' / STAGE
    previous = project / 'results' / B1B
    plan = json.loads((out / (TAG + '_plan.json')).read_text())
    calibration = json.loads((previous / 'R5GB1B_K11_plan.json').read_text())
    digest = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()
    if digest != plan['b1b_plan_sha256']:
        raise ValueError('The B1B plan is from a different calibration batch')
    labels = plan['node_labels']
    times = np.array(plan['frame_times_s'])
    ramp = np.array(plan['envelope'])
    phi = np.array(plan['basis_rows']).T
    if phi.shape != (len(labels) * 3, 2) or not np.allclose(phi.T @ phi, np.eye(2), atol=1.e-10):
        raise ValueError('Invalid K11 POD basis')
    active = ramp >= 0.1
    probes = {(entry['mode'], entry['sign']): read_trace(previous, entry['job'], times, labels)
              for entry in calibration['jobs']}
    new = {entry['role']: read_trace(out, entry['job'], times, labels) for entry in plan['jobs']}
    pairs = [(new['M1_PLUS4'], probes[1, -1]), (probes[2, 1], probes[2, -1])]
    response, cond = directional_fit(pairs, phi, active)
    old_response, _ = directional_fit([(probes[1, 1], probes[1, -1]), pairs[1]], phi, active)
    t = times[active]
    u_ref, f_ref = (value[active] for value in new['REF4'])
    u, f = (value[active] for value in new['MIX4'])
    delta_u = u - u_ref
    delta_f = f - f_ref
    q = delta_u @ phi
    nominal_q = plan['end_probe_rms_mm'] * np.sqrt(len(labels)) * ramp[active, None]
    nominal_q = nominal_q * np.asarray(plan['mixed_mode_weights'])
    delta_pred = (response @ q[..., None])[..., 0]
    delta_pred_nominal = (response @ nominal_q[..., None])[..., 0]
    f_pred = f_ref + delta_pred
    dg, dg_pred = delta_f @ phi, delta_pred @ phi
    w, wp = work(f, u), work(f_pred, u)
    dw, dwp = work(delta_f, u), work(delta_pred, u)
    # Same displacement increments isolate the force contribution to work error.
    n = len(labels)
    err_delta = rms(delta_pred - delta_f, n)
    ref_delta = rms(delta_f, n)
    projected_error = np.linalg.norm(dg_pred - dg, axis=1)
    projected_scale = np.linalg.norm(dg, axis=1)
    reduced = phi.T @ response
    old_reduced = phi.T @ old_response
    matrix_change = percent(np.linalg.norm(reduced - old_reduced, axis=(1, 2)),
                            np.linalg.norm(reduced, axis=(1, 2)))
    midpoint = []
    for plus, minus in pairs:
        fp, fm = plus[1][active], minus[1][active]
        midpoint.append(percent(rms(0.5 * (fp + fm) - f_ref, n), rms(0.5 * (fp - fm), n)))
    rerun_force_diff = rms((new['M1_PLUS4'][1] - probes[1, 1][1])[active], n)
    rows = []
    for i, ti in enumerate(t):
        rows.append({
            'time_s': float(ti),
            'q1_mm': float(q[i, 0]), 'q2_mm': float(q[i, 1]),
            'q_target_error_pct': float(percent(np.linalg.norm(q[i]-nominal_q[i]), np.linalg.norm(nominal_q[i]))),
            'off_basis_u_pct': float(percent(np.linalg.norm(delta_u[i] - q[i] @ phi.T), np.linalg.norm(delta_u[i]))),
            'dg1_abaqus_N': float(dg[i, 0]), 'dg2_abaqus_N': float(dg[i, 1]),
            'dg1_rom_N': float(dg_pred[i, 0]), 'dg2_rom_N': float(dg_pred[i, 1]),
            'dg1_error_N': float(dg_pred[i, 0] - dg[i, 0]),
            'dg2_error_N': float(dg_pred[i, 1] - dg[i, 1]),
            'projected_delta_force_error_pct': float(percent(projected_error[i], projected_scale[i])),
            'delta_force_target_rms_N': float(ref_delta[i]), 'delta_force_error_rms_N': float(err_delta[i]),
            'delta_force_error_pct': float(percent(err_delta[i], ref_delta[i])),
            'delta_force_nominal_input_error_pct': float(percent(rms(delta_pred_nominal[i] - delta_f[i], n), ref_delta[i])),
            'total_force_error_pct': float(percent(err_delta[i], rms(f[i], n))),
            'work_abaqus_Nmm': float(w[i]), 'work_rom_Nmm': float(wp[i]),
            'delta_force_work_abaqus_Nmm': float(dw[i]), 'delta_force_work_rom_Nmm': float(dwp[i]),
            'calibration_q_condition': float(cond[i]),
            'M1_midpoint_pct': float(midpoint[0][i]), 'M2_midpoint_pct': float(midpoint[1][i]),
            'M1_plus_repeat_force_rms_N': float(rerun_force_diff[i]),
            'reduced_matrix_change_from_original_B1B_pct': float(matrix_change[i]),
        })
    summary = {
        'scope': 'K11 mixed-mode validation in the fixed 3D exterior geometry along the common ramp',
        'validated_frames': len(t), 'comparison_start_s': float(t[0]), 'comparison_end_s': float(t[-1]),
        'work_definition': 'Trapezoidal RF dot dU from comparison start, using the measured held-out displacement for both force histories',
        'trajectory_delta_force_rel_l2_pct': float(percent(np.linalg.norm(delta_pred - delta_f), np.linalg.norm(delta_f))),
        'trajectory_projected_delta_force_rel_l2_pct': float(percent(np.linalg.norm(dg_pred - dg), np.linalg.norm(dg))),
        'trajectory_nominal_input_delta_force_rel_l2_pct': float(percent(np.linalg.norm(delta_pred_nominal - delta_f), np.linalg.norm(delta_f))),
        'final_delta_force_work_error_Nmm': float(dwp[-1] - dw[-1]),
        'max_calibration_q_condition': float(cond.max()),
        'final_reduced_matrix_N_per_mm': reduced[-1].tolist(),
        'final_reduced_matrix_condition': float(np.linalg.cond(reduced[-1])),
        'final': rows[-1],
    }
    for folder in ('csv', 'summaries', 'plots'):
        (out / folder).mkdir(parents=True, exist_ok=True)
    with (out / 'csv' / (TAG + '_validation.csv')).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / 'summaries' / (TAG + '_summary.json')).write_text(json.dumps(summary, indent=2) + '\n')
    np.savez_compressed(out / (TAG + '_exterior_rom.npz'), times_s=t, node_labels=labels,
                        phi=phi, reference_displacement_mm=u_ref, reference_force_N=f_ref,
                        nodal_force_response_N_per_mm=response, reduced_force_response_N_per_mm=reduced)

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
    tm = t * 1.e3
    for i, color in enumerate(('C0', 'C1')):
        ax[0].plot(tm, dg[:, i], color=color, label=f'Abaqus mode {i+1}')
        ax[0].plot(tm, dg_pred[:, i], '--', color=color, label=f'ROM mode {i+1}')
    ax[0].set_ylabel('Generalized force increment (N)')
    ax[1].plot(tm, percent(err_delta, ref_delta), label='Nodal')
    ax[1].plot(tm, percent(projected_error, projected_scale), label='Projected')
    ax[1].set_ylabel('Force increment error (%)')
    ax[2].plot(tm, dw, label='Abaqus')
    ax[2].plot(tm, dwp, '--', label='ROM')
    ax[2].set_ylabel('Work from force increment (N·mm)')
    for panel in ax:
        panel.set_xlabel('Step time (ms)')
        panel.legend(fontsize=8)
        panel.grid(alpha=0.25)
    fig.savefig(out / 'plots' / (TAG + '_validation.png'), dpi=170)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path('.'))
    run(parser.parse_args().project.resolve())
