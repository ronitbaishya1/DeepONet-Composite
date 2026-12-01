"""Audit the second paired K11 interface correction."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STAGE = 'H5C9I_D10P_R5G_B2B'
PREVIOUS = 'H5C9I_D10P_R5G_B2'
LOCAL = 'H5C9I_D10P_R5G_A'
B1C = 'H5C9I_D10P_R5G_B1C'
TAG = 'R5GB2B_K11'
CHANNELS = ('U1_mm', 'U2_mm', 'U3_mm', 'RF1_N', 'RF2_N', 'RF3_N')


def check_file(path, checksum):
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        print(f'Byte checksum differs from the archived calibration file: {path}')


def trace(path, times, labels):
    with path.open(newline='') as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: (int(r['frame']), int(r['node_label'])))
    if [(int(r['frame']), int(r['node_label'])) for r in rows] != [
        (i, n) for i in range(len(times)) for n in labels
    ]:
        raise ValueError(f'Invalid interface frame/node records: {path}')
    actual_times = np.array([float(row['time_s']) for row in rows]).reshape(len(times), len(labels))
    if not np.allclose(actual_times, times[:, None], rtol=0, atol=2.e-7):
        raise ValueError(f'Interface output times do not match: {path}')
    values = np.array([[float(row[k]) for k in CHANNELS] for row in rows])
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite interface output: {path}')
    return values[:, :3].reshape(len(times), -1), values[:, 3:].reshape(len(times), -1)


def rms(x, n):
    return np.linalg.norm(x, axis=-1) / np.sqrt(n)


def work(force, u):
    return np.r_[0., np.cumsum(np.sum((force[1:] + force[:-1]) * np.diff(u, axis=0)/2, axis=1))]


def relative_reduction(before, after):
    return 100 * (1 - np.linalg.norm(after)/np.linalg.norm(before))


def stress(path, labels, baseline=False):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    rows = [row for row in rows if not baseline or row['stage'] == 'end']
    rows.sort(key=lambda row: int(row['element_label']))
    if [int(row['element_label']) for row in rows] != labels:
        raise ValueError(f'Local cohesive elements do not match the baseline: {path}')
    values = np.array([[float(r[k]) for k in ('S33_MPa','S13_MPa','S23_MPa','Q_max_ip')] for r in rows])
    if not np.isfinite(values).all():
        raise ValueError(f'Nonfinite cohesive output: {path}')
    return values


def source_paths(results):
    return {
        'nominal_local': results / LOCAL / 'csv/R5G_A_K11_cut_RF_U_history.csv',
        'nominal_exterior': results / B1C / 'csv/R5GB1C_K11_REF4_cut_RF_U.csv',
        'b2_local': results / PREVIOUS / 'csv/R5GB2_K11_LOCAL_cut_RF_U.csv',
        'b2_exterior': results / PREVIOUS / 'csv/R5GB2_K11_EXTERIOR_cut_RF_U.csv',
        'b2_cohesive': results / PREVIOUS / 'csv/R5GB2_K11_LOCAL_cohesive_end.csv',
        'rom': results / B1C / 'R5GB1C_K11_exterior_rom.npz',
    }


def source_traces(paths, t, labels):
    return [tuple(trace(paths[f'{stage}_{side}'], t, labels) for side in ('local', 'exterior'))
            for stage in ('nominal', 'b2')]


def resultants(pair):
    (u_local, f_local), (u_exterior, f_exterior) = pair
    return f_local + f_exterior, u_local - u_exterior, work(f_local, u_local) + work(f_exterior, u_exterior)


def apply_response(response, coefficients):
    return np.einsum('tni,i->tn', response, coefficients)


def secant_update(response, s, y):
    s = np.asarray(s)
    return response + (y - apply_response(response, s))[..., None] * (s / (s @ s))


def propose(paths, plan, pairs):
    labels = plan['node_labels']
    phi = np.asarray(plan['basis_rows']).T
    t = np.asarray(plan['frame_times_s'])
    mask = slice(plan['analysis_first_frame'], None)
    ramp = np.asarray(plan['ramp'])
    q_b2 = np.asarray(plan['b2_q_end_mm'])
    base, b2 = (resultants(pair)[0][mask] for pair in pairs)
    with np.load(paths['rom']) as rom:
        if (not np.array_equal(rom['node_labels'], labels)
                or not np.allclose(rom['times_s'], t[mask], atol=1.e-12, rtol=0)
                or not np.allclose(rom['phi'], phi, atol=1.e-12, rtol=0)
                or not np.allclose(rom['reference_force_N'], pairs[0][1][1][mask], atol=1.e-10, rtol=0)):
            raise ValueError('B1C reference, time grid, or basis differs from the paired data')
        exterior = rom['nodal_force_response_N_per_mm'] * ramp[mask, None, None]
    jacobian = secant_update(exterior, q_b2, b2 - base)
    if not np.allclose(apply_response(jacobian, q_b2), b2 - base, atol=1.e-12):
        raise ValueError('Updated operator failed the measured secant check')
    m = (phi.T @ jacobian).reshape(-1, 2)
    reg = plan['ridge_relative_to_largest_singular_value'] * np.linalg.norm(m, ord=2)
    dq = plan['damping'] * np.linalg.lstsq(
        np.vstack((m, reg*np.eye(2))), np.r_[(-b2 @ phi).ravel(), 0., 0.], rcond=None
    )[0]
    q_next = q_b2 + dq
    bound = plan['probe_limit_rms_mm'] * np.sqrt(len(labels))
    if max(np.linalg.norm(q_next), np.linalg.norm(dq)) > bound:
        raise ValueError('Proposed correction exceeds the B1B probe range')
    pred = apply_response(jacobian, dq)
    return q_next, pred


def run(project):
    results = project / 'results'
    out = results / STAGE
    plan = json.loads((out / (TAG + '_plan.json')).read_text())
    labels = plan['node_labels']
    t = np.asarray(plan['frame_times_s'])
    phi = np.asarray(plan['basis_rows']).T
    mask = slice(plan['analysis_first_frame'], None)
    n = len(labels)
    if phi.shape != (n*3, 2) or not np.allclose(phi.T @ phi, np.eye(2), atol=1.e-10):
        raise ValueError('Invalid POD basis')
    paths = source_paths(results)
    for key, path in paths.items():
        check_file(path, plan['source_sha256'][key])
    pairs = source_traces(paths, t, labels)
    q_next, pred = propose(paths, plan, pairs)
    if not np.allclose(q_next, plan['q_end_mm'], rtol=0, atol=1.e-10):
        raise ValueError('Previous results do not reproduce the second displacement correction')

    trial_paths = {job['role']: out/'csv'/(job['job']+'_cut_RF_U.csv') for job in plan['jobs']}
    pairs.append(tuple(trace(trial_paths[side], t, labels) for side in ('LOCAL', 'EXTERIOR')))
    states = {'nominal': resultants(pairs[0]), 'b2': resultants(pairs[1]), 'b2b': resultants(pairs[2])}
    r0, r1, r2 = (state[0] for state in states.values())
    measured_increment = r2[mask] - r1[mask]

    def gains(before, after):
        return {'projected_pct': float(relative_reduction(before[mask] @ phi, after[mask] @ phi)),
                'nodal_pct': float(relative_reduction(before[mask], after[mask]))}

    measured = gains(r1, r2)
    forecast = r1.copy()
    forecast[mask] += pred
    final = {}
    curves = {'time_s': t}
    for stage, (r, gap, cut_work) in states.items():
        projected_r = r @ phi
        outside = rms(r - projected_r @ phi.T, n)
        curves.update({
            f'{stage}_nodal_residual_rms_N': rms(r, n),
            f'{stage}_projected_residual_norm_N': np.linalg.norm(projected_r, axis=1),
            f'{stage}_net_cut_work_Nmm': cut_work,
            f'{stage}_u_gap_rms_mm': rms(gap, n),
            f'{stage}_off_basis_residual_rms_N': outside,
        })
        final[stage] = {
            'projected_components_N': projected_r[-1].tolist(),
            'full_nodal_rms_N': float(rms(r[-1], n)),
            'displacement_gap_rms_mm': float(rms(gap[-1], n)),
            'net_cut_work_Nmm': float(cut_work[-1]),
            'off_basis_norm_pct': float(100 * outside[-1]/max(float(rms(r[-1], n)), 1.e-12)),
        }
    cuts = np.array(plan['cut_by_node'])
    for cut in sorted(set(cuts)):
        select = cuts == cut
        for stage, (r, _, _) in states.items():
            part = r.reshape(len(t), n, 3)[:, select]
            fy = part[:, :, 1].sum(axis=1)
            curves[f'{stage}_{cut}_net_Fy_N'] = fy
            final[stage][f'{cut}_net_Fy_N'] = float(fy[-1])
    s1 = stress(paths['b2_cohesive'], plan['local_cohesive_elements'])
    s2 = stress(out/'csv'/(TAG+'_LOCAL_cohesive_end.csv'), plan['local_cohesive_elements'])
    labels_coh = plan['local_cohesive_elements']
    command_du = (np.asarray(plan['ramp'])[:, None] * (q_next - np.asarray(plan['b2_q_end_mm']))) @ phi.T
    for side, (pair_before, pair_after) in zip(('local','exterior'), zip(pairs[1], pairs[2])):
        u_delta = pair_after[0] - pair_before[0]
        curves[f'{side}_increment_tracking_error_rms_mm'] = rms(u_delta - command_du, n)
        final['b2b'][f'{side}_increment_tracking_error_rms_mm'] = float(rms(u_delta[-1]-command_du[-1],n))
    summary = {
        'scope': 'Second damped K11 interface correction with independently solved Abaqus subdomains',
        'analysis_window_ms': [float(t[mask][0]*1000), float(t[-1]*1000)],
        'decision': ('both_trajectory_residuals_decreased'
                     if min(measured.values()) > 0 else 'inspect_before_next_correction'),
        'measured_improvement_vs_b2': measured,
        'measured_improvement_vs_nominal': gains(r0,r2),
        'secant_forecast_vs_b2': gains(r1,forecast),
        'secant_residual_increment_relative_l2_error_pct': float(
            100*np.linalg.norm(measured_increment-pred)/max(np.linalg.norm(measured_increment),1.e-12)),
        'final_frame': final,
        'local_final_cohesive': {
            'S33_mean_abs_change_vs_b2_MPa': float(np.mean(abs(s2[:,0]-s1[:,0]))),
            'S13_mean_abs_change_vs_b2_MPa': float(np.mean(abs(s2[:,1]-s1[:,1]))),
            'b2_peak_Q': float(s1[:,3].max()), 'b2b_peak_Q': float(s2[:,3].max()),
            'b2_peak_element': labels_coh[int(np.argmax(s1[:,3]))],
            'b2b_peak_element': labels_coh[int(np.argmax(s2[:,3]))],
        },
    }
    for leaf in ('csv','summaries','plots'):
        (out/leaf).mkdir(parents=True,exist_ok=True)
    with (out/'csv'/(TAG+'_balance.csv')).open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(curves)
        writer.writerows(zip(*curves.values()))
    (out/'summaries'/(TAG+'_summary.json')).write_text(json.dumps(summary,indent=2)+'\n')

    fig, axes = plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    for ax, key, ylabel in zip(
        axes.flat,
        ('nodal_residual_rms_N', 'projected_residual_norm_N', 'net_cut_work_Nmm', 'X_RIGHT_net_Fy_N'),
        ('Nodal residual RMS (N)', 'Projected residual norm (N)', 'Net cut work (N·mm)', 'Right-cut net vertical force (N)'),
    ):
        for stage, label in [('nominal','Nominal'), ('b2','B2'), ('b2b','B2B')]:
            ax.plot(t*1000, curves[f'{stage}_{key}'], label=label)
        ax.set(xlabel='Step time (ms)', ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(out/'plots'/(TAG+'_balance.png'), dpi=175)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path('.'))
    run(parser.parse_args().project.resolve())
