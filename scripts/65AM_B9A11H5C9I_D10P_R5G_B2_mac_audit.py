"""Audit one paired K11 interface correction against the nominal Abaqus runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STAGE = 'H5C9I_D10P_R5G_B2'
TAG = 'R5GB2_K11'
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
    return values[:,:3].reshape(len(times), -1), values[:,3:].reshape(len(times), -1)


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


def run(project):
    results = project / 'results'
    out = results / STAGE
    plan = json.loads((out / (TAG+'_plan.json')).read_text())
    labels = plan['node_labels']
    t = np.asarray(plan['frame_times_s'])
    phi = np.asarray(plan['basis_rows']).T
    q = np.asarray(plan['ramp'])[:,None] * np.asarray(plan['q_end_mm'])
    mask = slice(plan['analysis_first_frame'], None)
    n = len(labels)
    if phi.shape != (3*n, 2) or not np.allclose(phi.T @ phi, np.eye(2), atol=1.e-10):
        raise ValueError('Invalid POD basis')
    references = {
        'LOCAL': results/'H5C9I_D10P_R5G_A/csv/R5G_A_K11_cut_RF_U_history.csv',
        'EXTERIOR': results/'H5C9I_D10P_R5G_B1C/csv/R5GB1C_K11_REF4_cut_RF_U.csv',
    }
    for role, path in references.items():
        check_file(path, plan['reference_csv_sha256'][role])
    u0l, f0l = trace(references['LOCAL'], t, labels)
    u0e, f0e = trace(references['EXTERIOR'], t, labels)
    trial = {j['role']: trace(out/'csv'/(j['job']+'_cut_RF_U.csv'), t, labels) for j in plan['jobs']}
    ul, fl = trial['LOCAL']
    ue, fe = trial['EXTERIOR']
    rom_path = results/'H5C9I_D10P_R5G_B1C/R5GB1C_K11_exterior_rom.npz'
    check_file(rom_path, plan['b1c_rom_sha256'])
    with np.load(rom_path) as data:
        if (not np.array_equal(data['node_labels'], labels)
                or not np.allclose(data['phi'], phi)
                or not np.allclose(data['times_s'],t[mask],rtol=0,atol=1.e-12)
                or not np.allclose(data['reference_force_N'],f0e[mask],rtol=0,atol=1.e-10)):
            raise ValueError('Exterior ROM basis or time grid differs from the plan')
        pred = (data['nodal_force_response_N_per_mm'] @ q[mask,:,None])[...,0]
    r0, r1 = f0l+f0e, fl+fe
    g0, g1 = r0@phi, r1@phi
    forecast = {'projected':float(relative_reduction(g0[mask],g0[mask]+pred@phi)),
                'nodal':float(relative_reduction(r0[mask],r0[mask]+pred))}
    if any(abs(v-plan['frozen_local_forecast_reduction_pct'][k])>1.e-5 for k,v in forecast.items()):
        raise ValueError('Baseline and ROM do not reproduce the forecast used for these decks')
    u_gap0, u_gap1 = rms(u0l-u0e,n), rms(ul-ue,n)
    work0 = work(f0l,u0l) + work(f0e,u0e)
    work1 = work(fl,ul) + work(fe,ue)
    q_l, q_e = (ul-u0l)@phi, (ue-u0e)@phi
    u_error_l = rms((ul-u0l)-q@phi.T,n)
    u_error_e = rms((ue-u0e)-q@phi.T,n)
    projected_gain = relative_reduction(g0[mask],g1[mask])
    nodal_gain = relative_reduction(r0[mask],r1[mask])
    local_delta, ext_delta = (fl-f0l)[mask], (fe-f0e)[mask]
    cohesive = plan['local_cohesive_elements']
    stress_path = results/'H5C9I_D10P_R5G_A/csv/R5G_A_K11_cohesive_S_Q.csv'
    check_file(stress_path, plan['local_cohesive_baseline_sha256'])
    s0 = stress(stress_path, cohesive, baseline=True)
    s1 = stress(out/'csv'/(TAG+'_LOCAL_cohesive_end.csv'), cohesive)
    summary = {
        'scope':'One shared K11 correction checked with paired Abaqus solves',
        'decision': ('projected_and_nodal_trajectory_residual_decreased'
                     if projected_gain > 0 and nodal_gain > 0 else 'inspect_before_next_correction'),
        'analysis_window_ms':[float(t[mask][0]*1000),float(t[-1]*1000)],
        'correction_rms_at_end_mm':plan['correction_rms_at_end_mm'],
        'projected_residual_trajectory_reduction_pct':float(projected_gain),
        'nodal_residual_trajectory_reduction_pct':float(nodal_gain),
        'forecast_reduction_pct_with_local_force_fixed':forecast,
        'final_projected_residual_N':{'baseline':g0[-1].tolist(),'corrected':g1[-1].tolist()},
        'final_nodal_residual_rms_N':{'baseline':float(rms(r0[-1],n)),'corrected':float(rms(r1[-1],n))},
        'final_displacement_mismatch_rms_mm':{'baseline':float(u_gap0[-1]),'corrected':float(u_gap1[-1])},
        'final_net_cut_work_Nmm':{'baseline':float(work0[-1]),'corrected':float(work1[-1])},
        'work_convention':'Trapezoidal reaction work on each side using its own measured displacement, summed over both sides',
        'exterior_force_increment_prediction_error_rel_l2_pct':float(
            100*np.linalg.norm(pred-ext_delta)/max(np.linalg.norm(ext_delta),1.e-12)),
        'local_force_increment_trajectory_rms_N':float(np.linalg.norm(local_delta)/np.sqrt(local_delta.shape[0]*n)),
        'exterior_force_increment_trajectory_rms_N':float(np.linalg.norm(ext_delta)/np.sqrt(ext_delta.shape[0]*n)),
        'local_final_cohesive': {
            'S33_mean_abs_change_MPa':float(np.mean(abs(s1[:,0]-s0[:,0]))),
            'S13_mean_abs_change_MPa':float(np.mean(abs(s1[:,1]-s0[:,1]))),
            'baseline_peak_Q':float(s0[:,3].max()), 'corrected_peak_Q':float(s1[:,3].max()),
            'baseline_peak_element':cohesive[int(np.argmax(s0[:,3]))],
            'corrected_peak_element':cohesive[int(np.argmax(s1[:,3]))],
        },
    }
    curves = {
        'time_s':t,'nodal_residual_baseline_rms_N':rms(r0,n),'nodal_residual_corrected_rms_N':rms(r1,n),
        'projected_residual_baseline_norm_N':np.linalg.norm(g0,axis=1),
        'projected_residual_corrected_norm_N':np.linalg.norm(g1,axis=1),
        'projected_mode1_baseline_N':g0[:,0],'projected_mode2_baseline_N':g0[:,1],
        'projected_mode1_corrected_N':g1[:,0],'projected_mode2_corrected_N':g1[:,1],
        'net_cut_work_baseline_Nmm':work0,'net_cut_work_corrected_Nmm':work1,
        'u_gap_baseline_rms_mm':u_gap0,'u_gap_corrected_rms_mm':u_gap1,
        'local_u_increment_error_rms_mm':u_error_l,'exterior_u_increment_error_rms_mm':u_error_e,
        'q1_prescribed_mm':q[:,0],'q2_prescribed_mm':q[:,1],
        'q1_local_mm':q_l[:,0],'q2_local_mm':q_l[:,1],
        'q1_exterior_mm':q_e[:,0],'q2_exterior_mm':q_e[:,1],
    }
    for leaf in ('csv','summaries','plots'):
        (out/leaf).mkdir(parents=True,exist_ok=True)
    with (out/'csv'/(TAG+'_balance.csv')).open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(curves)
        writer.writerows(zip(*curves.values()))
    (out/'summaries'/(TAG+'_summary.json')).write_text(json.dumps(summary,indent=2)+'\n')
    fig, axes = plt.subplots(1,3,figsize=(12,3.6),constrained_layout=True)
    for ax, b, c, ylabel in zip(
        axes,
        (rms(r0,n),np.linalg.norm(g0,axis=1),work0),
        (rms(r1,n),np.linalg.norm(g1,axis=1),work1),
        ('Nodal residual RMS (N)','Projected residual norm (N)','Net cut work (N·mm)'),
    ):
        ax.plot(t*1000,b,label='Baseline')
        ax.plot(t*1000,c,label='Corrected')
        ax.set(xlabel='Step time (ms)',ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend()
    fig.savefig(out/'plots'/(TAG+'_balance.png'),dpi=175)
    plt.close(fig)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',type=Path,default=Path('.'))
    run(parser.parse_args().project.resolve())
