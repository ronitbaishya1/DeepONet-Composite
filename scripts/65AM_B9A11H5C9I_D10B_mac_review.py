#!/usr/bin/env python3
"""D10B roller-contact diagnostics. Run from Mac project root with --project ."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

STEP = 'H5C9I_D10B'
JOBS = {
    48: 'H5C9I_D10B_nx48_roller_elastic',
    96: 'H5C9I_D10B_nx96_roller_elastic',
}
EXPECTED_DISPLACEMENT_MM = 0.05
SMALL = 1e-12


def read_rows(path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def make_plot(fig, path):
    fig.tight_layout()
    fig.savefig(str(path), dpi=180)
    plt.close(fig)
    print('PLOT:', path)


def load_history(path):
    rows = read_rows(path)
    if len(rows) < 2:
        raise ValueError('Need at least two frames: %s' % path)
    cols = ('step_time', 'RP_load_U3_mm', 'RP_load_RF3_N')
    missing = [c for c in cols if c not in rows[0]]
    if missing:
        raise ValueError('%s is missing %s; has headers %s' %
                         (path, missing, list(rows[0])))
    try:
        t = np.array([float(r[cols[0]]) for r in rows], dtype=float)
        u = np.array([float(r[cols[1]]) for r in rows], dtype=float)
        f = np.array([float(r[cols[2]]) for r in rows], dtype=float)
    except (ValueError, TypeError) as e:
        raise ValueError('Non-numeric CSV value in %s: %s' % (path, e))
    if not (np.isfinite(t).all() and np.isfinite(u).all() and np.isfinite(f).all()):
        raise ValueError('CSV contains nonfinite values: %s' % path)
    return t, u, f


def audit_history(t, u, f, nx):
    peak = int(np.argmax(np.abs(u)))
    u_peak = float(abs(u[peak]))
    f_peak = float(abs(f[peak]))
    f_max = float(np.max(np.abs(f)))
    d = {
        'nx': int(nx),
        'frames': int(len(t)),
        'final_U3_mm': float(u[-1]),
        'final_RF3_N': float(f[-1]),
        'min_U3_mm': float(u.min()),
        'max_U3_mm': float(u.max()),
        'max_abs_U3_mm': u_peak,
        'max_abs_RF3_N': f_max,
        'peak_displacement_frame': peak,
        'peak_displacement_time': float(t[peak]),
        'RF3_at_peak_displacement_N': float(f[peak]),
        'expected_abs_U3_mm': EXPECTED_DISPLACEMENT_MM,
        'status': 'ok',
        'secant_stiffness_N_per_mm': None,
        'warnings': [],
    }
    if u_peak <= SMALL:
        d['status'] = 'zero_displacement'
        d['warnings'].append('RP_LOAD U3 is zero in every exported frame. Inspect CSV and Windows ODB exporter; no stiffness can be calculated.')
    elif f_max <= SMALL:
        d['status'] = 'zero_reaction'
        d['warnings'].append('RP_LOAD RF3 is zero in every frame. Verify contact and ODB reaction-force data; no stiffness can be validated.')
    else:
        if f_peak <= SMALL:
            d['status'] = 'zero_force_at_peak_displacement'
            d['warnings'].append('No RF3 at maximum U3, even though other frames report force. Check contact state.')
        else:
            d['secant_stiffness_N_per_mm'] = float(f_peak / u_peak)
        if abs(u_peak - EXPECTED_DISPLACEMENT_MM) > 0.001:
            d['warnings'].append('Maximum |U3| is not within 0.001 mm of expected 0.05 mm; verify exporter and prescribed BC.')
        if abs(u[-1]) < SMALL and u_peak > SMALL:
            d['warnings'].append('Final displacement is zero, but earlier frames moved. Stiffness, if listed, is at peak displacement, not last frame.')
        if d['secant_stiffness_N_per_mm'] is not None and d['secant_stiffness_N_per_mm'] <= SMALL:
            d['status'] = 'invalid_stiffness'
    return d


def try_d9b_reference(project, csv_dir, plot_dir):
    paths = [
        csv_dir / 'D9B_reference_audit.csv',
        project / 'results' / 'H5C9I_D9B' / 'csv' / 'H5C9I_D9B_elastic_audit.csv',
        project / 'results' / 'H5C9I_D9B_elastic_audit.csv',
    ]
    source = next((p for p in paths if p.is_file()), None)
    if source is None:
        print('OPTIONAL FILE MISSING: D9B_reference_audit.csv (baseline plot skipped)')
        return {}
    ref = {}
    for row in read_rows(source):
        job = row.get('job', '')
        try:
            nx = next(n for n in JOBS if 'nx%d_' % n in job)
            nz = int(job.split('_nz', 1)[1].split('_', 1)[0])
            k = float(row['stiffness_N_per_mm'])
            if np.isfinite(k):
                ref[(nx, nz)] = k
        except (StopIteration, ValueError, KeyError, IndexError):
            continue
    if ref:
        fig, ax = plt.subplots(figsize=(8, 5))
        for nx in JOBS:
            pts = sorted((nz, v) for (n, nz), v in ref.items() if n == nx)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], '-o', label='nx%d' % nx)
        ax.set(xlabel='Solid elements per ply thickness', ylabel='Stiffness (N/mm)',
               title='D9B baseline: simplified line supports')
        ax.legend()
        ax.grid(alpha=0.25)
        make_plot(fig, plot_dir / 'D10B_01_D9B_stiffness_reference.png')
    else:
        print('D9B reference CSV exists but has no recognized job/stiffness rows:', source)
    return ref


def try_donor(summary_dir, plot_dir):
    path = summary_dir / 'D10B_donor_geometry.json'
    if not path.is_file():
        return
    try:
        geom = json.loads(path.read_text())
        rolls = geom.get('roller_candidates', {})
        vals = [(name, float(rec['candidate_radius_mm'])) for name, rec in rolls.items()
                if isinstance(rec, dict) and isinstance(rec.get('candidate_radius_mm'), (int, float))]
        if vals:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar([k for k, _ in vals], [v for _, v in vals])
            ax.set(ylabel='Candidate roller radius (mm)', title='Donor geometry: check against Abaqus model')
            make_plot(fig, plot_dir / 'D10B_03_donor_roller_candidates.png')
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as e:
        print('WARNING: donor geometry plot skipped:', e)


def run(project):
    out = project / 'results' / STEP
    csv_dir, plot_dir, summary_dir = (out / 'csv', out / 'plots', out / 'summaries')
    for p in (csv_dir, plot_dir, summary_dir):
        p.mkdir(parents=True, exist_ok=True)
    ref = try_d9b_reference(project, csv_dir, plot_dir)
    try_donor(summary_dir, plot_dir)

    histories, records = {}, []
    for nx, job in JOBS.items():
        path = csv_dir / (job + '_RP_history.csv')
        if not path.exists():
            print('MISSING CSV:', path)
            continue
        try:
            t, u, f = load_history(path)
            record = audit_history(t, u, f, nx)
            record['source_csv'] = str(path)
            if (nx, 8) in ref:
                record['D9B_nz8_line_stiffness_N_per_mm'] = float(ref[(nx, 8)])
            histories[nx] = (t, u, f)
            records.append(record)
            print('nx%d: U3 final=%+.8g mm; max|U3|=%.8g mm; RF3 final=%+.8g N; status=%s' %
                  (nx, u[-1], np.max(np.abs(u)), f[-1], record['status']))
            for msg in record['warnings']:
                print('  WARNING:', msg)
        except Exception as e:
            print('ERROR READING nx%d CSV: %s' % (nx, e))
            records.append({'nx': nx, 'status': 'csv_error', 'error': str(e), 'source_csv': str(path),
                            'secant_stiffness_N_per_mm': None})

    (summary_dir / 'D10B_RP_comparison.json').write_text(json.dumps(records, indent=2))
    if not histories:
        print('No valid histories loaded. Copy exported RP_history.csv files into:', csv_dir)
        return

    # Diagnostic plots are always generated, including when U3 is zero.
    for key, title, y_label, image_name in [
        (1, 'D10B loading RP displacement: direct CSV diagnostic', 'Signed RP_LOAD U3 (mm)', 'D10B_06_RP_U3_vs_time.png'),
        (2, 'D10B loading RP reaction: direct CSV diagnostic', 'Signed RP_LOAD RF3 (N)', 'D10B_07_RP_RF3_vs_time.png'),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for nx, (t, u, f) in sorted(histories.items()):
            ax.plot(t, u if key == 1 else f, '-o', ms=3, label='nx%d' % nx)
        ax.set(xlabel='Abaqus step time', ylabel=y_label, title=title)
        ax.grid(alpha=.25)
        ax.legend()
        make_plot(fig, plot_dir / image_name)

    fig, ax = plt.subplots(figsize=(8, 5))
    for nx, (t, u, f) in sorted(histories.items()):
        ax.plot(np.abs(u), np.abs(f), '-o', ms=3, label='nx%d' % nx)
    ax.set(xlabel='|RP_LOAD U3| (mm)', ylabel='|RP_LOAD RF3| (N)',
           title='D10B roller load–displacement (raw ODB CSV values)')
    ax.grid(alpha=.25)
    ax.legend()
    make_plot(fig, plot_dir / 'D10B_04_roller_load_deflection.png')

    valid = [r for r in records if r.get('status') == 'ok'
             and r.get('secant_stiffness_N_per_mm') is not None
             and abs(r['max_abs_U3_mm'] - EXPECTED_DISPLACEMENT_MM) <= .001]
    gapfile = summary_dir / 'D10B_mesh_gap.json'
    if len(valid) == 2:
        values = {r['nx']: r['secant_stiffness_N_per_mm'] for r in valid}
        k48, k96 = values[48], values[96]
        if k96 > SMALL:
            gap = 100.0 * abs(k48 - k96) / k96
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.bar(['nx48', 'nx96'], [k48, k96])
            ax.set(ylabel='Secant stiffness at 0.05 mm (N/mm)',
                   title='D10B physical roller stiffness; gap %.2f%%' % gap)
            ax.grid(axis='y', alpha=.25)
            make_plot(fig, plot_dir / 'D10B_05_roller_stiffness_comparison.png')
            gapfile.write_text(json.dumps({'reference_mesh':'nx96', 'stiffness_gap_percent':gap,
                                           'stiffness_nx48_N_per_mm':k48, 'stiffness_nx96_N_per_mm':k96}, indent=2))
            print('D10B stiffness gap: %.2f%%' % gap)
    else:
        if gapfile.exists():
            gapfile.unlink()  # prevent interpreting stale output as a new verified result
        print('STIFFNESS COMPARISON SKIPPED: need two nonzero reactions and U3 near 0.05 mm.')
        print('Check U3 and RF3 diagnostic plots and D10B_RP_comparison.json.')
    print('ALL RESULTS:', out)


def selftest():
    t = np.array([0.0, 0.5, 1.0])
    zero = audit_history(t, np.zeros(3), np.zeros(3), 48)
    assert zero['status'] == 'zero_displacement'
    assert zero['secant_stiffness_N_per_mm'] is None
    good = audit_history(t, np.array([0, -0.025, -0.05]), np.array([0, -80, -160]), 96)
    assert good['status'] == 'ok'
    assert abs(good['secant_stiffness_N_per_mm'] - 3200) < 1e-10
    unload = audit_history(t, np.array([0, -0.05, 0]), np.array([0, -160, 0]), 96)
    assert unload['status'] == 'ok'
    assert abs(unload['secant_stiffness_N_per_mm'] - 3200) < 1e-10
    print('SELFTEST PASS: zero displacement, normal loading, unload-to-zero')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', default='.')
    ap.add_argument('--stage', choices=['run', 'selftest'], default='run')
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    else:
        run(Path(args.project).expanduser().resolve())


if __name__ == '__main__':
    main()
