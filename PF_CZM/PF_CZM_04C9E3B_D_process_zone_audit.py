#!/usr/bin/env python3
"""E3B-D: postprocess E3B-C stored cohesive damage fields.

No solver is rerun. Computes threshold-based active process-zone measures from
stored D(x,t) fields at D=0.1, 0.5 and 0.9. These are damage-zone proxies,
not calibrated crack lengths or proof of crack propagation.
"""
import argparse, csv, json, zipfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def write_table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def cell_widths(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        raise ValueError('At least two cohesive cell centers are required')
    edges = np.empty(len(x) + 1, dtype=float)
    edges[1:-1] = 0.5 * (x[:-1] + x[1:])
    edges[0] = x[0] - 0.5 * (x[1] - x[0])
    edges[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    return np.diff(edges)


def zone_stats(x, widths, damage, threshold):
    mask = np.asarray(damage) >= threshold
    if not np.any(mask):
        return dict(length_mm=0.0, span_mm=0.0, back_x_mm=None, front_x_mm=None,
                    components=0, longest_component_mm=0.0)
    active = np.flatnonzero(mask)
    starts = np.r_[0, np.flatnonzero(np.diff(active) > 1) + 1]
    groups = np.split(active, starts)
    lengths = [float(widths[g].sum()) for g in groups]
    return dict(length_mm=float(widths[mask].sum()),
                span_mm=float(x[active[-1]] - x[active[0]] + 0.5 * (widths[active[0]] + widths[active[-1]])),
                back_x_mm=float(x[active[0]]), front_x_mm=float(x[active[-1]]),
                components=len(groups), longest_component_mm=float(max(lengths)))


def process_case(folder):
    summary = json.loads((folder / 'summary.json').read_text())
    with np.load(folder / 'fields.npz', allow_pickle=False) as z:
        x = z['x']; D = z['D']
    widths = cell_widths(x)
    peak_frame = int(np.argmax(np.max(D, axis=1)))
    final_frame = len(D) - 1
    row = dict(case=summary.get('case', folder.name), protocol=summary.get('protocol'),
               mode=summary.get('mode'), model=summary.get('model'), ell_mm=summary.get('ell_mm'),
               h_tip_mm=summary.get('h_tip_mm'), cells=len(x), frames=len(D),
               numerical_pass=summary.get('numerical_pass'), max_energy_error_fraction=summary.get('max_energy_error_fraction'),
               peak_frame=peak_frame, final_frame=final_frame,
               peak_max_D=float(np.max(D[peak_frame])), final_max_D=float(np.max(D[final_frame])))
    for label, frame in [('peak', peak_frame), ('final', final_frame)]:
        for threshold in (0.1, 0.5, 0.9):
            z = zone_stats(x, widths, D[frame], threshold)
            for key, value in z.items():
                row[f'{label}_D{threshold:g}_{key}'] = value
    # Track the D>=0.5 front over time; report only the observed numerical front proxy.
    fronts = []
    zone_lengths = []
    for frame in range(len(D)):
        z = zone_stats(x, widths, D[frame], 0.5)
        fronts.append(z['front_x_mm'])
        zone_lengths.append(z['length_mm'])
    valid_fronts = [v for v in fronts if v is not None]
    row['D0.5_first_front_x_mm'] = valid_fronts[0] if valid_fronts else None
    row['D0.5_max_front_x_mm'] = max(valid_fronts) if valid_fronts else None
    row['D0.5_front_advance_mm'] = (max(valid_fronts) - valid_fronts[0]) if valid_fronts else None
    row['D0.5_max_zone_length_mm'] = float(max(zone_lengths))
    row['D0.5_frames_active'] = int(sum(v is not None for v in fronts))
    return row, x, D


def make_plots(rows, fields, out):
    # Common-load comparison at the finest x mesh available in each mode.
    for mode in sorted({r['mode'] for r in rows if r.get('mode')}):
        rr = [r for r in rows if r.get('mode') == mode and r.get('protocol') == 'common']
        if not rr:
            continue
        finest = min(r['h_tip_mm'] for r in rr if r.get('h_tip_mm') is not None)
        rr = [r for r in rr if np.isclose(r['h_tip_mm'], finest)]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for r in sorted(rr, key=lambda q: (q.get('model') or '', q.get('ell_mm') or 0)):
            label = f"{r.get('model')} ell={r.get('ell_mm')}"
            axes[0].plot([0.1, 0.5, 0.9], [r.get(f'peak_D{t:g}_length_mm', 0) for t in (0.1, 0.5, 0.9)], 'o-', label=label)
        axes[0].set(xlabel='Damage threshold', ylabel='Active damage-zone length (mm)', title=f'{mode}: threshold sensitivity')
        axes[0].grid(alpha=.25); axes[0].legend(fontsize=7)
        # D>=0.5 process-zone length across x mesh sizes for common loading.
        formulations = sorted({(r.get('model'), r.get('ell_mm')) for r in rr}, key=lambda q: (str(q[0]), -1 if q[1] is None else float(q[1])))
        for model, ell in formulations:
            q = [r for r in rows if r.get('mode') == mode and r.get('protocol') == 'common' and
                 r.get('model') == model and r.get('ell_mm') == ell]
            q = sorted(q, key=lambda z: z.get('h_tip_mm', 0), reverse=True)
            if q:
                axes[1].plot([z['h_tip_mm'] for z in q], [z['peak_D0.5_length_mm'] for z in q], 'o-',
                             label=f'{model} ell={ell}')
        axes[1].set(xlabel='Crack-tip x spacing (mm)', ylabel='D ≥ 0.5 zone length (mm)', title=f'{mode}: x-mesh sensitivity')
        axes[1].invert_xaxis(); axes[1].grid(alpha=.25); axes[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / 'plots' / f'{mode}_process_zone_audit.png', dpi=160); plt.close(fig)

    # Representative final profiles for DCB and MIX at the finest x mesh, common loading.
    for mode in ('DCB', 'MIX'):
        candidates = [r for r in rows if r.get('mode') == mode and r.get('protocol') == 'common']
        if not candidates:
            continue
        finest = min(r['h_tip_mm'] for r in candidates)
        fig, ax = plt.subplots(figsize=(9, 4))
        for r in candidates:
            if not np.isclose(r['h_tip_mm'], finest):
                continue
            x, D = fields[r['case']]
            ax.plot(x, D[-1], label=f"{r.get('model')} ell={r.get('ell_mm')}")
        ax.set(xlabel='Cohesive coordinate x (mm)', ylabel='Damage D', title=f'{mode}: final damage profiles, common load')
        ax.grid(alpha=.25); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(out / 'plots' / f'{mode}_final_profiles.png', dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--previous', type=Path, required=True, help='E3B-C standard result directory')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    prev_summary = json.loads((a.previous / 'E3BC_summary.json').read_text())
    if prev_summary.get('completed_cases') != prev_summary.get('expected_cases') or prev_summary.get('solver_errors') != 0:
        raise RuntimeError('E3B-C must be complete with zero solver errors')
    if a.out.exists() and any(a.out.iterdir()):
        raise RuntimeError(f'Protected nonempty output directory: {a.out}')
    a.out.mkdir(parents=True, exist_ok=True); (a.out / 'plots').mkdir()
    cases_dir = a.previous / 'cases'
    rows, fields = [], {}
    for summary_path in sorted(cases_dir.glob('*/summary.json')):
        folder = summary_path.parent
        if not (folder / 'fields.npz').exists():
            continue
        row, x, D = process_case(folder)
        rows.append(row); fields[row['case']] = (x, D)
    if len(rows) != prev_summary['completed_cases']:
        raise RuntimeError(f"Expected {prev_summary['completed_cases']} case fields, found {len(rows)}")
    write_table(a.out / 'process_zone_metrics.csv', rows)
    make_plots(rows, fields, a.out)
    summary = dict(stage='E3B-D', study='postprocess_audit', source_stage='E3B-C',
                   audited_cases=len(rows), thresholds=[0.1, 0.5, 0.9],
                   transverse_mesh_refinement_not_yet_run=True, physical_validation=False,
                   scope='Postprocessing of E3B-C stored cohesive damage fields. Threshold-based active-zone lengths and D>=0.5 front advance are numerical damage proxies, not calibrated crack lengths or proof of physical crack propagation. No FE simulations were rerun.')
    (a.out / 'E3BD_summary.json').write_text(json.dumps(summary, indent=2))
    with zipfile.ZipFile(a.out / 'PF_CZM_04C9E3B_D_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.rglob('*')):
            if p.is_file() and p.suffix in ('.csv', '.json', '.png'):
                z.write(p, p.relative_to(a.out))
    print('E3B-D COMPLETE', flush=True)

if __name__ == '__main__':
    main()
