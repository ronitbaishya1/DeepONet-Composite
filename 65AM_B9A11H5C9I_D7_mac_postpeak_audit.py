import argparse
import csv
import json
import math
from pathlib import Path


def locate(root, suffix):
    name = 'H5C9I_D1_diag_visco_' + suffix + '_history.csv'
    candidates = [root / 'H5C9I_D1_visco_exports' / name, root / name]
    for path in candidates:
        if path.is_file():
            return path
    return None


def load(path):
    with path.open(newline='') as file:
        data = list(csv.DictReader(file))
    if not data:
        raise RuntimeError('CSV is empty: ' + str(path))
    for row in data:
        for k, v in row.items():
            if k != 'job':
                row[k] = float(v)
    data.sort(key=lambda r: r['deflection_mm'])
    return data


def closest(rows, u):
    return min(rows, key=lambda row: abs(row['deflection_mm'] - u))


def summary(rows):
    r0 = closest(rows, 0.4875)
    r1 = closest(rows, 0.49375)
    last = rows[-1]
    first_damage = next((r for r in rows if r['damage_max'] > 0.01), None)
    maximum = max(rows, key=lambda r:r['load_N'])
    keys = ('load_N', 'delamination_fraction', 'ALLCD_Nmm', 'ALLIE_Nmm')
    return {
        'frames': len(rows),
        'first_SDEG_above_0p01_displacement_mm': None if first_damage is None else first_damage['deflection_mm'],
        'max_recorded_load_N': maximum['load_N'],
        'max_load_displacement_mm': maximum['deflection_mm'],
        'before_jump_at_0p4875mm': {k: r0[k] for k in keys},
        'after_jump_at_0p49375mm': {k: r1[k] for k in keys},
        'jump_load_change_N': r1['load_N'] - r0['load_N'],
        'jump_dissipation_change_Nmm': r1['ALLCD_Nmm'] - r0['ALLCD_Nmm'],
        'jump_degraded_fraction_change': r1['delamination_fraction'] - r0['delamination_fraction'],
        'final_load_N': last['load_N'],
        'final_degraded_fraction': last['delamination_fraction'],
        'final_ALLCD_over_ALLIE': last['regularization_ratio'],
        'final_ALLWK_minus_ALLIE_Nmm': last['ALLWK_Nmm'] - last['ALLIE_Nmm'],
        'damage_initiation_history_available': any(math.isfinite(row['damage_init_max']) for row in rows),
    }


def make_plot(out, low, high, name, key, title, ylabel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for rows, label in [(low,'viscosity 1e-5'),(high,'viscosity 1e-4')]:
        r = [row for row in rows if row['deflection_mm'] >= 0.44]
        ax.plot([a['deflection_mm'] for a in r], [a[key] for a in r], '-o', ms=4, label=label)
    ax.axvspan(0.4875, 0.49375, alpha=0.11, color='gray', label='branch divergence')
    ax.set_xlabel('Applied midspan displacement (mm)')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / name, dpi=170)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage', choices=['selftest','check','run'], required=True)
    p.add_argument('--project', default='.')
    a=p.parse_args()
    if a.stage == 'selftest':
        s = summary([{'deflection_mm':u,'load_N':1000*u, 'damage_max':0.1,
                      'delamination_fraction':u, 'ALLCD_Nmm':u*2,'ALLIE_Nmm':u*4,
                      'ALLWK_Nmm':u*4,'regularization_ratio':0.5,
                      'damage_init_max':float('nan')} for u in [0.45,0.4875,0.49375,0.5]])
        assert s['frames'] == 4 and not s['damage_initiation_history_available']
        print('SELFTEST PASS: postpeak metrics, missing-initiation detection')
        return
    root=Path(a.project).expanduser().resolve()
    lowpath=locate(root,'1e-5'); highpath=locate(root,'1e-4')
    if not lowpath or not highpath:
        print('NOT READY: both H5C9I_D1_diag_visco_*_history.csv files are required')
        print('Expected in project root or H5C9I_D1_visco_exports subfolder')
        raise SystemExit(2)
    low=load(lowpath); high=load(highpath)
    for rows in (low,high):
        needed=['load_N','deflection_mm','ALLCD_Nmm','ALLIE_Nmm','ALLWK_Nmm',
                'regularization_ratio','damage_max','delamination_fraction','damage_init_max']
        if any(k not in rows[0] for k in needed):
            raise RuntimeError('Required history CSV fields missing')
    print('CHECK PASS: both CSVs exist; %s and %s frames' % (len(low), len(high)))
    if a.stage == 'check':
        return
    out=root/'results'/'65AM_B9_coupled_feasibility'/'B9A11H5C9I'/'postpeak_viscosity_audit01'
    out.mkdir(parents=True,exist_ok=True)
    results={'viscosity_1e-5':summary(low),'viscosity_1e-4':summary(high)}
    results['comparison']={
       'terminal_force_difference_N':results['viscosity_1e-4']['final_load_N']-results['viscosity_1e-5']['final_load_N'],
       'terminal_degraded_fraction_difference':results['viscosity_1e-5']['final_degraded_fraction']-results['viscosity_1e-4']['final_degraded_fraction'],
       'recommendation':'Do not select final FEM reference before resolving postpeak branch divergence and checking mesh/time/viscosity sensitivity'
    }
    (out/'H5C9I_D7_audit_summary.json').write_text(json.dumps(results,indent=2)+'\n')
    make_plot(out,low,high,'H5C9I_D7_01_postpeak_force.png','load_N','Viscosity sensitivity: local postpeak response','Reaction force (N)')
    make_plot(out,low,high,'H5C9I_D7_02_postpeak_viscous_energy.png','ALLCD_Nmm','Regularization dissipation near branch divergence','ALLCD (N mm)')
    make_plot(out,low,high,'H5C9I_D7_03_postpeak_delamination.png','delamination_fraction','Nearly complete cohesive degradation','SDEG >= 0.95 element fraction')
    print('AUDIT FINISHED:', out)
    print('Final force difference: %.2f N' % results['comparison']['terminal_force_difference_N'])
    print('Damage-initiation history available:',results['viscosity_1e-5']['damage_initiation_history_available'],results['viscosity_1e-4']['damage_initiation_history_available'])

if __name__ == '__main__':
    main()
