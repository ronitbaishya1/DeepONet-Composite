from __future__ import print_function
"""R5C: audit existing R5B oracle FE subdomains; never a coupled FE-NO solve.
Abaqus Python 3 / standard library + odbAccess. Output forces are constrained-cut
reaction diagnostics, NOT full-domain cut tractions. Commands supplied in chat.
"""
import argparse
import csv
import json
import math
import re
from pathlib import Path

TAG = 'H5C9I_D10P_R5C'
R5B = 'H5C9I_D10P_R5B'
JOBS = {'X': 'H5C9I_D10P_R5B_FE_LEFT_ORACLE_045',
        'XY': 'H5C9I_D10P_R5B_FE_LEFT_XY_ORACLE_045'}
ENERGIES = ('ALLIE', 'ALLKE', 'ALLAE', 'ALLSE', 'ALLWK', 'ETOTAL')
MOMENT_ORIGIN = (6.25, 2., 4.)


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def mesh_nodes(path):
    require(path.is_file(), 'Missing R5B input: ' + str(path))
    rows = path.read_text(errors='replace').splitlines()
    start = next((i for i, r in enumerate(rows) if r.strip().upper() == '*NODE'), None)
    require(start is not None, 'Missing *NODE in ' + str(path))
    d = {}
    for line in rows[start + 1:]:
        s = line.strip()
        if s.startswith('*'):
            break
        if not s:
            continue
        p = [v.strip() for v in s.split(',')]
        require(len(p) >= 4, 'Bad node record: ' + s)
        lab = int(p[0])
        require(lab not in d, 'Repeated node label ' + str(lab))
        d[lab] = tuple(float(x) for x in p[1:4])
    return d


def cut_groups(mesh, case):
    left = {n for n, c in mesh.items() if abs(c[0] - 3.5) < 1e-7}
    right = {n for n, c in mesh.items() if abs(c[0] - 9.) < 1e-7}
    groups = {'X_LEFT': left, 'X_RIGHT': right}
    if case == 'XY':
        upper = {n for n, c in mesh.items() if abs(c[1] - 3.) < 1e-7} - left - right
        groups['Y_TOP'] = upper
    expected = {'X': (3060, [90, 90]), 'XY': (2380, [70, 70, 160])}[case]
    require(len(mesh) == expected[0], 'Unexpected R5B node count: %s %d' % (case, len(mesh)))
    require([len(s) for s in groups.values()] == expected[1],
            'Unexpected cut groups %s: %s' % (case, {k: len(v) for k, v in groups.items()}))
    require(sum(len(v) for v in groups.values()) == len(set.union(*groups.values())),
            'Cut-group corner double-counting')
    return groups


def last_step(odb):
    names = list(odb.steps.keys())
    require(names, 'No steps in ODB')
    return odb.steps[names[-1]]


def field_map(frame, name, coords):
    require(name in frame.fieldOutputs.keys(), 'ODB field missing: ' + name)
    out = {}
    for v in frame.fieldOutputs[name].values:
        if not hasattr(v, 'nodeLabel'):
            continue
        n = int(v.nodeLabel)
        if n not in coords:
            continue
        a = tuple(float(x) for x in v.data[:3])
        if n in out and any(abs(x-y) > 1e-8 for x, y in zip(out[n], a)):
            raise RuntimeError('Conflicting node labels across ODB instances for node ' + str(n))
        out[n] = a
    return out


def read_energies(step):
    candidates = []
    for k in step.historyRegions.keys():
        reg = step.historyRegions[k]
        hk = set(reg.historyOutputs.keys())
        count = sum(v in hk for v in ENERGIES)
        if count:
            candidates.append((count, k, reg))
    if not candidates:
        return {}, {'region': None, 'missing': list(ENERGIES)}
    candidates.sort(key=lambda x: (-x[0], 'ASSEMBLY' not in x[1].upper(), x[1]))
    reg = candidates[0][2]
    dat = {}
    for key in ENERGIES:
        if key in reg.historyOutputs.keys():
            dat[key] = [(float(t), float(y)) for t, y in reg.historyOutputs[key].data]
    return dat, {'region': candidates[0][1], 'missing': [e for e in ENERGIES if e not in dat]}


def interp(hist, t):
    if not hist:
        return None
    if t <= hist[0][0]:
        return hist[0][1]
    if t >= hist[-1][0]:
        return hist[-1][1]
    lo = 0
    hi = len(hist) - 1
    while hi - lo > 1:
        m = (lo + hi) // 2
        if hist[m][0] <= t:
            lo = m
        else:
            hi = m
    dt = hist[hi][0] - hist[lo][0]
    return hist[lo][1] + (t-hist[lo][0])*(hist[hi][1]-hist[lo][1])/dt if dt else hist[lo][1]


def solver_wallclock(sta):
    if not sta.is_file():
        return None, False
    s = sta.read_text(errors='replace')
    vals = re.findall(r'WALLCLOCK\s+TIME\s*\(SEC\)\s*=\s*([\d.]+)', s, flags=re.I)
    success = 'THE ANALYSIS HAS COMPLETED SUCCESSFULLY' in s
    return float(vals[-1]) if vals else None, success


def write_csv(path, rows):
    require(rows, 'Refusing to write empty CSV ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def case_data(root, case, job):
    model = root / 'H5C9I_D10P_R5B_MODELS' / (job + '.inp')
    coords = mesh_nodes(model)
    cuts = cut_groups(coords, case)
    path = root / 'results' / R5B / 'solver' / (job + '.odb')
    require(path.is_file(), 'Missing R5B ODB: ' + str(path))
    from odbAccess import openOdb
    odb = openOdb(path=str(path), readOnly=True)
    try:
        step = last_step(odb)
        frames = step.frames
        require(len(frames) >= 3, 'Not enough ODB frames in ' + job)
        energies, energy_meta = read_energies(step)
        out_cut = []
        out_energy = []
        out_nodes = []
        prior = {}
        work_cumulative = {k: 0. for k in cuts}
        for frame_i, frame in enumerate(frames):
            t = float(frame.frameValue)
            U = field_map(frame, 'U', coords)
            RF = field_map(frame, 'RF', coords)
            required_nodes = set().union(*cuts.values())
            require(required_nodes.issubset(U), 'Missing %d cut U nodes at frame %d' % (len(required_nodes-set(U)), frame_i))
            require(required_nodes.issubset(RF), 'Missing %d cut RF nodes at frame %d' % (len(required_nodes-set(RF)), frame_i))
            for key, nodes in cuts.items():
                ftotal = [0., 0., 0.]
                mtotal = [0., 0., 0.]
                meanu = [0., 0., 0.]
                dW = 0.
                for n in sorted(nodes):
                    F = RF[n]
                    u = U[n]
                    r = tuple(coords[n][j] - MOMENT_ORIGIN[j] for j in range(3))
                    for j in range(3):
                        ftotal[j] += F[j]
                        meanu[j] += u[j]
                    mtotal[0] += r[1]*F[2]-r[2]*F[1]
                    mtotal[1] += r[2]*F[0]-r[0]*F[2]
                    mtotal[2] += r[0]*F[1]-r[1]*F[0]
                    pk = (key, n)
                    if pk in prior:
                        uprev, fprev = prior[pk]
                        dW += sum(.5*(F[j]+fprev[j])*(u[j]-uprev[j]) for j in range(3))
                    prior[pk] = (u, F)
                    if frame_i == len(frames)-1:
                        out_nodes.append({'case':case,'cut':key,'node_label':n,
                            'x_mm':coords[n][0], 'y_mm':coords[n][1], 'z_mm':coords[n][2],
                            'U1_mm':u[0], 'U2_mm':u[1], 'U3_mm':u[2],
                            'RF1_N':F[0], 'RF2_N':F[1], 'RF3_N':F[2]})
                work_cumulative[key] += dW
                out_cut.append({'case':case,'frame':frame_i,'time_s':t,'cut':key,'nodes':len(nodes),
                    'FX_N':ftotal[0],'FY_N':ftotal[1],'FZ_N':ftotal[2],
                    'MX_Nmm':mtotal[0],'MY_Nmm':mtotal[1],'MZ_Nmm':mtotal[2],
                    'mean_U1_mm':meanu[0]/len(nodes),'mean_U2_mm':meanu[1]/len(nodes),
                    'mean_U3_mm':meanu[2]/len(nodes),
                    'incremental_cut_work_Nmm':dW,
                    'cumulative_cut_work_Nmm':work_cumulative[key]})
            v = {k: interp(x, t) for k, x in energies.items()}
            ie = v.get('ALLIE')
            ke = v.get('ALLKE')
            wk = v.get('ALLWK')
            et = v.get('ETOTAL')
            out_energy.append({'case':case,'frame':frame_i,'time_s':t,
                **{k+'_Nmm':v.get(k) for k in ENERGIES},
                'KE_over_IE_pct':100.*ke/abs(ie) if ke is not None and ie is not None and abs(ie)>1e-12 else None,
                'ETOTAL_over_WK_pct':100.*abs(et)/abs(wk) if et is not None and wk is not None and abs(wk)>1e-9 else None,
                'sum_cut_work_Nmm':sum(work_cumulative.values())})
        wall, completed = solver_wallclock(root / 'results' / R5B / 'solver' / (job+'.sta'))
        require(completed, 'R5B .sta does not confirm successful completion for '+job)
        require(abs(out_energy[-1]['time_s']-0.025500018)<0.0001, 'Unexpected R5B end time')
        return out_cut, out_energy, out_nodes, {
            'case':case, 'job':job, 'frames':len(frames), 'node_count':len(coords),
            'cuts':{k:len(v) for k,v in cuts.items()},'end_time_s':out_energy[-1]['time_s'],
            'history_output':energy_meta,'wallclock_sec':wall,'solver_completed':completed,
            'final_cut_work_Nmm':work_cumulative,
            'final_energy_row':out_energy[-1],
            'force_interpretation':'RF at prescribed cut nodes is external reaction; not independently validated full-domain traction',
            'work_interpretation':'Cumulative RF dot dU at field frames is a coarse sampled diagnostic; not exact work or ALLWK',
            'moment_origin_mm':MOMENT_ORIGIN}
    finally:
        odb.close()


def inspect_odb(root):
    from odbAccess import openOdb
    for case,job in JOBS.items():
        path=root/'results'/R5B/'solver'/(job+'.odb')
        require(path.is_file(), 'Missing '+str(path))
        odb=openOdb(path=str(path),readOnly=True)
        try:
            step=last_step(odb)
            e, meta=read_energies(step)
            print('INSPECT',case,'frames',len(step.frames), 'end',step.frames[-1].frameValue,
                  'field',list(step.frames[-1].fieldOutputs.keys()),
                  'energy_region',meta['region'],'missing_energy',meta['missing'])
        finally:odb.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('selftest','inspect','extract'))
    p.add_argument('--root',default='.')
    a=p.parse_args();root=Path(a.root).expanduser().resolve()
    for case,job in JOBS.items():
        n=mesh_nodes(root/'H5C9I_D10P_R5B_MODELS'/(job+'.inp'))
        groups=cut_groups(n,case)
        print('GEOMETRY',case,'beam_nodes',len(n),'cut_nodes', {k:len(v) for k,v in groups.items()})
    if a.stage=='selftest':
        assert abs(interp([(0,0),(2,4)],1)-2.)<1e-12
        print('R5C SELFTEST PASS: geometry + interpolation + corner ownership')
        return
    if a.stage=='inspect':
        inspect_odb(root)
        return
    cuts=[];energy=[];nodes=[];audit={}
    for case,job in JOBS.items():
        c,e,n,s=case_data(root,case,job)
        cuts+=c;energy+=e;nodes+=n;audit[case]=s
        print('EXTRACT',case,'end KE/IE %',s['final_energy_row'].get('KE_over_IE_pct'),
              'end ETOTAL/WK %',s['final_energy_row'].get('ETOTAL_over_WK_pct'),
              'wallclock',s['wallclock_sec'])
    dest=root/'results'/TAG
    write_csv(dest/'csv'/'R5C_cut_force_moment_work.csv',cuts)
    write_csv(dest/'csv'/'R5C_energy_history.csv',energy)
    write_csv(dest/'csv'/'R5C_final_cut_nodal_RF_U.csv',nodes)
    (dest/'summaries').mkdir(parents=True,exist_ok=True)
    (dest/'summaries'/'R5C_windows_audit.json').write_text(json.dumps({
        'scope':'R5B oracle subdomains, no real FE-NO coupling',
        'cases':audit,'reactions_not_true_interface_tractions':True,
        'no_runtime_savings_claim':True},indent=2))
    print('R5C EXPORT PASS',dest)

if __name__=='__main__':main()
