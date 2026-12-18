#!/usr/bin/env python3
"""EC04A2B1R: scale-matched material enrichment; no learned constitutive law.
Uses the existing A2 FE-FE mechanics, mortar maps, exact geometric mass and
incidence, and diagnostics unchanged. All weights affect enrichment only.
Check reproduces B1; pilot selects a frozen candidate; standard tests it on
disjoint mesh pairs. No PF-CZM or DeepONet training is performed here.
"""
import argparse
import csv
import hashlib
import io
import json
import os
import time
import zipfile
from pathlib import Path

# Avoid nested BLAS oversubscription on small matrices and sparse FE solves.
for _var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np
from scipy.linalg import solve, eigh
import EC04A2_interface_enrichment as A2
A = A2.A
F = A2.F
B = A2.B

STAGE = 'EC04A2B1R'
ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (.04, .08, .16)
ALPHAS = (.25, .5, .75, 1.)
METRICS = ('strong_traction_relative', 'full_weak_relative',
           'reference_trace_relative', 'reference_left_traction_relative',
           'full_mortar_trace_relative', 'full_mortar_energy_norm_error')
# Prespecified thresholds: relative to BOTH fixed geometric baseline and
# same-length geometric baseline, nonaffine held-out evaluations.
TRACTION_GAIN = .02
OTHER_TOL = .05
FLOOR = 1e-12
B1_FIELDS = (*METRICS, 'projected_weak_relative',
             'strong_displacement_relative', 'reference_energy_relative',
             'energy_Nmm', 'energy_above_full_Nmm')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_archive(path, name):
    path = Path(path)
    if path.is_dir():
        return (path / name).read_bytes()
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.startswith('__MACOSX/')
                 and (n == name or n.endswith('/' + name))]
        if len(names) != 1:
            raise ValueError(f'{path}: missing/ambiguous {name}: {names}')
        return z.read(names[0])

def get_json(path, name):
    return json.loads(read_archive(path, name))

def get_csv(path, name):
    return list(csv.DictReader(io.StringIO(read_archive(path, name).decode('utf-8-sig'))))

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def table(path, rows):
    with path.open('w', newline='') as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def spec(kind, ell=None, alpha=None):
    # Kind+ell+alpha uniquely determine each method. Float formatting is
    # deterministic and used for pairing, not for comparisons of tolerances.
    label = kind
    if ell is not None:
        label += f'_L{ell:.3f}'.replace('.', 'p')
    if alpha is not None:
        label += f'_A{alpha:.2f}'.replace('.', 'p')
    return dict(method=label, kind=kind, ell_mm=ell, alpha=alpha)

def geom(ell=.08): return spec('geometric', ell)
def lumped(ell=.08): return spec('lumped', ell)
def raw(ell=.08): return spec('constitutive_raw', ell)
def attenuated(ell=.08): return spec('isotropic_attenuated', ell)
def normalized(ell=.08, alpha=1.): return spec('constitutive_blend', ell, alpha)
def schur(): return spec('schur_diagonal')
def riesz(): return spec('riesz')

def unique(specs):
    return list({s['method']:s for s in specs}.values())

def sweep():
    return unique([schur(), riesz()] + [
        s for ell in LENGTHS for s in
        [geom(ell), lumped(ell), raw(ell), attenuated(ell),
         *(normalized(ell, a) for a in ALPHAS)]])

def material():
    C = np.asarray(F.C, dtype=float)
    # engineering-shear Voigt order [eps_xx, eps_zz, gamma_xz];
    # vertical interface tangent t=(0,1) in coordinates (x,z).
    Bt = np.array([[0., 0.], [0., 1.], [1., 0.]])
    T = Bt.T @ C @ Bt
    Ebulk = float(np.linalg.norm(C, 2))
    Emean = float(np.trace(T)/2)
    require(np.allclose(C, C.T) and eigh(C, eigvals_only=True)[0] > 0,
            'Bulk elastic matrix is not SPD')
    require(eigh(T, eigvals_only=True)[0] > 0, 'Projected material is not SPD')
    return C, Bt, T, Ebulk, Emean

def edge_weight(s, T, Ebulk, Emean):
    I = np.eye(2)
    if s['kind'] in ('geometric', 'lumped'):
        return I
    if s['kind'] == 'constitutive_raw':
        return T/Ebulk
    if s['kind'] == 'isotropic_attenuated':
        return (Emean/Ebulk)*I
    if s['kind'] == 'constitutive_blend':
        a = s['alpha']
        return (1-a)*I + a*T/Emean
    return None

def metric(m, s, T, Ebulk, Emean):
    M, H, K = m['M'], m['H'], m['K']
    kind = s['kind']
    W = edge_weight(s, T, Ebulk, Emean)
    if kind == 'schur_diagonal':
        return np.diag(np.diag(K)), None, None
    if kind == 'riesz':
        return M.copy(), None, None
    # Homogeneous, aligned material: H_C = kron(D^T diag(1/h) D, W).
    # Equivalent to vector incidence and block-diagonal edge weights.
    D = A.inc(len(m['s']))
    Hnew = np.kron(D.T @ np.diag(1/np.diff(m['s'])) @ D, W)
    mass = np.diag(M.sum(axis=1)) if kind == 'lumped' else M
    G = mass + s['ell_mm']**2 * Hnew
    return G, W, Hnew

def operator_audit(m, s, T, Ebulk, Emean, mesh):
    G, W, Hnew = metric(m, s, T, Ebulk, Emean)
    eig = eigh(G, eigvals_only=True)
    asym = A2.norm(G-G.T)/max(A2.norm(G), FLOOR)
    identity_err = 0.
    # Independently assemble incidence form and compare. Verify geometric
    # identity, trace matching, original attenuation and constant nullspace.
    trace_err = 0.
    null_err = 0.
    if W is not None:
        Dv = np.kron(A.inc(len(m['s'])), np.eye(2))
        edge_blocks = np.kron(np.diag(1/np.diff(m['s'])), W)
        identity_err = A2.norm(Hnew-Dv.T@edge_blocks@Dv)/max(A2.norm(Hnew),FLOOR)
        if s['kind'] in ('geometric','lumped'):
            identity_err = max(identity_err, A2.norm(Hnew-m['H'])/max(A2.norm(m['H']),FLOOR))
        target_trace = (2*Emean/Ebulk if s['kind'] in
                        ('constitutive_raw','isotropic_attenuated') else 2.)
        trace_err = abs(float(np.trace(W))-target_trace)
        constant = np.kron(np.ones((len(m['s']),1)), np.eye(2))
        null_err = A2.norm(Hnew@constant)/max(A2.norm(Hnew),FLOOR)
    min_weight = float(eigh(W,eigvals_only=True)[0]) if W is not None else None
    passed = (eig[0] > 0 and asym < 1e-12 and identity_err < 1e-12
              and trace_err < 1e-12 and null_err < 1e-12
              and (min_weight is None or min_weight > 0))
    return G, dict(mesh=mesh, **s, min_eigenvalue=float(eig[0]),
                   max_eigenvalue=float(eig[-1]), condition=float(eig[-1]/eig[0]),
                   symmetry_error=asym, assembly_identity_error=identity_err,
                   weight_trace_error=trace_err, constant_nullspace_error=null_err,
                   weight_11=None if W is None else float(W[0,0]),
                   weight_12=None if W is None else float(W[0,1]),
                   weight_22=None if W is None else float(W[1,1]),
                   min_weight_eig=min_weight,
                   H_norm_ratio=None if Hnew is None else A2.norm(Hnew)/A2.norm(m['H']),
                   metric_pass=bool(passed))

def basis(m, G, rank, g):
    M, K, Z = m['M'], m['K'], m['Z'].copy()
    solves = fallback = 0
    while Z.shape[1] < rank:
        v = A2.reduced(K, g, Z)
        solves += 1
        r = K @ v + g
        vnew = solve(G, -r, assume_a='pos')
        ZZ, ok = A2.add(Z, vnew, M)
        if not ok or A2.norm(r) < 1e-12*max(A2.norm(g), 1e-30):
            ZZ = A2.extend(Z, m['E1'], M, Z.shape[1]+1)
            fallback += 1
        Z = ZZ
    return Z, solves, fallback

def numerical_pass(r):
    return bool(all(np.isfinite(float(x)) for x in r.values()
                    if isinstance(x, (float, np.floating)))
                and r['projected_weak_relative'] < 1e-8
                and r['orthogonality_error'] < 1e-8
                and r['constant_affine_span_error'] < 1e-8
                and r['interior_equilibrium_N'] < 1e-7
                and r['net_force_imbalance_N'] < 1e-7
                and r['net_moment_imbalance_Nmm'] < 1e-7
                and r['work_imbalance_Nmm'] < 1e-9
                and r['energy_above_full_Nmm'] >= -1e-10)

def reference_rows(coarse, fine, kinds):
    rows=[]
    for k in kinds:
        c,r=coarse[k],fine[k]
        rows.append(dict(load=k,coarse_ny=64,coarse_nx=32,
                         fine_ny=128,fine_nx=64,
                         trace_relative_difference=A2.trace_error(c['y'],c['v'],r['y'],r['v']),
                         traction_relative_difference=A2.trace_error(c['y'],solve(c['M'],c['fl']),r['y'],r['traction_left']),
                         energy_relative_difference=abs(c['energy']-r['energy'])/max(r['energy'],FLOOR),
                         coarse_equilibrium_N=c['eq'],fine_equilibrium_N=r['eq']))
    return rows

def transfer_audit(m, mesh):
    V, K, P = m['V'],m['K'],m['P']
    rng=np.random.default_rng(771)
    dv=rng.normal(size=V.shape[1]);f=rng.normal(size=V.shape[0])
    work=abs(float(dv@(V.T@f)-(V@dv)@f))/max(A2.norm(dv)*A2.norm(f),FLOOR)
    comm=float(np.max(abs(A.inc(len(m['t']))@P-m['C']@A.inc(len(m['s'])))))
    const=float(np.max(abs(P@np.ones(len(m['s']))-1)))
    affine=float(np.max(abs(P@m['s']-m['t'])))
    mineig=float(eigh(K,eigvals_only=True)[0])
    return dict(mesh=mesh,virtual_work_probe_error=work,commuting_error=comm,
                constant_error=const,affine_error=affine,min_schur_eig=mineig,
                transfer_pass=bool(max(work,comm,const,affine)<1e-8 and mineig>0))

def key(r): return (r['mesh'],r['load'],r['rank'])
def index(rows): return {(key(r),r['method']):r for r in rows}

def paired(rows):
    ix=index(rows);out=[]
    for r in rows:
        comparisons={'fixed_geometric':geom()['method']}
        if r['ell_mm'] is not None:
            comparisons['same_length_geometric']=geom(r['ell_mm'])['method']
            if r['kind']=='constitutive_raw':
                comparisons['same_attenuation_isotropic']=attenuated(r['ell_mm'])['method']
        for role,name in comparisons.items():
            b=ix.get((key(r),name))
            if b is None or b['method']==r['method']:continue
            d=dict(mesh=r['mesh'],load=r['load'],rank=r['rank'],
                   candidate=r['method'],baseline=name,comparison=role)
            for metric_name in METRICS:
                d[metric_name+'_delta']=r[metric_name]-b[metric_name]
            out.append(d)
    return out

def score(rows, s):
    """Mean of each metric across identical nonaffine mesh/load/rank cases.
    A ratio of means is used, not mean relative gain (unstable near zero)."""
    ix=index(rows)
    group=[r for r in rows if r['method']==s['method'] and r['load']!='affine']
    require(group, 'Missing candidate cases')
    bases=[geom()['method'],geom(s['ell_mm'])['method']]
    out=dict(**s,matched_cases=len(group),numerical_pass=all(r['numerical_pass'] for r in group))
    for tag,name in zip(('fixed','matched'),bases):
        ref=[ix[(key(r),name)] for r in group]
        for metric_name in METRICS:
            x=float(np.mean([r[metric_name] for r in group]))
            y=float(np.mean([r[metric_name] for r in ref]))
            out[metric_name+'_mean']=x
            out[metric_name+'_'+tag+'_mean']=y
            out[metric_name+'_'+tag+'_ratio']=x/max(y,FLOOR)
    others=[m for m in METRICS if m!='strong_traction_relative']
    out['advantage_gate']=bool(out['numerical_pass'] and
        all(out['strong_traction_relative_'+t+'_ratio'] <= 1-TRACTION_GAIN for t in ('fixed','matched'))
        and all(out[m+'_'+t+'_ratio'] <= 1+OTHER_TOL for t in ('fixed','matched') for m in others))
    return out

def reproduce_b1(rows, archived):
    methods={'adaptive_cochain':geom()['method'],
             'adaptive_lumped_filter':lumped()['method'],
             'adaptive_schur_diag':schur()['method'],
             'adaptive_constitutive':raw()['method']}
    out=[]
    for old in archived:
        if old['method'] not in methods:continue
        matches=[r for r in rows if r['mesh']==old['mesh'] and r['load']==old['load']
                 and r['rank']==int(old['rank']) and r['method']==methods[old['method']]]
        require(len(matches)==1, 'B1 regression case missing')
        new=matches[0]
        for k in B1_FIELDS:
            x=float(old[k]);y=float(new[k])
            out.append(dict(legacy_method=old['method'],new_method=new['method'],
                            metric=k,archived=x,recomputed=y,absolute_delta=abs(y-x),
                            regression_pass=bool(np.isclose(x,y,rtol=1e-7,atol=1e-10))))
    require(len(out)==4*len(B1_FIELDS), 'Expected all four B1 controls')
    return out

def plot(o, rows, scores):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    kinds=['geometric','lumped','constitutive_raw','isotropic_attenuated','constitutive_blend']
    for k,metric_name in enumerate(METRICS[:4],1):
        fig, ax=plt.subplots(figsize=(9,4.8))
        for kind in kinds:
            sub=[r for r in rows if r['kind']==kind and r['load']!='affine'
                 and (kind!='constitutive_blend' or r['alpha']==1.)]
            ell=sorted({r['ell_mm'] for r in sub})
            if ell:
                ax.plot(ell,[100*np.mean([r[metric_name] for r in sub if r['ell_mm']==l])
                             for l in ell],'o-',label=kind)
        for kind in ('schur_diagonal','riesz'):
            y=[r[metric_name] for r in rows if r['kind']==kind and r['load']!='affine']
            if y:ax.axhline(100*np.mean(y),ls='--',label=kind)
        ax.set(xlabel='Filter length (mm)',ylabel='Mean relative error / imbalance (%)',
               title=metric_name.replace('_',' '));ax.legend(fontsize=8);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(o/'plots'/f'{k:02d}_{metric_name}.png',dpi=140);plt.close(fig)
    if scores:
        fig,ax=plt.subplots(figsize=(10,5))
        for ell in sorted({r['ell_mm'] for r in scores}):
            sel=sorted([r for r in scores if r['ell_mm']==ell],key=lambda r:r['alpha'])
            ax.plot([r['alpha'] for r in sel],[r['strong_traction_relative_matched_ratio'] for r in sel],
                    'o-',label=f'{ell:g} mm')
        ax.axhline(1.,color='k',ls='--');ax.axhline(1-TRACTION_GAIN,color='gray',ls=':')
        ax.set(xlabel='Material influence alpha',ylabel='Traction imbalance ratio vs same-length geometry',
               title='Scale-matched constitutive ablation');ax.grid(alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(o/'plots'/'05_alpha_ablation.png',dpi=140);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',choices=('check','pilot','standard'),required=True)
    p.add_argument('--previous',type=Path,default=ROOT/'Results'/'EC04A2B1_material_operator_check',
                   help='B1 check folder or result ZIP; required for provenance/regression')
    p.add_argument('--pilot',type=Path,help='B1R pilot result folder or ZIP (standard only)')
    p.add_argument('--out',type=Path,help='New empty output directory')
    a=p.parse_args()
    old=get_json(a.previous,'EC04A2B1_summary.json')
    lock=get_json(a.previous,'source_hashes.json')
    require(old['stage']=='EC04A2B1' and old['study']=='check'
            and old['numerical_passes']==4 and old['operator_audits_passed']==1,
            'Need successful EC04A2B1 check')
    current=dict(script=sha(__file__),EC04A2_script=sha(A2.__file__),
                 EC04A1_script=sha(A.__file__),mechanical_script=sha(F.__file__))
    for n in ('EC04A2_script','EC04A1_script','mechanical_script'):
        require(current[n]==lock[n],f'{n} mismatch with EC04A2B1 check')
    C,Bt,T,Ebulk,Emean=material()
    oldmat=get_json(a.previous,'material_definition.json')
    require(np.allclose(C,oldmat['C_voigt_MPa'],rtol=1e-12,atol=1e-10)
            and np.isclose(Ebulk,oldmat['E_ref_MPa'],rtol=1e-12),
            'B1 material mismatch')
    # Study membership is frozen. Pilot and standard use disjoint mesh pairs;
    # standard excludes the check mesh pair too. Loads/ranks may be shared.
    pairs={'check':[(12,23,True)],
           'pilot':[(6,11,False),(6,11,True),(11,6,True)],
           'standard':[(8,15,False),(10,19,True),(12,23,False),(23,12,True)]}[a.study]
    kinds=['affine','localized'] if a.study=='check' else ['affine','smooth','localized','bending']
    ranks=[6] if a.study=='check' else ([6,10] if a.study=='pilot' else [6,10,12])
    selected=None
    if a.study=='standard':
        require(a.pilot is not None,'--pilot is required for standard')
        pr=get_json(a.pilot,STAGE+'_summary.json')
        require(pr['study']=='pilot' and pr['numerical_pass'] and pr['pilot_advantage_gate'],
                'Pilot did not meet the prespecified selection gate; do not start standard')
        plock=get_json(a.pilot,'source_hashes.json')
        require(all(plock[n]==current[n] for n in current),'Pilot code or source changed')
        selected=pr['selected_candidate']
        require(selected in sweep() and selected['kind']=='constitutive_blend','Invalid selected candidate')
        ell=selected['ell_mm']
        methods=unique([geom(),lumped(),schur(),riesz(),raw(),attenuated(),
                        geom(ell),lumped(ell),raw(ell),attenuated(ell),
                        normalized(ell),selected])
    else:
        methods=sweep()
    o=a.out or ROOT/'Results'/f'{STAGE}_scale_matched_{a.study}'
    require(not o.exists() or (o.is_dir() and not any(o.iterdir())),
            f'Protected nonempty output: {o}')
    (o/'plots').mkdir(parents=True,exist_ok=True)
    (o/'interfaces').mkdir()
    dump(o/'source_hashes.json',{**current,
        'previous_summary_sha256':hashlib.sha256(read_archive(a.previous,'EC04A2B1_summary.json')).hexdigest()})
    dump(o/'material_definition.json',dict(C_voigt_MPa=C.tolist(),B_t=Bt.tolist(),A_interface_MPa=T.tolist(),
        E_bulk_MPa=Ebulk,E_interface_mean_MPa=Emean,raw_weight=(T/Ebulk).tolist(),
        matched_weight=(T/Emean).tolist(),attenuation=Emean/Ebulk,
        equivalent_isotropic_length_at_0p08_mm=.08*np.sqrt(Emean/Ebulk),
        material='K11 aligned plane stress; unchanged physical stiffness'))
    dump(o/'experiment_plan.json',dict(stage=STAGE,study=a.study,pairs=pairs,loads=kinds,
        ranks=ranks,methods=methods,reference_levels=[[64,32],[128,64]],selected_candidate=selected,
        gate=dict(min_relative_traction_gain=TRACTION_GAIN,max_other_metric_increase=OTHER_TOL,
                  comparisons=['fixed 0.08 mm geometry','same-length geometry'],
                  aggregate='ratio of matched nonaffine means; all numerical gates required'),
        scope='Elastic FE-FE interface enrichment only; no change to physical FE stiffness, Hodge, transfer or damage law.'))
    print('Building monolithic references...',flush=True)
    fine=A2.reference(128,64,kinds)
    coarse=A2.reference(64,32,kinds)
    for r in fine.values():r['traction_left']=solve(r['M'],r['fl'],assume_a='pos')
    table(o/'reference_refinement.csv',reference_rows(coarse,fine,kinds))
    rows=[];audits=[];transfers=[];full=[]
    for ns,nt,graded in pairs:
        s,t=A.grid(ns,graded),A.grid(nt,graded)
        m=A2.model(A.build(s,True,ns),A.build(t,False,nt))
        mesh=f'S{ns}_T{nt}_G{int(graded)}'
        transfers.append(transfer_audit(m,mesh))
        K,M,V=m['K'],m['M'],m['V']
        G={}
        for spc in methods:
            G[spc['method']],audit=operator_audit(m,spc,T,Ebulk,Emean,mesh)
            audits.append(audit)
        for k in kinds:
            L,R=m['L'],m['R']
            al,ar=A.load(s,0,k),A.load(t,2,k)
            g=L['C']@al+V.T@(R['C']@ar)
            vfull=solve(K,-g,assume_a='pos')
            _,el,_,_,_=A.state(L,vfull,al)
            _,er,_,_,_=A.state(R,V@vfull,ar)
            fe=el+er
            Zfull=A2.extend(np.empty((len(K),0)),np.eye(len(K)),M,len(K))
            fr,fa=A2.diagnostics(m,k,vfull,g,Zfull,fine[k],vfull,fe)
            full.append(dict(mesh=mesh,load=k,rank=len(K),numerical_pass=numerical_pass(fr),**fr))
            if a.study=='check':
                np.savez_compressed(o/'interfaces'/f'{mesh}_{k}_full.npz',s=s,t=t,P=m['P'],**fa)
            for rank in ranks:
                for spc in methods:
                    start=time.perf_counter()
                    Z,solves,fallback=basis(m,G[spc['method']],rank,g)
                    v=A2.reduced(K,g,Z)
                    r,arr=A2.diagnostics(m,k,v,g,Z,fine[k],vfull,fe)
                    r.update(mesh=mesh,load=k,rank=rank,full_rank=len(K),**spc,
                             enrichment_reduced_solves=solves,rank_fill_fallbacks=fallback,
                             runtime_s=time.perf_counter()-start,
                             numerical_pass=numerical_pass(r),
                             traction_delta_from_full_mortar=r['strong_traction_relative']-fr['strong_traction_relative'])
                    rows.append(r)
                    if a.study=='check':
                        np.savez_compressed(o/'interfaces'/f"{mesh}_{k}_{spc['method']}_R{rank}.npz",
                                            s=s,t=t,P=m['P'],**arr)
        table(o/'case_metrics.csv',rows)
        print(f'{mesh} completed: {len(rows)} rows',flush=True)
    table(o/'material_operator_audit.csv',audits)
    table(o/'transfer_audit.csv',transfers)
    table(o/'full_mortar_controls.csv',full)
    table(o/'paired_comparisons.csv',paired(rows))
    # Explicitly verify B1 replay on the check; never select using that case.
    reg=[]
    if a.study=='check':
        reg=reproduce_b1(rows,get_csv(a.previous,'case_metrics.csv'))
        table(o/'b1_regression.csv',reg)
    expected=len(pairs)*len(kinds)*len(ranks)*len(methods)
    ok=bool(len(rows)==expected and all(r['numerical_pass'] for r in rows)
            and all(r['metric_pass'] for r in audits) and all(r['transfer_pass'] for r in transfers)
            and all(r['numerical_pass'] for r in full) and all(r['regression_pass'] for r in reg))
    scores=[]
    if a.study!='standard':
        scores=[score(rows,s) for s in methods if s['kind']=='constitutive_blend']
        table(o/'candidate_scores.csv',scores)
    else:
        scores=[score(rows,selected)]
        table(o/'frozen_candidate_evaluation.csv',scores)
    # No selection on check. Pilot chooses the best eligible scale-matched
    # candidate by mean traction imbalance; ties resolved deterministically.
    if a.study=='pilot':
        eligible=[r for r in scores if r['advantage_gate']]
        if eligible and ok:
            winner=min(eligible,key=lambda r:(r['strong_traction_relative_mean'],r['method']))
            selected=next(s for s in methods if s['method']==winner['method'])
    pilot_gate=bool(a.study=='pilot' and selected is not None and ok)
    standard_gate=bool(a.study=='standard' and ok and scores[0]['advantage_gate'])
    summary=dict(stage=STAGE,study=a.study,expected_cases=expected,cases=len(rows),
                 numerical_passes=sum(r['numerical_pass'] for r in rows),numerical_pass=ok,
                 operator_audits=len(audits),operator_audits_passed=sum(r['metric_pass'] for r in audits),
                 transfer_audits_passed=sum(r['transfer_pass'] for r in transfers),
                 full_mortar_controls=len(full),b1_regression_checks=len(reg),
                 b1_regression_passes=sum(r['regression_pass'] for r in reg),
                 selected_candidate=selected,pilot_advantage_gate=pilot_gate,
                 standard_advantage_gate=standard_gate,geometric_hodge_changed=False,
                 physical_stiffness_changed=False,learned_operator_trained=False,
                 hybrid_FE_NO_validated=False,physical_validation=False,
                 reference_convergence_certified=False,
                 scope='Numerical K11 aligned plane-stress FE-FE benchmark, material-aware enrichment only.')
    plot(o,rows,scores)
    dump(o/(STAGE+'_summary.json'),summary)
    with zipfile.ZipFile(o/(STAGE+'_results.zip'),'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(o.rglob('*')):
            if f.is_file() and f.suffix!='.zip':z.write(f,f.relative_to(o))
    print(json.dumps(summary,indent=2),flush=True)
    require(ok,'Numerical/audit/regression failure; inspect result files before proceeding')

if __name__=='__main__':
    main()
