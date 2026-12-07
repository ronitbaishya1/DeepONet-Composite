#!/usr/bin/env python3
"""C10A1C: fold-safe, physically scaled robust incremental POD-ROM audit.

Uses the locked C10A0B conditional dataset and existing C10A1B/A2B result
folders. No test fold is used for candidate selection. This remains a
conditional one-step surrogate, not autonomous rollout or FE coupling.
"""
import argparse, csv, json, time, zipfile
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.utils.extmath import randomized_svd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_04C10A1_baselines as B
from PF_CZM_04C10A0B_dataset_lock import digest, dump, fresh, table, require


def read_rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))

def write_table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


def transformed_features(d, dt_mode):
    b = d['branch'].astype(np.float64, copy=True)
    x = d['trunk'].astype(np.float64, copy=True)
    ramp = np.asarray(d['g'][:, 9], dtype=np.float64)
    dt = np.asarray(d['g'][:, 1], dtype=np.float64)
    require(np.all(ramp > 0) and np.all(dt > 0), 'Nonpositive ramp or timestep')
    b[:, :2] /= ramp[:, None]
    if dt_mode == 'logdt':
        b[:, 1] = np.log1p(np.maximum(b[:, 1], 0.0) / 0.01)
    x[:, :, 3:5] *= ramp[:, None, None]
    # The branch contains 96 sensor locations, each with the 12 locked node features.
    require((b.shape[1] - 10) == 96 * 12, 'Unexpected branch sensor layout')
    sensor = b[:, 10:].reshape(len(b), 96, 12)
    sensor[:, :, 3:5] *= ramp[:, None, None]
    b[:, 10:] = sensor.reshape(len(b), -1)
    factor = (dt / ramp)[:, None, None]
    return b.astype('float32'), x.astype('float32'), factor.astype('float32')


def robust_location_scale(arrays, floor):
    z = np.concatenate([np.asarray(a).reshape(-1, np.asarray(a).shape[-1]) for a in arrays], axis=0).astype(np.float64)
    med = np.median(z, axis=0)
    mad = 1.4826 * np.median(np.abs(z - med), axis=0)
    std = np.std(z, axis=0)
    scale = np.maximum(mad, 0.10 * std)
    floor = np.broadcast_to(np.asarray(floor, dtype=np.float64), scale.shape)
    scale = np.maximum(scale, floor)
    scale = np.where(np.isfinite(scale) & (scale > 1e-10), scale, 1.0)
    return med.astype('float32'), scale.astype('float32')


def fit_rom(train, dt_mode, clip, alpha, seed):
    raw = {d['case']: transformed_features(d, dt_mode) for d in train}
    b_floor = np.full(raw[train[0]['case']][0].shape[-1], 1e-3, dtype=np.float32)
    # Physical floors for dimensionless time and ramp-scaled rate channels.
    b_floor[1] = 0.05 if dt_mode == 'linear' else 1.0
    for node in range(96):
        b_floor[10 + node * 12 + 3:10 + node * 12 + 5] = 0.02
    x_floor = np.full(raw[train[0]['case']][1].shape[-1], 1e-3, dtype=np.float32)
    x_floor[3:5] = 0.02
    bm, bs = robust_location_scale([raw[d['case']][0] for d in train], b_floor)
    tm, ts = robust_location_scale([raw[d['case']][1] for d in train], x_floor)
    # Fixed physical scaling of normalized time: t/ramp is O(1), dt/ramp is O(1e-2).
    bm[0], bs[0] = 0.5, 0.5
    bm[1], bs[1] = 0.0, (0.05 if dt_mode == 'linear' else 1.0)

    def norm(d):
        if d['case'] in raw:
            b, x, factor = raw[d['case']]
        else:
            b, x, factor = transformed_features(d, dt_mode)
        b = np.clip((b - bm) / bs, -clip, clip)
        x = np.clip((x - tm) / ts, -clip, clip)
        return b.astype('float32'), x.astype('float32'), factor

    def local_input(d):
        b, x, factor = norm(d)
        return np.concatenate([x, np.broadcast_to(b[:, None, :10], (*x.shape[:2], 10))], axis=-1), factor, b

    normalized_targets = []
    for d in train:
        _, factor, _ = local_input(d)
        normalized_targets.append((d['inc'] / factor).reshape(-1, 3))
    scale = np.maximum(np.sqrt(np.mean(np.concatenate(normalized_targets, axis=0) ** 2, axis=0)), 1e-6).astype('float32')

    ff, yy = [], []
    for d in train:
        f, factor, _ = local_input(d)
        ff.append(f.reshape(-1, f.shape[-1]))
        yy.append((d['inc'] / factor / scale).reshape(-1, 3))
    local_reg = Ridge(alpha=alpha).fit(np.concatenate(ff), np.concatenate(yy))

    residuals = []
    for d in train:
        f, factor, _ = local_input(d)
        local = local_reg.predict(f.reshape(-1, f.shape[-1])).reshape(*f.shape[:2], 3)
        residual = (d['inc'] / factor / scale) - local
        residuals.append(B.gridmap(d['coords'], residual, B.CANON).reshape(len(residual), -1))
    r = np.concatenate(residuals, axis=0)
    mu = r.mean(axis=0)
    rank = min(24, len(r) - 1, r.shape[1])
    require(rank >= 1, 'Insufficient training frames for POD')
    _, _, vt = randomized_svd(r - mu, n_components=rank, random_state=seed)
    coefficients = (r - mu) @ vt.T
    branches = [norm(d)[0] for d in train]
    branch_reg = Ridge(alpha=alpha).fit(np.concatenate(branches, axis=0), coefficients)

    def predict(d):
        f, factor, b = local_input(d)
        local = local_reg.predict(f.reshape(-1, f.shape[-1])).reshape(*f.shape[:2], 3)
        residual = (branch_reg.predict(b) @ vt + mu).reshape(len(b), len(B.CANON), 3)
        residual_local = B.gridmap(B.CANON, residual, d['coords'])
        return ((local + residual_local) * scale * factor).astype('float32')

    params = dict(dt_mode=dt_mode, clip=float(clip), alpha=float(alpha), bm=bm, bs=bs, tm=tm, ts=ts,
                  scale=scale, local_coef=local_reg.coef_, local_intercept=local_reg.intercept_,
                  pod_mean=mu, pod_basis=vt, branch_coef=branch_reg.coef_,
                  branch_intercept=branch_reg.intercept_)
    return predict, params


def score(d, pred):
    return B.metric(d, pred, 'candidate', 'validation', 0, 0.0)[0]['increment_Dmax_relative_L2']


def aggregate_rows(rows, folds, model_names):
    out = []
    keys = ['Dmax_RMSE', 'active_Dmax_RMSE', 'increment_Dmax_relative_L2', 'Dmax_raw_RMSE', 'Qhist_RMSE']
    for name in model_names:
        rr = [r for r in rows if r['model'] == name]
        if not rr:
            continue
        item = {'model': name}
        for key in keys:
            by_fold = []
            for f in folds:
                vals = [float(r[key]) for r in rr if r['fold'] == f['test'] and r.get(key) not in ('', None)]
                if vals:
                    by_fold.append(float(np.mean(vals)))
            item[key] = float(np.mean(by_fold)) if by_fold else None
        out.append(item)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lock', type=Path, required=True)
    ap.add_argument('--rom-audit', type=Path, required=True, help='C10A1B result directory')
    ap.add_argument('--graph-ablation', type=Path, required=True, help='C10A2B standard result directory')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--study', choices=['pilot', 'standard'], default='pilot')
    a = ap.parse_args()
    lock = json.loads((a.lock / 'lock.json').read_text())
    old = json.loads((a.rom_audit / 'C10A1B_summary.json').read_text())
    graph = json.loads((a.graph_ablation / 'C10A2B_summary.json').read_text())
    require(lock['conditional_training_ready'], 'Conditional lock gate failed')
    require(old['lock_sha256'] == digest(a.lock / 'lock.json') == graph['lock_sha256'], 'Dataset lock hash mismatch')
    require(old['study'] == 'standard' and graph['study'] == 'standard', 'Use standard A1B and A2B results')
    fresh(a.out)
    (a.out / 'folds').mkdir()
    (a.out / 'plots').mkdir()
    data = [B.load(a.lock, rec) for rec in lock['cases']]
    folds = old['folds'] if a.study == 'standard' else [f for f in old['folds'] if f['test'] in ('BASE_resolution_family', 'SLOW')]
    seeds = old['seeds'] if a.study == 'standard' else [old['seeds'][0]]
    candidates = [('linear', 3.0, 10.0), ('linear', 5.0, 100.0), ('logdt', 3.0, 10.0), ('logdt', 5.0, 100.0)]
    old_rows = read_rows(a.rom_audit / 'metrics.csv')
    graph_rows = read_rows(a.graph_ablation / 'metrics.csv')
    rows, selection = [], []
    for f in folds:
        tr = [d for d in data if d['group'] in f['train']]
        va = [d for d in data if d['group'] == f['validation']]
        te = [d for d in data if d['group'] == f['test']]
        require(tr and va and te, 'Empty fold split')
        for seed in seeds:
            best = None
            for dt_mode, clip, alpha in candidates:
                fn, params = fit_rom(tr, dt_mode, clip, alpha, seed)
                val_score = float(np.mean([score(d, fn(d)) for d in va]))
                selection.append(dict(fold=f['test'], seed=seed, dt_mode=dt_mode, clip=clip, alpha=alpha,
                                      validation_increment_relative_L2=val_score))
                if best is None or val_score < best[0]:
                    best = (val_score, fn, params)
            val_score, fn, params = best
            folder = a.out / 'folds' / f['test'] / f'seed{seed}'
            folder.mkdir(parents=True)
            np.savez_compressed(folder / 'robust_rom.npz', **params)
            dump(folder / 'selection.json', dict(dt_mode=params['dt_mode'], clip=params['clip'], alpha=params['alpha'],
                                                  validation_increment_relative_L2=val_score))
            for d in te:
                pred = fn(d)
                met, clipped = B.metric(d, pred, 'RobustROM_C10A1C', f['test'], seed, 0.0)
                rows.append(met)
                np.savez_compressed(folder / f"{d['case']}_prediction.npz", prediction=clipped,
                                    raw_increment=pred, truth=d['y'], current=d['current'], times=d['times'][1:])
            print(f"{f['test']} seed{seed}: selected {params['dt_mode']} clip={params['clip']} alpha={params['alpha']} val={val_score:.6g}", flush=True)
    # Add directly matched published baselines from the preceding standard runs.
    wanted_old = {'ValidationSelectedROM'}
    wanted_graph = {'Graph_DeepONet_replay', 'PointMatched_replay'}
    for r in old_rows:
        if r['model'] in wanted_old and r['fold'] in {f['test'] for f in folds} and int(r['seed']) in seeds:
            rows.append(dict(r, model='C10A1B_' + r['model']))
    for r in graph_rows:
        if r['model'] in wanted_graph and r['fold'] in {f['test'] for f in folds} and int(r['seed']) in seeds:
            rows.append(dict(r, model='C10A2B_' + r['model']))
    write_table(a.out / 'metrics.csv', rows)
    write_table(a.out / 'validation_candidates.csv', selection)
    names = sorted({r['model'] for r in rows})
    agg = aggregate_rows(rows, folds, names)
    write_table(a.out / 'aggregate.csv', agg)
    # Fold-matched visual comparison; SLOW is plotted separately because of its scale.
    keys = ['increment_Dmax_relative_L2', 'Dmax_RMSE', 'active_Dmax_RMSE']
    for fold in [f['test'] for f in folds]:
        rr = [r for r in rows if r['fold'] == fold]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, key in zip(axes, keys):
            ns = [r['model'] for r in rr]
            vals = [float(r[key]) for r in rr]
            ax.bar(range(len(ns)), vals)
            ax.set_title(key)
            ax.set_xticks(range(len(ns)), ns, rotation=70, ha='right', fontsize=7)
            ax.grid(axis='y', alpha=.2)
        fig.tight_layout()
        fig.savefig(a.out / 'plots' / f"{fold}_comparison.png", dpi=150)
        plt.close(fig)
    dump(a.out / 'C10A1C_summary.json', dict(stage='C10A1C', study=a.study, folds=folds, seeds=seeds,
         lock_sha256=digest(a.lock / 'lock.json'), previous_rom_summary_sha256=digest(a.rom_audit / 'C10A1B_summary.json'),
         graph_summary_sha256=digest(a.graph_ablation / 'C10A2B_summary.json'), candidates=candidates,
         selected=[r for r in selection if any(r['fold'] == f['test'] for f in folds)], aggregate=agg,
         scope='Conditional one-step robust incremental POD-ROM. Robust feature scaling and fixed dimensionless time scaling; selection uses validation only. No autonomous rollout, no independent randomized physical validation, no FE coupling.'))
    with zipfile.ZipFile(a.out / 'PF_CZM_04C10A1C_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.rglob('*')):
            if p.is_file() and p.suffix in ('.csv', '.json', '.png', '.npz'):
                z.write(p, p.relative_to(a.out))
    print('C10A1C COMPLETE', flush=True)

if __name__ == '__main__':
    main()
