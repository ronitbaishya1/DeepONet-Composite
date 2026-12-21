#!/usr/bin/env python3
"""EC04A2B3B2C3: hierarchical multiscale GNN ablation.

Validation-only. Uses the aligned learning_targets.npz produced by EC04A2B3A1B
and the mechanical decoder/metrics from EC04A2B3B2B.py. No test or calibration
split is read. Models: GNN-33 reference, radius-2 GNN, two-level MGNN,
three-level MGNN, and three-level MGNN without global message passing.
"""
import argparse, csv, json, math, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from EC04A2B3B2B import decode, metrics, require, write


def make_grid_edges(n, radius=1):
    src, dst, edge = [], [], []
    offsets = []
    for di in range(-radius, radius + 1):
        for dj in range(-radius, radius + 1):
            if di == 0 and dj == 0:
                continue
            if radius == 1:
                if abs(di) + abs(dj) != 1:
                    continue
            else:
                # Radius-2 graph: 4-neighbour plus diagonals and axial/knight
                # offsets. This increases physical reach without a dense graph.
                if max(abs(di), abs(dj)) > radius:
                    continue
                if abs(di) + abs(dj) > 3:
                    continue
            offsets.append((di, dj))
    for i in range(n):
        for j in range(n):
            d = i * n + j
            for di, dj in offsets:
                ii, jj = i + di, j + dj
                if 0 <= ii < n and 0 <= jj < n:
                    src.append(ii * n + jj)
                    dst.append(d)
                    edge.append([di / max(n - 1, 1), dj / max(n - 1, 1)])
    degree = np.bincount(dst, minlength=n * n).astype(np.float32)
    return (torch.tensor(src, dtype=torch.long),
            torch.tensor(dst, dtype=torch.long),
            torch.tensor(edge, dtype=torch.float32),
            torch.tensor(degree[None, :, None], dtype=torch.float32))


class GridMessageBlock(nn.Module):
    def __init__(self, width, n, radius=1):
        super().__init__()
        src, dst, edge, degree = make_grid_edges(n, radius)
        self.register_buffer('src', src)
        self.register_buffer('dst', dst)
        self.register_buffer('edge', edge)
        self.register_buffer('degree', degree.clamp_min(1.0))
        self.message = nn.Sequential(nn.Linear(2 * width + 2, width), nn.ReLU(),
                                     nn.Linear(width, width))
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(),
                                    nn.Linear(width, width))

    def forward(self, h):
        # h: [batch, nodes, channels]
        b = h.shape[0]
        e = self.edge.unsqueeze(0).expand(b, -1, -1)
        m = self.message(torch.cat((h[:, self.dst], h[:, self.src], e), dim=-1))
        agg = torch.zeros_like(h).index_add(1, self.dst, m)
        agg = agg / self.degree
        return h + self.update(torch.cat((h, agg), dim=-1))


class LocalGNN33(nn.Module):
    """Reference reproducing the C2 three-layer four-neighbour GNN-33."""
    def __init__(self, radius=1):
        super().__init__()
        w, n = 32, 33
        self.lift = nn.Linear(9, w)
        self.blocks = nn.ModuleList([GridMessageBlock(w, n, radius) for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(w * 16 + 1, 128), nn.ReLU(), nn.Linear(128, 153))
        t = torch.linspace(0, 1, n)
        xx, zz = torch.meshgrid(t, t, indexing='ij')
        self.register_buffer('coords', torch.stack((xx, zz), dim=0)[None])
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

    def forward(self, x):
        b = x.shape[0]
        side = x[:, -1:]
        v = x[:, :-1].reshape(b, 33, 33, 6).permute(0, 3, 1, 2)
        v = torch.cat((v, self.coords.expand(b, -1, -1, -1),
                       side[:, :, None, None].expand(-1, -1, 33, 33)), dim=1)
        h = self.lift(v.permute(0, 2, 3, 1).reshape(b, 33 * 33, 9)).relu()
        for block in self.blocks:
            h = block(h)
        h = h.reshape(b, 33, 33, 32).permute(0, 3, 1, 2)
        return self.head(torch.cat((self.pool(h).flatten(1), side), dim=1))


class MultiScaleGNN(nn.Module):
    """Fine 33x33 -> intermediate 11x11 -> global 4x4 graph hierarchy."""
    def __init__(self, levels=3, global_messages=True):
        super().__init__()
        self.levels = levels
        self.global_messages = global_messages
        w = 32
        self.lift = nn.Linear(9, w)
        self.fine = nn.ModuleList([GridMessageBlock(w, 33, 1) for _ in range(2)])
        self.coarse = nn.ModuleList([GridMessageBlock(w, 11, 1) for _ in range(2)])
        if levels == 3 and global_messages:
            self.global_blocks = nn.ModuleList([GridMessageBlock(w, 4, 1) for _ in range(2)])
        else:
            self.global_blocks = nn.ModuleList()
        nstreams = 2 if levels == 2 else 3
        self.head = nn.Sequential(nn.Linear(w * 16 * nstreams + 1, 192), nn.ReLU(),
                                  nn.Linear(192, 128), nn.ReLU(), nn.Linear(128, 153))
        t = torch.linspace(0, 1, 33)
        xx, zz = torch.meshgrid(t, t, indexing='ij')
        self.register_buffer('coords', torch.stack((xx, zz), dim=0)[None])
        self.pool4 = nn.AdaptiveAvgPool2d((4, 4))

    @staticmethod
    def to_nodes(h):
        b, c, n, _ = h.shape
        return h.permute(0, 2, 3, 1).reshape(b, n * n, c)

    @staticmethod
    def to_map(h, n):
        b, _, c = h.shape
        return h.reshape(b, n, n, c).permute(0, 3, 1, 2)

    def forward(self, x):
        b = x.shape[0]
        side = x[:, -1:]
        v = x[:, :-1].reshape(b, 33, 33, 6).permute(0, 3, 1, 2)
        v = torch.cat((v, self.coords.expand(b, -1, -1, -1),
                       side[:, :, None, None].expand(-1, -1, 33, 33)), dim=1)
        hf = self.lift(self.to_nodes(v)).relu()
        for block in self.fine:
            hf = block(hf)
        fine_map = self.to_map(hf, 33)

        # Geometric restriction: average aggregation over 3x3 fine-grid patches.
        coarse_map = F.adaptive_avg_pool2d(fine_map, (11, 11))
        hc = self.to_nodes(coarse_map)
        for block in self.coarse:
            hc = block(hc)
        coarse_map = self.to_map(hc, 11)

        streams = [self.pool4(fine_map).flatten(1),
                   self.pool4(coarse_map).flatten(1)]
        if self.levels == 3:
            global_map = F.adaptive_avg_pool2d(coarse_map, (4, 4))
            if self.global_messages:
                hg = self.to_nodes(global_map)
                for block in self.global_blocks:
                    hg = block(hg)
                global_map = self.to_map(hg, 4)
            streams.append(global_map.flatten(1))
        return self.head(torch.cat((*streams, side), dim=1))


def build_model(name):
    if name == 'GNN-33':
        return LocalGNN33(radius=1)
    if name == 'GNN-33-R2':
        return LocalGNN33(radius=2)
    if name == 'MGNN-2L':
        return MultiScaleGNN(levels=2)
    if name == 'MGNN-3L':
        return MultiScaleGNN(levels=3, global_messages=True)
    if name == 'MGNN-3L-no-global':
        return MultiScaleGNN(levels=3, global_messages=False)
    raise ValueError(f'Unknown model: {name}')


def main(a):
    torch.set_num_threads(a.threads)
    summary_in = json.loads((a.dataset / 'summary.json').read_text())
    require(summary_in.get('numerical_pass', False), 'Parent dataset numerical audit failed')
    if a.study == 'standard':
        require(summary_in.get('training_dataset_ready', False),
                'Standard study requires the expanded training dataset')
    with np.load(a.dataset / 'learning_targets.npz', allow_pickle=False) as d:
        split_all = d['split']
        mask = np.isin(split_all, ['train', 'validation'])
        split = split_all[mask]
        ids = d['realization'][mask]
        side = d['side'][mask]
        X = d['features'][mask]
        Y = d['log_targets'][mask]
        bases = np.stack([d['basis0'], d['basis1']])
    require(X.shape[1:] == (33, 33, 6), f'Expected features (N,33,33,6), got {X.shape}')
    tr, va = split == 'train', split == 'validation'
    require(tr.any() and va.any(), 'Missing train or validation operators')
    require(not set(ids[tr]) & set(ids[va]), 'Realization leakage between train and validation')

    truth = decode(Y[va], 'log')
    ym = Y[tr].mean(0)
    ys = Y[tr].std(0)
    ys = np.where(ys > 1e-10, ys, 1.0)
    ztrain = torch.tensor((Y[tr] - ym) / ys, dtype=torch.float32)

    # Normalize material channels using training samples only; append coordinates
    # and side identifier exactly as in EC04A2B3B2C2.
    mu = X[tr].mean(axis=(0, 1, 2))
    sd = X[tr].std(axis=(0, 1, 2))
    sd = np.where(sd > 1e-12, sd, 1.0)
    Xn = (X - mu) / sd
    Xflat = np.column_stack((Xn.reshape(len(Xn), -1), 2 * side - 1))
    xt = torch.tensor(Xflat[tr], dtype=torch.float32)
    xv = torch.tensor(Xflat[va], dtype=torch.float32)

    out = a.out
    require(not out.exists() or not any(out.iterdir()),
            f'Output folder already exists and is not empty: {out}')
    (out / 'models').mkdir(parents=True, exist_ok=True)
    (out / 'plots').mkdir(parents=True, exist_ok=True)

    model_names = ['GNN-33', 'GNN-33-R2', 'MGNN-2L', 'MGNN-3L', 'MGNN-3L-no-global']
    rows, runrows, hist = [], [], []
    seeds = [42] if a.study == 'check' else [42, 43, 44]
    epochs = 5 if a.study == 'check' else a.epochs
    batch_size = 16

    for name in model_names:
        for seed in seeds:
            torch.manual_seed(seed)
            model = build_model(name)
            optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
            rng = torch.Generator().manual_seed(seed)
            best = None
            start_fit = time.perf_counter()
            for ep in range(1, epochs + 1):
                model.train()
                perm = torch.randperm(len(xt), generator=rng)
                train_sum = 0.0
                for idx in perm.split(batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    pred = model(xt[idx])
                    loss = (pred - ztrain[idx]).square().mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    train_sum += float(loss.detach()) * len(idx)
                if ep == 1 or ep % 5 == 0 or ep == epochs:
                    model.eval()
                    with torch.no_grad():
                        pred_z = torch.cat([model(v) for v in xv.split(batch_size)]).cpu().numpy()
                    pred = decode(pred_z * ys + ym, 'log')
                    rr = [dict(realization=str(r), side=int(si),
                               family=str(r).rsplit('_', 1)[0],
                               **metrics(pp, tt, bases[si]))
                          for r, si, pp, tt in zip(ids[va], side[va], pred, truth)]
                    score = float(np.mean([r['worst_energy'] for r in rr]))
                    hist.append(dict(model=name, seed=seed, epoch=ep,
                                     train_loss=train_sum / len(xt), validation_score=score))
                    if best is None or score < best[0]:
                        best = (score, ep, {k: v.detach().cpu().clone()
                                            for k, v in model.state_dict().items()}, rr)
            fit_seconds = time.perf_counter() - start_fit
            score, best_epoch, state, best_rows = best
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                _ = model(xv[:min(batch_size, len(xv))])
                t0 = time.perf_counter()
                for _ in range(10):
                    _ = torch.cat([model(v) for v in xv.split(batch_size)])
                inference = (time.perf_counter() - t0) / (10 * len(xv))
            params = sum(p.numel() for p in model.parameters())
            torch.save(dict(state=state, model=name, feature_mean=mu, feature_std=sd,
                            target_mean=ym, target_std=ys, bases=bases,
                            input_resolution=33, seed=seed),
                       out / 'models' / f'{name}_{seed}.pt')
            rows.extend(dict(model=name, seed=seed, **r) for r in best_rows)
            runrows.append(dict(model=name, seed=seed, best_epoch=best_epoch,
                                parameters=params, fit_seconds=fit_seconds,
                                inference_seconds_per_operator=inference,
                                **{k: float(np.mean([r[k] for r in best_rows]))
                                   for k in ['stiffness', 'reaction', 'displacement', 'energy', 'worst_energy']},
                                max_worst_energy=max(r['worst_energy'] for r in best_rows),
                                max_symmetry=max(r['symmetry'] for r in best_rows),
                                max_rigid=max(r['rigid'] for r in best_rows),
                                min_eigenvalue=min(r['min_eigenvalue'] for r in best_rows)))
            print(f'{name} seed={seed} best_epoch={best_epoch} '
                  f'mean_generalized_energy={score:.6f} params={params}', flush=True)

    write(out / 'validation.csv', rows)
    write(out / 'runs.csv', runrows)
    write(out / 'history.csv', hist)
    metric_keys = ['stiffness', 'reaction', 'displacement', 'energy', 'worst_energy',
                   'inference_seconds_per_operator']
    aggregate, family = [], []
    for name in model_names:
        q = [r for r in runrows if r['model'] == name]
        aggregate.append(dict(model=name, seeds=len(q), parameters=q[0]['parameters'],
                              **{k: float(np.mean([r[k] for r in q])) for k in metric_keys},
                              worst_energy_seed_std=float(np.std([r['worst_energy'] for r in q])),
                              max_worst_energy=max(r['max_worst_energy'] for r in q),
                              max_symmetry=max(r['max_symmetry'] for r in q),
                              max_rigid=max(r['max_rigid'] for r in q),
                              min_eigenvalue=min(r['min_eigenvalue'] for r in q)))
        for fam in sorted({r['family'] for r in rows}):
            fq = [r for r in rows if r['model'] == name and r['family'] == fam]
            family.append(dict(model=name, family=fam, count=len(fq),
                               **{k: float(np.mean([r[k] for r in fq]))
                                  for k in ['stiffness', 'reaction', 'displacement', 'energy', 'worst_energy']}))
    write(out / 'aggregate.csv', aggregate)
    write(out / 'family.csv', family)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for key in ['stiffness', 'reaction', 'displacement', 'energy', 'worst_energy']:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([r['model'] for r in aggregate], [100 * r[key] for r in aggregate])
        ax.set_ylabel(key.replace('_', ' ') + ' error (%)')
        ax.tick_params(axis='x', rotation=20)
        fig.tight_layout(); fig.savefig(out / 'plots' / f'{key}.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4))
    for name in model_names:
        q = [r for r in hist if r['model'] == name and r['seed'] == 42]
        ax.plot([r['epoch'] for r in q], [100 * r['validation_score'] for r in q], label=name)
    ax.set(xlabel='Epoch', ylabel='Mean generalized energy error (%)')
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(out / 'plots' / 'convergence.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([r['model'] for r in aggregate], [1000 * r['inference_seconds_per_operator'] for r in aggregate])
    ax.set_ylabel('Inference time (ms/operator)'); ax.tick_params(axis='x', rotation=20)
    fig.tight_layout(); fig.savefig(out / 'plots' / 'inference_ms.png', dpi=160); plt.close(fig)

    passed = all(np.isfinite(r[k]) for r in runrows
                 for k in ['stiffness', 'reaction', 'displacement', 'energy', 'worst_energy',
                           'min_eigenvalue', 'max_symmetry', 'max_rigid']) and all(
                 r['min_eigenvalue'] > 0 and r['max_symmetry'] < 1e-8 and r['max_rigid'] < 1e-8
                 for r in runrows)
    summary = dict(stage='EC04A2B3B2C3', study=a.study, models=len(model_names),
                   runs=len(runrows), training_operators=int(tr.sum()),
                   validation_operators=int(va.sum()),
                   best_model=min(aggregate, key=lambda r: r['worst_energy'])['model'],
                   selection_metric='mean worst generalized energy error',
                   numerical_pass=bool(passed), test_evaluated=False,
                   calibration_evaluated=False,
                   note='Validation-only; test and calibration partitions were not loaded.')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    with zipfile.ZipFile(out / 'EC04A2B3B2C3_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.is_file() and p.suffix in ['.csv', '.json', '.png']:
                z.write(p, p.relative_to(out))
    print(json.dumps(summary, indent=2), flush=True)
    require(passed, 'Mechanical numerical audit failed')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--study', choices=['check', 'standard'], required=True)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--weight-decay', type=float, default=0.001)
    main(p.parse_args())
