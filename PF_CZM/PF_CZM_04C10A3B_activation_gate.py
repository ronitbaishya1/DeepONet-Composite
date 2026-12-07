#!/usr/bin/env python3
"""C10A3B: supervised, causal activation-gated Graph-DeepONet pilot.

The activation label is derived from the next-state target ONLY for training
loss construction and evaluation. It is never supplied as an inference input.
This is a learned activation gate, not an exact thermodynamic complementarity
law; no claim of energy admissibility is made.
"""
import argparse, csv, json, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import PF_CZM_04C10A1_baselines as B
import PF_CZM_04C10A2_graph_ablation as G
from PF_CZM_04C10A0B_dataset_lock import digest, dump, fresh, table, require

ACTIVE_TOL = 1e-4

def write_table(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader(); w.writerows(rows)


class ActivationNet(nn.Module):
    def __init__(self, nb, nt, mode):
        super().__init__()
        self.core = G.Extended(nb, nt, mode)
        self.global_context = nn.Sequential(nn.Linear(nb, 64), nn.Tanh())
        self.gate = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))

    def forward(self, b, x, idx, weights):
        h = self.core.start(x)
        for block in self.core.blocks:
            h = block(h, idx, weights, self.core.mode == 'PointMatched')
        branch = self.core.branch(b).reshape(-1, 3, self.core.p)
        trunk = self.core.end(h).reshape(x.shape[0], x.shape[1], 3, self.core.p)
        raw = torch.einsum('bcp,bncp->bnc', branch, trunk) / np.sqrt(self.core.p) + self.core.bias
        ctx = self.global_context(b)[:, None, :].expand(-1, x.shape[1], -1)
        logits = self.gate(torch.cat([h, ctx], dim=-1)).squeeze(-1)
        return raw, logits


def choose_device(requested):
    if requested == 'cpu':
        return torch.device('cpu')
    if requested == 'mps':
        require(torch.backends.mps.is_available(), 'MPS requested but unavailable in this PyTorch installation')
        return torch.device('mps')
    if requested == 'auto' and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def make_pack(d, ck, mode, seed, device):
    b, x = B.normalize(d, *[ck[k] for k in ('bm', 'bs', 'tm', 'ts')])
    if mode == 'PointMatched':
        idx = weights = None
    else:
        idx, weights, _ = G.graph_arrays(d, 'Graph_DeepONet', seed)
        idx, weights = idx.to(device), weights.to(device)
    return dict(b=torch.as_tensor(b, dtype=torch.float32, device=device),
                x=torch.as_tensor(x, dtype=torch.float32, device=device),
                current=torch.as_tensor(d['current'], dtype=torch.float32, device=device),
                target=torch.as_tensor(d['inc'], dtype=torch.float32, device=device),
                area=torch.as_tensor(d['area'] / d['area'].sum(), dtype=torch.float32, device=device),
                idx=idx, weights=weights)


def constrained_increment(raw_normalized, logits, current, scale):
    raw = raw_normalized * scale
    gate = torch.sigmoid(logits)
    dmax = torch.relu(raw[..., 1]) * gate
    dmax = torch.minimum(dmax, torch.clamp(1.0 - current[..., 1], min=0.0))
    dmean = torch.relu(raw[..., 0]) * gate
    dmean = torch.minimum(dmean, torch.clamp(current[..., 1] + dmax - current[..., 0], min=0.0))
    qinc = torch.relu(raw[..., 2])
    return torch.stack([dmean, dmax, qinc], dim=-1), gate


def infer(model, pack, scale, batch=4):
    model.eval()
    outputs, probs, raw_all = [], [], []
    with torch.no_grad():
        for i in range(0, len(pack['b']), batch):
            sl = slice(i, min(i + batch, len(pack['b'])))
            raw, logits = model(pack['b'][sl], pack['x'][sl], pack['idx'], pack['weights'])
            pred, prob = constrained_increment(raw, logits, pack['current'][sl], scale)
            outputs.append(pred.detach().cpu().numpy())
            probs.append(prob.detach().cpu().numpy())
            raw_all.append((raw * scale).detach().cpu().numpy())
    return np.concatenate(outputs), np.concatenate(probs), np.concatenate(raw_all)


def gate_metrics(d, pred, prob, fold, seed, model_name, fit_s, nparam, epoch, lam_gate, lam_inactive):
    truth = d['inc'][..., 1] > ACTIVE_TOL
    estimate = prob >= 0.5
    tp = int(np.sum(truth & estimate)); fp = int(np.sum(~truth & estimate))
    fn = int(np.sum(truth & ~estimate)); tn = int(np.sum(~truth & ~estimate))
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    fpr = fp / max(fp + tn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    inactive = ~truth
    w = d['area'] / d['area'].sum()
    den = np.sum(inactive * w[None, :])
    inactive_rmse = float(np.sqrt(np.sum((pred[..., 1] - d['inc'][..., 1]) ** 2 * inactive * w[None, :]) / max(den, 1e-30)))
    met, clipped = B.metric(d, pred, model_name, fold, seed, 0.0)
    met.update(gate_precision=float(precision), gate_recall=float(recall), gate_f1=float(f1), gate_false_positive_rate=float(fpr),
               gate_tp=tp, gate_fp=fp, gate_fn=fn, gate_tn=tn, inactive_Dmax_increment_RMSE=inactive_rmse,
               mean_gate_probability_active=float(prob[truth].mean()) if truth.any() else None,
               mean_gate_probability_inactive=float(prob[~truth].mean()) if (~truth).any() else None,
               train_seconds=float(fit_s), trainable_parameters=int(nparam), best_epoch=int(epoch),
               lambda_gate=float(lam_gate), lambda_inactive=float(lam_inactive), active_tolerance=ACTIVE_TOL)
    return met, clipped


def fit_model(train, val, test, ck, mode, seed, epochs, steps, lam_gate, lam_inactive, device, folder):
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    model = ActivationNet(len(ck['bm']), len(ck['tm']), mode).to(device)
    model.core.load_state_dict(ck['model'])
    scale = torch.as_tensor(ck['scale'], dtype=torch.float32, device=device)
    packs = {d['case']: make_pack(d, ck, mode, seed, device) for d in train + val + test}
    pos = sum(int(np.sum(d['inc'][..., 1] > ACTIVE_TOL)) for d in train)
    total = sum(int(d['inc'].shape[0] * d['inc'].shape[1]) for d in train)
    neg = max(total - pos, 1)
    pos_weight = torch.tensor(min(20.0, max(1.0, neg / max(pos, 1))), dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    groups = sorted({d['group'] for d in train})
    by_group = {g: [d for d in train if d['group'] == g] for g in groups}
    best = None
    history = []
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train(); losses = []; regressions = []; gate_losses = []; inactive_losses = []
        for _ in range(steps):
            group = groups[np_rng.integers(len(groups))]
            d = by_group[group][np_rng.integers(len(by_group[group]))]
            p = packs[d['case']]
            ids = torch.as_tensor(np_rng.integers(len(p['b']), size=4), dtype=torch.long, device=device)
            raw, logits = model(p['b'][ids], p['x'][ids], p['idx'], p['weights'])
            pred, _ = constrained_increment(raw, logits, p['current'][ids], scale)
            y = p['target'][ids]
            reg = (((pred - y) / scale) ** 2).mean(-1)
            reg = (reg * p['area'][None, :]).sum(-1).mean()
            labels = (y[..., 1] > ACTIVE_TOL).float()
            bce = F.binary_cross_entropy_with_logits(logits, labels, reduction='none', pos_weight=pos_weight)
            bce = (bce * p['area'][None, :]).sum(-1).mean()
            inactive = 1.0 - labels
            inact = ((torch.relu(raw[..., 1]) ** 2) * inactive * p['area'][None, :]).sum(-1).mean()
            loss = reg + lam_gate * bce + lam_inactive * inact
            require(torch.isfinite(loss).item(), 'Nonfinite activation-gate loss')
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
            losses.append(float(loss.detach().cpu())); regressions.append(float(reg.detach().cpu()))
            gate_losses.append(float(bce.detach().cpu())); inactive_losses.append(float(inact.detach().cpu()))
        model.eval(); val_scores = []
        with torch.no_grad():
            for d in val:
                p = packs[d['case']]
                pred, _, _ = infer(model, p, scale)
                val_scores.append(float(np.mean(np.sum(((pred - d['inc']) / ck['scale']) ** 2 *
                                  (d['area'] / d['area'].sum())[None, :, None], axis=1))))
        val_score = float(np.mean(val_scores))
        history.append(dict(epoch=epoch + 1, train_loss=float(np.mean(losses)), regression_loss=float(np.mean(regressions)),
                            gate_bce=float(np.mean(gate_losses)), inactive_penalty=float(np.mean(inactive_losses)),
                            validation_regression_loss=val_score))
        if best is None or val_score < best[0]:
            best = (val_score, {k: v.detach().clone() for k, v in model.state_dict().items()}, epoch + 1)
    model.load_state_dict(best[1])
    fit_s = time.perf_counter() - start
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'training.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(history[0])); w.writeheader(); w.writerows(history)
    torch.save(dict(model=model.state_dict(), core_mode=mode, scale=ck['scale'], bm=ck['bm'], bs=ck['bs'],
                    tm=ck['tm'], ts=ck['ts'], active_tolerance=ACTIVE_TOL,
                    lambda_gate=lam_gate, lambda_inactive=lam_inactive), folder / 'model.pt')
    return model, packs, fit_s, best[2], sum(p.numel() for p in model.parameters())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lock', type=Path, required=True)
    ap.add_argument('--graph', type=Path, required=True, help='Original C10A2 standard checkpoint directory')
    ap.add_argument('--graph-ablation', type=Path, required=True, help='C10A2B standard metrics directory')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--study', choices=['pilot', 'standard'], default='pilot')
    ap.add_argument('--device', choices=['auto', 'cpu', 'mps'], default='auto')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--steps', type=int)
    a = ap.parse_args()
    device = choose_device(a.device)
    if device.type == 'cpu':
        torch.set_num_threads(a.threads)
    lock = json.loads((a.lock / 'lock.json').read_text())
    gs = json.loads((a.graph / 'C10A2_summary.json').read_text())
    ab = json.loads((a.graph_ablation / 'C10A2B_summary.json').read_text())
    require(lock['conditional_training_ready'] and gs['study'] == 'standard' and ab['study'] == 'standard', 'Expected locked standard inputs')
    lock_hash = digest(a.lock / 'lock.json')
    require(gs['lock_sha256'] == lock_hash == ab['lock_sha256'], 'Dataset lock mismatch')
    require(gs['folds'] == ab['folds'] and gs['seeds'] == ab['seeds'], 'Fold/seed mismatch')
    fresh(a.out); (a.out / 'folds').mkdir(); (a.out / 'plots').mkdir()
    data = [B.load(a.lock, rec) for rec in lock['cases']]
    folds = gs['folds'] if a.study == 'standard' else [f for f in gs['folds'] if f['test'] in ('POSTUR', 'SLOW')]
    seeds = gs['seeds'] if a.study == 'standard' else [gs['seeds'][0]]
    epochs = a.epochs or (gs['epochs'] if a.study == 'standard' else 12)
    steps = a.steps or (gs['steps'] if a.study == 'standard' else 30)
    variants = [('GateBCE', 0.05, 0.0), ('GateBCE_Inactive', 0.05, 0.05)]
    rows = []
    for f in folds:
        fold = f['test']
        tr = [d for d in data if d['group'] in f['train']]
        va = [d for d in data if d['group'] == f['validation']]
        te = [d for d in data if d['group'] == fold]
        require(tr and va and te, 'Empty split')
        for seed in seeds:
            dest = a.out / 'folds' / fold / f'seed{seed}'
            dest.mkdir(parents=True)
            for mode in ('PointMatched', 'Graph_DeepONet'):
                ck_path = a.graph / 'folds' / fold / f'seed{seed}' / mode / 'model.pt'
                require(ck_path.exists(), 'Missing source checkpoint: ' + str(ck_path))
                ck = torch.load(ck_path, map_location='cpu', weights_only=False)
                core = G.Extended(len(ck['bm']), len(ck['tm']), mode)
                core.load_state_dict(ck['model']); core.to(device); core.eval()
                scale = torch.as_tensor(ck['scale'], dtype=torch.float32, device=device)
                for d in te:
                    p = make_pack(d, ck, mode, seed, device)
                    with torch.no_grad():
                        raw = torch.cat([core(p['b'][i:i+4], p['x'][i:i+4], p['idx'], p['weights'])
                                         for i in range(0, len(p['b']), 4)]) * scale
                    raw = raw.detach().cpu().numpy()
                    met, _ = B.metric(d, raw, mode + '_replay', fold, seed, 0.0)
                    met.update(train_seconds=0.0, trainable_parameters=sum(v.numel() for v in core.parameters()))
                    rows.append(met)
                for name, lam_gate, lam_inactive in variants:
                    print(f'{fold} seed{seed} {mode} {name} on {device}', flush=True)
                    folder = dest / f'{mode}_{name}'
                    model, packs, fit_s, best_epoch, nparam = fit_model(
                        tr, va, te, ck, mode, seed, epochs, steps, lam_gate, lam_inactive, device, folder)
                    scale = torch.as_tensor(ck['scale'], dtype=torch.float32, device=device)
                    for d in te:
                        pred, prob, raw = infer(model, packs[d['case']], scale)
                        met, clipped = gate_metrics(d, pred, prob, fold, seed, mode + '_' + name,
                                                    fit_s, nparam, best_epoch, lam_gate, lam_inactive)
                        rows.append(met)
                        np.savez_compressed(folder / f"{d['case']}_prediction.npz", prediction=clipped,
                                            raw_increment=raw, gate_probability=prob, truth=d['y'],
                                            current=d['current'], times=d['times'][1:])
            write_table(a.out / 'metrics.csv', rows)
    names = sorted({r['model'] for r in rows})
    aggregate = []
    metric_keys = ['Dmax_RMSE', 'active_Dmax_RMSE', 'increment_Dmax_relative_L2', 'gradient_Dmax_RMSE',
                   'damage_IoU', 'Qhist_RMSE', 'inactive_Dmax_increment_RMSE', 'gate_precision', 'gate_recall',
                   'gate_f1', 'gate_false_positive_rate', 'train_seconds']
    for name in names:
        rr = [r for r in rows if r['model'] == name]
        item = dict(model=name, trainable_parameters=rr[0].get('trainable_parameters'))
        for key in metric_keys:
            vals = [float(r[key]) for r in rr if r.get(key) not in (None, '')]
            item[key] = float(np.mean(vals)) if vals else None
        aggregate.append(item)
    write_table(a.out / 'aggregate.csv', aggregate)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, key in zip(axes, ['increment_Dmax_relative_L2', 'inactive_Dmax_increment_RMSE', 'gate_false_positive_rate']):
        selected = [(r['model'], r.get(key)) for r in aggregate if r.get(key) is not None]
        ax.bar(range(len(selected)), [v for _, v in selected])
        ax.set_title(key); ax.set_xticks(range(len(selected)), [n for n, _ in selected], rotation=75, ha='right', fontsize=7); ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); fig.savefig(a.out / 'plots' / '01_activation_gate_comparison.png', dpi=160); plt.close(fig)
    dump(a.out / 'C10A3B_summary.json', dict(stage='C10A3B', study=a.study, device=str(device), folds=folds, seeds=seeds,
         epochs=epochs, steps=steps, active_tolerance=ACTIVE_TOL, lock_sha256=lock_hash,
         graph_summary_sha256=digest(a.graph / 'C10A2_summary.json'),
         graph_ablation_summary_sha256=digest(a.graph_ablation / 'C10A2B_summary.json'),
         aggregate=aggregate,
         scope='Conditional one-step activation-gated prediction. Activation labels use next-state target only as supervised training/evaluation labels; inference uses current state and global material/loading features only. Gate is not an exact thermodynamic complementarity law. No autonomous rollout or fracture-energy validation.'))
    with zipfile.ZipFile(a.out / 'PF_CZM_04C10A3B_results.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(a.out.rglob('*')):
            if p.is_file() and p.suffix in ('.csv', '.json', '.png', '.npz'):
                z.write(p, p.relative_to(a.out))
    print('C10A3B COMPLETE', flush=True)

if __name__ == '__main__':
    main()
