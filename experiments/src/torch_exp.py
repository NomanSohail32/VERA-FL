"""PyTorch studies for the revision: cross-framework replay determinism (M2), gradient inversion on the
Stage-1 view (M7), and ResNet-18-scale overhead (M10/M11). Usage: python torch_exp.py det|inv|resnet"""
import os, sys, json, time, math, subprocess
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import vera2 as V2
from vera2 import flat, unflat, sgd_step, local_train, DT

def save(name, obj): json.dump(obj, open(f's2_{name}.json', 'w'), indent=1, default=float)

# ---------------------------------------------------------------- torch twins of the NumPy models
def t_forward(Wt, X):
    if Wt[0].dim() == 4:   # CNN: weights stored as (3,3,Cin,Cout); input NHWC
        K1, b1, K2, b2, F1, c1, F2, c2 = Wt
        x = X.permute(0, 3, 1, 2)
        z1 = F.conv2d(x, K1.permute(3, 2, 0, 1)) + b1.view(1, -1, 1, 1); a1 = F.max_pool2d(F.relu(z1), 2)
        z2 = F.conv2d(a1, K2.permute(3, 2, 0, 1)) + b2.view(1, -1, 1, 1); a2 = F.max_pool2d(F.relu(z2)[:, :, :10, :10], 2)
        h0 = a2.permute(0, 2, 3, 1).reshape(len(X), -1)
        return F.relu(h0 @ F1 + c1) @ F2 + c2
    h = X
    for l in range(0, len(Wt) - 2, 2): h = F.relu(h @ Wt[l] + Wt[l + 1])
    return h @ Wt[-2] + Wt[-1]

def t_step(W, X, y, lr, clip, dtype=torch.float32, autocast=False):
    Wt = [torch.tensor(w, dtype=dtype, requires_grad=True) for w in W]
    Xt = torch.tensor(X, dtype=dtype)
    if autocast:
        with torch.autocast('cpu', dtype=torch.bfloat16): out = t_forward(Wt, Xt)
        out = out.float()
    else: out = t_forward(Wt, Xt)
    loss = F.cross_entropy(out, torch.tensor(y)); g = torch.autograd.grad(loss, Wt)
    gn = math.sqrt(sum(float((q.double() ** 2).sum()) for q in g)); s = min(1.0, clip / (gn + 1e-12))
    return [(w - lr * s * q).detach().numpy().astype(np.float32) for w, q in zip(Wt, g)]

def det_traces(ds, n_steps=150):
    cfg = dict(V2.CFG, **V2.CFG['over'].get(ds, {}))
    Xs, y, parts, te, ex = V2.setup(ds, 0, dict(cfg))
    C = int(y.max() + 1); W = V2.init_model(Xs, C, 0, cfg); j = 1
    steps = []
    for r in range(6):
        traj, sch = local_train(W, Xs[parts[j]], y[parts[j]], cfg, 50 + r)
        for s in range(len(sch)): steps.append((traj[s], Xs[parts[j]][sch[s]], y[parts[j]][sch[s]], traj[s + 1]))
        W = traj[-1]
        if len(steps) >= n_steps: break
    return steps[:n_steps], cfg

def det():
    torch.use_deterministic_algorithms(False)
    out = {}
    for ds in ['thyroid', 'pneumo']:
        steps, cfg = det_traces(ds, 120 if ds == 'pneumo' else 200)
        lr, clip = cfg['lr'], cfg['clip']
        res = {}
        def dev(Wr, Wref, Wprev):
            return float(np.linalg.norm(flat(Wr).astype(np.float64) - flat(Wref)) / (np.linalg.norm(flat(Wref).astype(np.float64) - flat(Wprev)) + 1e-12))
        configs = {
            'numpy_repeat': lambda W, X, Y: sgd_step(W, X, Y, lr, clip),
            'torch_fp32_t1': lambda W, X, Y: (torch.set_num_threads(1), t_step(W, X, Y, lr, clip))[1],
            'torch_fp32_t2': lambda W, X, Y: (torch.set_num_threads(2), t_step(W, X, Y, lr, clip))[1],
            'torch_fp32_t2_det': lambda W, X, Y: (torch.set_num_threads(2), torch.use_deterministic_algorithms(True), t_step(W, X, Y, lr, clip), torch.use_deterministic_algorithms(False))[2],
            'torch_fp64': lambda W, X, Y: (torch.set_num_threads(2), t_step(W, X, Y, lr, clip, dtype=torch.float64))[1],
            'torch_bf16_autocast': lambda W, X, Y: (torch.set_num_threads(2), t_step(W, X, Y, lr, clip, autocast=True))[1],
        }
        for name, fn in configs.items():
            d = [dev(fn(W, X, Y), Wn, W) for (W, X, Y, Wn) in steps]
            res[name] = d
            print(ds, name, 'exact', float(np.mean(np.array(d) == 0)), 'median', float(np.median(d)), 'p99', float(np.percentile(d, 99)), 'max', float(np.max(d)), flush=True)
        # torch run-to-run with the same configuration
        torch.set_num_threads(2)
        rr = []
        for (W, X, Y, Wn) in steps[:60]:
            a = t_step(W, X, Y, lr, clip); b = t_step(W, X, Y, lr, clip)
            rr.append(float(np.linalg.norm(flat(a).astype(np.float64) - flat(b))))
        res['torch_t2_run_to_run_abs'] = rr
        # honest step norms and update norm (for the fabrication allowance)
        sn = [float(np.linalg.norm(flat(Wn).astype(np.float64) - flat(W))) for (W, X, Y, Wn) in steps]
        res['step_norms'] = sn
        out[ds] = res
    save('det', out)

# ---------------------------------------------------------------- gradient inversion on the Stage-1 view
def hungarian_err(Xr, Xt):
    from scipy.optimize import linear_sum_assignment
    Dm = np.linalg.norm(Xr[:, None] - Xt[None], axis=-1); r, c = linear_sum_assignment(Dm)
    return Dm[r, c] / (np.linalg.norm(Xt[c], axis=-1) + 1e-12), r, c

def invert(W, X, Y, lr_, clip, L_steps=None, iters=1500, restarts=2, img=False, seed=0):
    """Cosine gradient matching (Geiping et al.) with known labels; target = observed parameter change."""
    torch.set_num_threads(2)
    if L_steps is None: L_steps = [(X, Y)]
    Wn = W
    for (Xb, Yb) in L_steps: Wn = sgd_step(Wn, Xb, Yb, lr_, clip)
    target = [torch.tensor(a.astype(np.float64) - b.astype(np.float64), dtype=torch.float32) for a, b in zip(W, Wn)]
    Xall = np.concatenate([b[0] for b in L_steps]); Yall = np.concatenate([b[1] for b in L_steps])
    Wt = [torch.tensor(w, dtype=torch.float32) for w in W]
    best, bestloss = None, 1e9
    for rs in range(restarts):
        g = torch.Generator().manual_seed(seed * 10 + rs)
        Xd = torch.randn(Xall.shape, generator=g) * 0.5
        Xd.requires_grad_(True); opt = torch.optim.Adam([Xd], lr=0.05)
        sch = torch.optim.lr_scheduler.MultiStepLR(opt, [iters // 2, 3 * iters // 4], 0.1)
        Yt = torch.tensor(Yall)
        for it in range(iters):
            opt.zero_grad()
            Wv = [w.clone().requires_grad_(True) for w in Wt]
            loss_m = F.cross_entropy(t_forward(Wv, Xd), Yt)
            gr = torch.autograd.grad(loss_m, Wv, create_graph=True)
            num = sum((a * b).sum() for a, b in zip(gr, target)); den = torch.sqrt(sum((a * a).sum() for a in gr)) * torch.sqrt(sum((b * b).sum() for b in target))
            loss = 1 - num / (den + 1e-12)
            if img: loss = loss + 1e-4 * ((Xd[:, 1:] - Xd[:, :-1]).abs().mean() + (Xd[:, :, 1:] - Xd[:, :, :-1]).abs().mean())
            loss.backward(); opt.step(); sch.step()
        if float(loss) < bestloss: bestloss, best = float(loss), Xd.detach().numpy().copy()
    return best, Xall, bestloss

def inv():
    out = []
    # tabular MLP (thyroid)
    cfg = dict(V2.CFG); Xs, y, parts, te, ex = V2.setup('thyroid', 0, dict(cfg))
    W = V2.init_model(Xs, 3, 0, cfg); j = 1
    for r in range(3): W = local_train(W, Xs[parts[j]], y[parts[j]], cfg, 70 + r)[0][-1]
    rng = np.random.default_rng(0)
    for B, L in [(1, 1), (8, 1), (32, 1), (8, 5)]:
        for trial in range(3):
            batches = []
            for l in range(L):
                idx = rng.choice(parts[j], B, replace=False); batches.append((Xs[idx], y[idx]))
            Xr, Xt, ls = invert(W, None, None, cfg['lr'], cfg['clip'], batches, iters=1200, seed=trial)
            err, _, _ = hungarian_err(Xr, Xt)
            out.append(dict(model='MLP-thyroid', B=B, L=L, trial=trial, loss=ls, median_rel_err=float(np.median(err)), frac_lt_0_25=float(np.mean(err < 0.25))))
            print(out[-1], flush=True)
    # CNN (PneumoniaMNIST)
    cfg = dict(V2.CFG, **V2.CFG['over']['pneumo']); Xs, y, parts, te, ex = V2.setup('pneumo', 0, dict(cfg))
    W = V2.init_model(Xs, 2, 0, cfg)
    for r in range(2): W = local_train(W, Xs[parts[j]], y[parts[j]], cfg, 80 + r)[0][-1]
    for B, L in [(1, 1), (8, 1), (32, 1)]:
        for trial in range(2):
            idx = rng.choice(parts[j], B, replace=False)
            Xr, Xt, ls = invert(W, None, None, cfg['lr'], cfg['clip'], [(Xs[idx], y[idx])], iters=800, restarts=1, img=True, seed=trial)
            A, Bt = Xr.reshape(B, -1), Xt.reshape(B, -1)
            err, r_, c_ = hungarian_err(A, Bt)
            rngv = Bt.max() - Bt.min()
            psnr = [float(20 * np.log10(rngv / (np.sqrt(np.mean((A[a] - Bt[b]) ** 2)) + 1e-12))) for a, b in zip(r_, c_)]
            out.append(dict(model='CNN-pneumo', B=B, L=L, trial=trial, loss=ls, median_rel_err=float(np.median(err)), median_psnr=float(np.median(psnr)), frac_psnr_gt_20=float(np.mean(np.array(psnr) > 20))))
            print(out[-1], flush=True)
            if trial == 0: np.savez_compressed(f'inv_pneumo_B{B}.npz', rec=Xr[r_], true=Xt[c_])
    save('inv', out)

# ---------------------------------------------------------------- ResNet-18 overhead
class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = nn.BatchNorm2d(o)
        s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
        s.sh = nn.Sequential() if st == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o))
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sh(x))

class ResNet18(nn.Module):
    def __init__(s, cin=1, nc=2):
        super().__init__(); s.c = nn.Conv2d(cin, 64, 3, 1, 1, bias=False); s.b = nn.BatchNorm2d(64); L = []; i = 64
        for o, st in [(64, 1), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), (512, 1)]: L.append(Block(i, o, st)); i = o
        s.L = nn.Sequential(*L); s.fc = nn.Linear(512, nc)
    def forward(s, x): return s.fc(F.adaptive_avg_pool2d(s.L(F.relu(s.b(s.c(x)))), 1).flatten(1))

def resnet():
    torch.manual_seed(0); res = {}
    m = ResNet18(); d = sum(p.numel() for p in m.parameters()); res['d'] = d; res['MB'] = 4 * d / 2**20
    opt = torch.optim.SGD(m.parameters(), lr=0.05); X = torch.randn(32, 1, 28, 28); Y = torch.randint(0, 2, (32,))
    for th in [1, 2]:
        torch.set_num_threads(th); ts = []
        for i in range(8):
            t0 = time.perf_counter(); opt.zero_grad(); loss = F.cross_entropy(m(X), Y); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); ts.append(time.perf_counter() - t0)
        res[f'step_s_threads{th}'] = float(np.median(ts[2:]))
    vec = [torch.cat([p.detach().flatten() for p in m.parameters()]).numpy().astype(np.float32)]
    t0 = time.perf_counter()
    for _ in range(3): V2.ckpt_root(vec, b'k' * 32, 1)
    res['commit_s'] = (time.perf_counter() - t0) / 3
    print(res, flush=True); save('resnet', res)

if __name__ == '__main__':
    for n in sys.argv[1:]: globals()[n]()
