"""Auxiliary experiments: soundness, trade-offs, overhead, attacks on the conference design."""
import json, math, time, hashlib, sys
import numpy as np
from math import comb
import vera
from vera import *

out = {}
cfg = dict(vera.CFG)
X, y, rare = load('thyroid'); Xs, y, parts, te = split(X, y, rare, 10, 0)
dims = [Xs.shape[1]] + cfg['hidden'] + [3]

# ---------- E2 soundness of one stage-2 audit vs number of fabricated steps
def e2():
    rng = np.random.default_rng(7); j = 1
    W0 = init(dims, 0)
    # warm start a few rounds so gradients are realistic
    Xj, yj = Xs[parts[j]], y[parts[j]]
    tr, _ = local_train(W0, Xj, yj, cfg, 1); W0 = tr[-1]
    tr, sch = local_train(W0, Xj, yj, cfg, 2); S = len(sch); u_h = flat(tr[-1]) - flat(W0)
    target = -3.0 * u_h
    res = []
    for k in [1, 2, 4, 8, 16, 32, S]:
        det = 0; shift = []
        T = 100
        for t in range(T):
            traj, sch2, fab = spoof_trajectory(W0, Xj, yj, cfg, 2, target, rng, k)
            shift.append(float(np.linalg.norm(flat(traj[-1]) - flat(tr[-1]))))
            steps = rng.choice(S, size=cfg['q'], replace=False)
            caught = False
            for s_ in steps:
                b = sch2[s_]
                Wr = sgd_step(traj[s_], Xj[b], yj[b], cfg['lr'], cfg['clip'])
                dev = np.linalg.norm(flat(Wr).astype(np.float64) - flat(traj[s_ + 1])) / (np.linalg.norm(flat(traj[s_ + 1]).astype(np.float64) - flat(traj[s_])) + 1e-12)
                if dev > cfg['eps']: caught = True
            det += caught
        theo = 1 - comb(S - k, cfg['q']) / comb(S, cfg['q'])
        res.append(dict(k=k, S=S, emp=det / T, theo=theo, shift=float(np.mean(shift)), bound=k * cfg['lr'] * cfg['clip'],
                        target_shift=float(np.linalg.norm(target - u_h))))
        print('E2', res[-1], flush=True)
    out['E2'] = res

# ---------- E4 overhead
def e4():
    res = []
    key = b'k' * 32
    for d in [10**4, 10**5, 10**6, 10**7]:
        W = [np.random.default_rng(0).standard_normal(d).astype(DT)]
        t0 = time.perf_counter(); reps = 3 if d >= 10**6 else 10
        for _ in range(reps): r = ckpt_root(W, key, 1)
        tc = (time.perf_counter() - t0) / reps
        nleaf = math.ceil(d / CHUNK); depth = math.ceil(math.log2(max(2, nleaf)))
        res.append(dict(d=d, commit_ms=1e3 * tc, leaves=nleaf, proof_bytes=32 * depth, ckpt_MB=4 * d / 2**20))
        print('E4', res[-1], flush=True)
    # replay cost per step and per-round commit for the thyroid MLP
    j = 0; Xj, yj = Xs[parts[j]], y[parts[j]]; W0 = init(dims, 0)
    t0 = time.perf_counter(); traj, sch = local_train(W0, Xj, yj, cfg, 3); ttrain = time.perf_counter() - t0
    t0 = time.perf_counter(); head, roots = commit_trajectory(traj, sch, key, 0); tcom = time.perf_counter() - t0
    out['E4'] = dict(scaling=res, mlp=dict(d=int(flat(W0).size), S=len(sch), train_ms=1e3 * ttrain, commit_round_ms=1e3 * tcom,
                     anchor_bytes=32, stored_state_bytes=4 * int(flat(W0).size) + 32 + 8))
    print('E4', out['E4']['mlp'], flush=True)

# ---------- E5 attacks on the conference design
def e5():
    res = {}
    # (a) brute force of unsalted H(float32)
    n = 2_000_000; t0 = time.perf_counter()
    for i in range(n): hashlib.sha256(i.to_bytes(4, 'little')).digest()
    rate = n / (time.perf_counter() - t0)
    j = 0; Xj, yj = Xs[parts[j]], y[parts[j]]; W0 = init(dims, 0)
    traj, _ = local_train(W0, Xj, yj, cfg, 3)
    g, l = flat(W0), flat(traj[-1])
    rng = np.random.default_rng(3); idx = rng.choice(len(g), 20, replace=False)
    win = 3.0 * float(np.abs(l - g).std())        # attacker prior: |change| within 3 std of typical update
    cands, rec_ok, times, est = [], 0, [], []
    for i in idx:
        lo, hi = np.float32(g[i] - win), np.float32(g[i] + win)
        def rng_u(x0, x1):
            u = np.array([x0, x1], DT).view(np.uint32).astype(np.int64); return range(int(u.min()), int(u.max()) + 1)
        rs = [rng_u(lo, hi)] if (lo >= 0 or hi <= 0) else [rng_u(np.float32(0), hi), rng_u(np.float32(-0.0), lo)]
        nc = sum(len(r) for r in rs); cands.append(nc); est.append(nc / rate)
        if nc > 3 * 10**7: continue
        target = hashlib.sha256(np.float32(l[i]).tobytes()).digest()
        t0 = time.perf_counter(); found = False
        for r in rs:
            for v in r:
                bb = v.to_bytes(4, 'little')
                if hashlib.sha256(bb).digest() == target: found = True; break
            if found: break
        times.append(time.perf_counter() - t0); rec_ok += found
    res['bruteforce'] = dict(hash_rate=rate, window=win, cand_median=float(np.median(cands)), cand_max=int(max(cands)),
                             recovered=rec_ok, tried=len(times), time_median_s=float(np.median(times)) if times else None, est_median_s=float(np.median(est)), full_space_s_cpu=2**32 / rate)
    print('E5a', res['bruteforce'], flush=True)
    # (b) bounded-noise obfuscation: functional model from MP = P + M
    Wl = traj[-1]; accs = {}
    for m in [0.0, 0.01, 0.05, 0.1]:
        Wm = [w + np.random.default_rng(5).uniform(-m, m, w.shape).astype(DT) for w in Wl]
        accs[m] = float((predict(Wm, Xs[te]) == y[te]).mean())
    res['noise'] = dict(acc_from_MP=accs, weight_std=float(flat(Wl).std()))
    print('E5b', res['noise'], flush=True)
    # (c) single-record gradient leakage of first FC layer (input) and output bias (label)
    errs, labs = [], 0; T = 200
    for t in range(T):
        i = parts[j][t]; x = Xs[i:i + 1]; yy = y[i:i + 1]
        Wn = sgd_step(Wl, x, yy, 1.0, 1e9, dtype=np.float64)       # gradient = W - W'
        gW1 = Wl[0].astype(np.float64) - Wn[0]; gb1 = Wl[1].astype(np.float64) - Wn[1]
        k = int(np.argmax(np.abs(gb1))); xr = gW1[:, k] / gb1[k]
        errs.append(float(np.linalg.norm(xr - x[0]) / np.linalg.norm(x[0])))
        gbo = Wl[-1].astype(np.float64) - Wn[-1]; labs += int(np.argmin(gbo) == yy[0])
    res['leak'] = dict(input_rel_err_median=float(np.median(errs)), input_rel_err_max=float(np.max(errs)), label_acc=labs / T, n=T)
    print('E5c', res['leak'], flush=True)
    out['E5'] = res

# ---------- E3 trade-off (t, q) under LIE / GN on thyroid
def e3():
    res = []
    for t in [0.1, 0.2, 0.3, 0.5, 1.0]:
        for q in [1, 3, 5]:
            for att in ['gn', 'lie']:
                for s in range(3):
                    c = dict(cfg, t=t, q=q); r = run('thyroid', 'vera', att, s, c)
                    r.update(t=t, q=q); res.append(r)
            print('E3', t, q, flush=True)
    out['E3'] = res

def e6():
    res = []
    for rs in [0.5, 0.65, 0.8, 0.95]:
        for m in ['fedavg', 'drop', 'mkrum', 'fltrust', 'vera']:
            for s in range(3):
                r = run('thyroid', m, 'none', s, dict(cfg, rare_share=rs)); r.update(rare_share=rs); res.append(r)
        print('E6', rs, flush=True)
    out['E6'] = res

if __name__ == '__main__' and False: pass

if __name__ == '__main__':
    for name in sys.argv[1:]:
        globals()[name]()
        json.dump(out, open(f'results_{"_".join(sys.argv[1:])}.json', 'w'), indent=1, default=float)

