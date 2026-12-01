"""Revision studies on the revised simulator (vera2). Usage: python aux2.py NAME [NAME...]"""
import os, sys, json, math, time, itertools
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from math import comb
import vera2 as V2
from vera2 import flat, unflat, sgd_step, local_train, spoof, DT

CFG = dict(V2.CFG)

def save(name, obj):
    json.dump(obj, open(f's2_{name}.json', 'w'), indent=1, default=float)

def grid(ds, methods, attacks, seeds, overs):
    rows = []
    for ov in overs:
        for m, a, s in itertools.product(methods, attacks, range(seeds)):
            r = V2.run(ds, m, a, s, dict(CFG, **ov)); r['ov'] = ov; rows.append(r)
        print(ds, ov, flush=True)
    return rows

# ---------------- single-audit detection: placement x norm matching x challenge selection
def detect():
    cfg = dict(CFG); rng = np.random.default_rng(11)
    Xs, y, parts, te, ex = V2.setup('thyroid', 0, dict(cfg))
    j = 1; X, Y = Xs[parts[j]], y[parts[j]]
    W0 = V2.init_model(Xs, 3, 0, cfg)
    tr, _ = local_train(W0, X, Y, cfg, 1); W0 = tr[-1]
    tr, sch = local_train(W0, X, Y, cfg, 2); S = len(sch); u_h = flat(tr[-1]).astype(np.float64) - flat(W0)
    target = -3.0 * u_h; res = []
    for pl, nm in [('random', False), ('last', False), ('last', True)]:
        for k in [1, 2, 4, 8, 16, 32, S]:
            det = {'rand': 0, 'top': 0}; disp = []
            T = 60
            for t in range(T):
                traj, sch2, fab = spoof(W0, X, Y, cfg, 2, target, rng, k, pl, nm)
                disp.append(float(np.linalg.norm(flat(traj[-1]).astype(np.float64) - flat(tr[-1]))))
                norms = np.array([np.linalg.norm(flat(traj[s + 1]).astype(np.float64) - flat(traj[s])) for s in range(S)])
                for mode in ['rand', 'top']:
                    if mode == 'rand': steps = list(rng.choice(S, 3, replace=False))
                    else:
                        top = list(np.argsort(-norms)[:1]); rest = [s for s in range(S) if s not in top]
                        steps = top + list(rng.choice(rest, 2, replace=False))
                    caught = any(not np.array_equal(flat(sgd_step(traj[s], X[sch2[s]], Y[sch2[s]], cfg['lr'], cfg['clip'])), flat(traj[s + 1])) for s in steps)
                    det[mode] += caught
            res.append(dict(placement=pl, norm_match=nm, k=min(k, S), S=S, det_rand=det['rand'] / T, det_top=det['top'] / T,
                            theo=1 - comb(S - min(k, S), 3) / comb(S, 3), disp=float(np.mean(disp)), bound=min(k, S) * cfg['lr'] * cfg['clip'],
                            target=float(np.linalg.norm(target - u_h)), unorm=float(np.linalg.norm(u_h))))
            print(res[-1], flush=True)
    save('detect', res)

def kfab():
    rows = grid('thyroid', ['vera'], ['sf', 'bd'], 5, [dict(kfab=k, placement=p) for p in ['last', 'random'] for k in [1, 4, 16, 64]])
    save('kfab', rows)

def sleeper():
    rows = grid('thyroid', ['vera', 'vera_p1'], ['sf', 'minmax', 'bd'], 10, [dict(sleeper=True)])
    rows += grid('pneumo', ['vera', 'vera_p1'], ['sf', 'bd'], 3, [dict(sleeper=True)])
    save('sleeper', rows)

def noise():
    rows = []
    for ds in ['thyroid', 'heart']:
        rows += grid(ds, ['vera', 'vera_strict'], ['none', 'lf', 'bd'], 5, [dict(phi_h=p) for p in [0.0, 0.03, 0.05, 0.10]])
    save('noise', rows)

def sens():
    rows = grid('thyroid', ['vera'], ['none', 'sf', 'bd'], 5, [dict(tau=t) for t in [2.0, 2.5, 3.0]] + [dict(pi=p) for p in [0.0, 0.05, 0.2]])
    mal3 = dict(CFG['mal']); mal3['thyroid'] = [8, 9, 7]
    for f in [1, 2, 3]:
        rows += grid('thyroid', ['vera', 'drop', 'fedavg'], ['none', 'sf', 'bd'], 5, [dict(mal=mal3, f=f)])
    save('sens', rows)

def stride():
    rows = grid('thyroid', ['vera'], ['none', 'sf', 'bd'], 5, [dict(stride=L) for L in [1, 2, 5, 10]])
    save('stride', rows)

def tradeoff():
    rows = grid('thyroid', ['vera'], ['sf', 'bd'], 5, [dict(t=t, q=q) for t in [0.1, 0.2, 0.3, 0.5, 1.0] for q in [2, 3, 5]])
    save('tradeoff', rows)

def mi():
    """Stage-1 view leakage: can the auditor tell whether a candidate record was used by the institution?
    Score(x) = max over steps of cos(-grad(x; W_s), W_{s+1}-W_s) (aggregated over stride L)."""
    out = []
    for ds, B in [('thyroid', 32), ('heart', 8), ('thyroid', 8)]:
        cfg = dict(CFG, **CFG['over'].get(ds, {})); cfg['B'] = B; cfg['E'] = 1
        Xs, y, parts, te, ex = V2.setup(ds, 0, dict(cfg, K=cfg.get('K', 10)))
        C = int(y.max() + 1); W = V2.init_model(Xs, C, 0, cfg)
        for r in range(3):  # warm-up rounds of FedAvg-like training on client 0 data
            W, _ = local_train(W, Xs[parts[0]], y[parts[0]], cfg, 100 + r)[0][-1], None
        j = 1; X, Y = Xs[parts[j]], y[parts[j]]
        traj, sch = local_train(W, X, Y, cfg, 7)
        mem = np.arange(len(Y)); rng = np.random.default_rng(0)
        non = te[rng.choice(len(te), size=min(len(te), len(Y)), replace=False)]
        def grads(Wc, Xb, Yb):
            Wn = sgd_step(Wc, Xb, Yb, 1.0, 1e9, dtype=np.float64)
            return np.concatenate([(a.astype(np.float64) - b).ravel() for a, b in zip(Wc, Wn)])
        for L in [1, 5, 10]:
            segs = [(s, min(s + L, len(sch))) for s in range(0, len(sch), L)]
            D = [flat(traj[b]).astype(np.float64) - flat(traj[a]) for a, b in segs]
            def score(x, yy):
                best = -1
                for (a, b), dlt in zip(segs, D):
                    g = grads(traj[a], x[None], np.array([yy]))
                    best = max(best, float(-g @ dlt / (np.linalg.norm(g) * np.linalg.norm(dlt) + 1e-12)))
                return best
            sm = [score(X[i], Y[i]) for i in mem[:150]]; sn = [score(Xs[i], y[i]) for i in non[:150]]
            lab = np.r_[np.ones(len(sm)), np.zeros(len(sn))]; sc = np.r_[sm, sn]
            from sklearn.metrics import roc_auc_score
            out.append(dict(dataset=ds, B=B, L=L, auc=float(roc_auc_score(lab, sc))))
            print(out[-1], flush=True)
    save('mi', out)

def merkle_scaling():
    res = []
    key = b'k' * 32
    for d in [10**4, 10**5, 10**6, 10**7]:
        W = [np.random.default_rng(0).standard_normal(d).astype(DT)]
        reps = 3 if d >= 10**6 else 10; t0 = time.perf_counter()
        for _ in range(reps): V2.ckpt_root(W, key, 1)
        n = math.ceil(d / V2.CHUNK)
        res.append(dict(d=d, commit_ms=1e3 * (time.perf_counter() - t0) / reps, leaves=n, proof_bytes=32 * math.ceil(math.log2(n)), MB=4 * d / 2**20))
        print(res[-1], flush=True)
    save('merkle', res)

if __name__ == '__main__':
    for n in sys.argv[1:]: globals()[n]()
