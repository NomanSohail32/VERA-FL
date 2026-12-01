"""VERA-FL simulation: commitment-anchored, replay-audited FL vs robust aggregation.
All numbers in the paper come from running this file (see run_all.py)."""
import os as _os
DATA = _os.environ.get('VERA_DATA', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', 'data'))
import hashlib, hmac, math, time
import numpy as np
import pandas as pd
from scipy.stats import norm as _norm
import cnn as _cnn

DT = np.float32
H = lambda b: hashlib.sha256(b).digest()

# ------------------------------------------------------------------ data
def load(name):
    if name == 'thyroid':
        df = pd.read_csv(_os.path.join(DATA, 'ann_thyroid.tsv.gz'), sep='\t')
        y = df.pop('target').values.astype(int)
        y = y - 1                      # 0 = hyperthyroid (rare), 1 = hypothyroid, 2 = normal
        rare = 0
    elif name == 'derm':
        df = pd.read_csv(_os.path.join(DATA, 'dermatology.tsv.gz'), sep='\t')
        y = df.pop('target').values.astype(int) - 1   # 5 = pityriasis rubra pilaris (rare)
        rare = 5
    X = df.values.astype(np.float64)
    return X, y, rare

def load_img(name):
    d = np.load(_os.path.join(DATA, 'img', f'{name}mnist.npz'), allow_pickle=False)
    X = np.concatenate([d['train_images'], d['val_images'], d['test_images']]).astype(np.float64) / 255.0
    if X.ndim == 3: X = X[..., None]
    y = np.concatenate([d['train_labels'], d['val_labels'], d['test_labels']]).ravel().astype(int)
    ntr = len(d['train_labels']) + len(d['val_labels'])
    rare = {'derma': 6, 'pneumonia': 0}[name]      # vascular lesions (1.4%); normal (minority) chest X-rays
    return X, y, rare, ntr

def split(X, y, rare, K, seed, rare_share=0.8, alpha=1.0, test=0.25, ntr=None):
    rng = np.random.default_rng(seed)
    C = y.max() + 1
    tr, te = [], []
    if ntr is not None:   # official MedMNIST split: train+val for federation, test for evaluation
        tr, te = list(range(ntr)), list(range(ntr, len(y)))
    else:
        for c in range(C):
            idx = rng.permutation(np.where(y == c)[0]); k = int(round(len(idx) * test))
            te += list(idx[:k]); tr += list(idx[k:])
    tr, te = np.array(tr), np.array(te)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xs = ((X - mu) / sd).astype(DT)
    parts = [[] for _ in range(K)]
    for c in range(C):
        idx = rng.permutation(tr[y[tr] == c])
        if c == rare:  # specialist centre (client 0) holds most rare cases
            k = int(round(len(idx) * rare_share)); parts[0] += list(idx[:k]); idx = idx[k:]
            p = rng.dirichlet(alpha * np.ones(K - 1)); p = np.concatenate([[0], p])
        else:
            p = rng.dirichlet(alpha * np.ones(K))
        cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
        for j, chunk in enumerate(np.split(idx, cuts)): parts[j] += list(chunk)
    if alpha < 1.0:  # very skewed draws: give every institution at least 20 records (taken from the largest one)
        for j in range(K):
            while len(parts[j]) < 20:
                big = max(range(K), key=lambda i: len(parts[i]))
                parts[j].append(parts[big].pop(int(rng.integers(len(parts[big])))))
    parts = [np.array(sorted(p), dtype=int) for p in parts]
    return Xs, y, parts, te

# ------------------------------------------------------------------ model (MLP, deterministic float32 SGD)
def init(dims, seed):
    rng = np.random.default_rng(seed); W = []
    for a, b in zip(dims[:-1], dims[1:]):
        W.append((rng.standard_normal((a, b)) * math.sqrt(2.0 / a)).astype(DT)); W.append(np.zeros(b, DT))
    return W

def flat(W): return np.concatenate([w.ravel() for w in W])
def unflat(v, like):
    out, i = [], 0
    for w in like: out.append(v[i:i + w.size].reshape(w.shape).astype(w.dtype)); i += w.size
    return out

def forward(W, X):
    acts = [X]; h = X
    for l in range(0, len(W) - 2, 2):
        h = np.maximum(h @ W[l] + W[l + 1], 0); acts.append(h)
    return acts, h @ W[-2] + W[-1]

def is_cnn(W): return W[0].ndim == 4

def predict(W, X):
    if is_cnn(W): return np.concatenate([_cnn.cnn_forward(W, X[i:i + 512]).argmax(1) for i in range(0, len(X), 512)])
    return forward(W, X)[1].argmax(1)

def sgd_step(W, X, y, lr, clip, dtype=DT):
    """One deterministic clipped SGD step; dtype lets the auditor replay at another precision."""
    W = [w.astype(dtype) for w in W]; X = X.astype(dtype)
    if is_cnn(W):
        grads = _cnn.cnn_grads(W, X, y)
        gn = math.sqrt(sum(float((q.astype(np.float64) ** 2).sum()) for q in grads))
        s = min(1.0, clip / (gn + 1e-12))
        return [w - dtype(lr * s) * q for w, q in zip(W, grads)]
    acts, z = forward(W, X)
    z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    g = p; g[np.arange(len(y)), y] -= 1; g /= len(y)
    grads = [None] * len(W)
    for l in range(len(W) - 2, -1, -2):
        a = acts[l // 2]
        grads[l] = a.T @ g; grads[l + 1] = g.sum(0)
        if l: g = (g @ W[l].T) * (a > 0)
    gn = math.sqrt(sum(float((q.astype(np.float64) ** 2).sum()) for q in grads))
    s = min(1.0, clip / (gn + 1e-12))
    return [w - dtype(lr * s) * q for w, q in zip(W, grads)]

def schedule(n, B, E, seed):
    rng = np.random.default_rng(seed); out = []
    for _ in range(E):
        perm = rng.permutation(n); out += [perm[i:i + B] for i in range(0, n, B)]
    return out

def local_train(W0, X, y, cfg, seed):
    sch = schedule(len(y), cfg['B'], cfg['E'], seed)
    traj = [W0]; W = W0
    for b in sch:
        W = sgd_step(W, X[b], y[b], cfg['lr'], cfg['clip']); traj.append(W)
    return traj, sch

# ------------------------------------------------------------------ commitments
CHUNK = 256
def salt(key, s, k): return hmac.new(key, b'%d|%d' % (s, k), hashlib.sha256).digest()[:16]

def merkle(leaves):
    lvl = list(leaves)
    while len(lvl) > 1:
        if len(lvl) % 2: lvl.append(lvl[-1])
        lvl = [H(lvl[i] + lvl[i + 1]) for i in range(0, len(lvl), 2)]
    return lvl[0]

def ckpt_root(W, key, s):
    v = flat(W).astype(DT).tobytes(); n = (len(v) + 4 * CHUNK - 1) // (4 * CHUNK)
    return merkle([H(salt(key, s, k) + v[k * 4 * CHUNK:(k + 1) * 4 * CHUNK]) for k in range(n)])

def record_leaf(x, label, rid): return H(b'%d|' % rid + x.astype(DT).tobytes() + b'|%d' % label)

def batch_root(ids, key, s): return merkle([H(salt(key, -s - 1, 0) + b'%d' % i) for i in ids])

def commit_trajectory(traj, sch, key, rnd):
    c = H(b'round|%d' % rnd); roots = []
    for s, W in enumerate(traj):
        r = ckpt_root(W, key, s); br = batch_root(sch[s], key, s) if s < len(sch) else b''
        c = H(c + b'%d' % s + r + br); roots.append(r)
    return c, roots

# ------------------------------------------------------------------ detector and baselines
def detector(U, kappa):
    med = np.median(U, 0); d = np.linalg.norm(U - med, axis=1)
    m = np.median(d); mad = np.median(np.abs(d - m)) + 1e-12
    return (d - m) / (1.4826 * mad) > kappa

def krum_scores(U, f):
    n = len(U); D = ((U[:, None] - U[None]) ** 2).sum(-1); k = max(1, n - f - 2)
    return np.array([np.sort(D[i][np.arange(n) != i])[:k].sum() for i in range(n)])

def aggregate(name, U, w, f, root=None):
    if name == 'fedavg': return (w[:, None] * U).sum(0) / w.sum()
    if name == 'krum': return U[krum_scores(U, f).argmin()]
    if name == 'mkrum':
        sel = np.argsort(krum_scores(U, f))[:len(U) - f]; return (w[sel, None] * U[sel]).sum(0) / w[sel].sum()
    if name == 'median': return np.median(U, 0)
    if name == 'trim':
        k = int(0.2 * len(U)); S = np.sort(U, 0); return S[k:len(U) - k].mean(0)
    if name == 'fltrust':
        g0 = root; cs = U @ g0 / (np.linalg.norm(U, axis=1) * np.linalg.norm(g0) + 1e-12)
        ts = np.maximum(cs, 0); Un = U * (np.linalg.norm(g0) / (np.linalg.norm(U, axis=1) + 1e-12))[:, None]
        return (ts[:, None] * Un).sum(0) / (ts.sum() + 1e-12)
    raise ValueError(name)

# ------------------------------------------------------------------ attacks
def malicious_update(kind, u_honest, benign_U, f, rng):
    if kind == 'sf': return -3.0 * u_honest
    if kind == 'gn': return rng.standard_normal(u_honest.shape).astype(DT) * (3 * benign_U.std(0) + 1e-6)
    if kind == 'lie':
        n = len(benign_U) + f; s = n // 2 + 1 - f; z = _norm.ppf((n - s) / n)
        return benign_U.mean(0) - z * benign_U.std(0)
    raise ValueError(kind)

def spoof_trajectory(W0, X, y, cfg, seed, target_u, rng, k):
    """Adaptive spoof against VERA-FL: fabricate k randomly placed steps; each fabricated step adds
    a share of (target - honest) but is clipped to the legal step norm lr*clip so it passes the
    weights-only certificate. Training continues honestly from the shifted point."""
    sch = schedule(len(y), cfg['B'], cfg['E'], seed); S = len(sch)
    traj_h, _ = local_train(W0, X, y, cfg, seed); u_h = flat(traj_h[-1]) - flat(W0)
    fab = set(rng.choice(S, size=min(k, S), replace=False).tolist())
    per = (target_u - u_h) / max(1, len(fab)); cap = cfg['lr'] * cfg['clip']
    traj = [W0]; W = W0
    for s_, b in enumerate(sch):
        Wn = sgd_step(W, X[b], y[b], cfg['lr'], cfg['clip'])
        if s_ in fab:
            step = flat(Wn) - flat(W) + per; nrm = np.linalg.norm(step)
            if nrm > cap: step *= cap / nrm
            Wn = unflat(flat(W) + step, W)
        W = Wn; traj.append(W)
    return traj, sch, fab

# ------------------------------------------------------------------ run
IMG = {'dermimg': 'derma', 'pneumo': 'pneumonia'}

def run(dataset, method, attack, seed, cfg, log=None):
    cfg = dict(cfg, **cfg.get('over', {}).get(dataset, {}))
    if dataset in IMG:
        X, y, rare, ntr = load_img(IMG[dataset])
    else:
        X, y, rare = load(dataset); ntr = None
    K, mal = cfg['K'][dataset], cfg['mal'][dataset]
    Xs, y, parts, te = split(X, y, rare, K, seed, rare_share=cfg.get('rare_share', 0.8), ntr=ntr)
    C = y.max() + 1; rng = np.random.default_rng(1000 + seed)
    if Xs.ndim == 4: W = _cnn.cnn_init(Xs.shape[-1], C, seed)
    else: W = init([Xs.shape[1]] + cfg['hidden'] + [C], seed)
    d = flat(W).size
    f = len(mal)
    labels = [y[p].copy() for p in parts]
    if attack == 'lf':
        for j in mal: labels[j] = C - 1 - labels[j]
    root_idx = rng.choice(np.concatenate(parts), size=min(cfg['root'], len(np.concatenate(parts))), replace=False)
    keys = [H(b'key%d|%d' % (seed, j)) for j in range(K)]
    # enrolment: dataset Merkle roots (verifiable volume)
    droots = [merkle([record_leaf(Xs[i], labels[j][t], i) for t, i in enumerate(parts[j])]) for j in range(K)]
    disclosed = [set() for _ in range(K)]
    expelled = set(); rep = [0] * K
    st = dict(rare_flag=0, rare_drop=0, rare_rounds=0, mal_total=0, mal_in=0, audits=0, audit_fail=0,
              budget_fallback=0, rare_audit_pass=0, commit_t=[], audit_t=[], replay_dev=[], s1_t=[], s1_fail=0, dev64=[])
    for rnd in range(cfg['R']):
        Wf = flat(W); U, n_w, ids = [], [], []
        honest_us, trajs = {}, {}
        for j in range(K):
            if j in expelled: continue
            Xj, yj = Xs[parts[j]], labels[j]
            sd = seed * 100003 + rnd * 101 + j
            traj, sch = local_train(W, Xj, yj, cfg, sd)
            trajs[j] = (traj, sch, None)
            honest_us[j] = flat(traj[-1]) - Wf
        benign = np.array([honest_us[j] for j in honest_us if j not in mal])
        for j in honest_us:
            u = honest_us[j]
            if j in mal and attack in ('sf', 'gn', 'lie'):
                tu = malicious_update(attack, u, benign, f, rng)
                if method == 'vera':
                    Xj, yj = Xs[parts[j]], labels[j]
                    traj, sch, jump = spoof_trajectory(W, Xj, yj, cfg, seed * 100003 + rnd * 101 + j, tu, rng, cfg['kfab'])
                    trajs[j] = (traj, sch, jump); u = flat(traj[-1]) - Wf
                else: u = tu
            U.append(u); n_w.append(len(parts[j])); ids.append(j)
        U = np.array(U, dtype=np.float64); n_w = np.array(n_w, float); ids = np.array(ids)
        if method in ('fedavg', 'krum', 'mkrum', 'median', 'trim', 'fltrust'):
            root_u = None
            if method == 'fltrust':
                tr, _ = local_train(W, Xs[root_idx], y[root_idx], cfg, seed + rnd); root_u = flat(tr[-1]) - Wf
            agg = aggregate(method, U, n_w, f, root_u)
            keep = None
        else:
            flags = detector(U, cfg['kappa'])
            keep = np.ones(len(ids), bool)
            for a, j in enumerate(ids):
                audit = flags[a] or (method == 'vera' and rng.random() < cfg['pi'])
                if not audit: continue
                if method == 'drop': keep[a] = False; continue
                traj, sch, _ = trajs[j]; S = len(sch)
                # ---- Stage 1: weights-only trajectory certificate (no patient data)
                t0 = time.perf_counter()
                head, roots = commit_trajectory(traj, sch, keys[j], rnd)
                st['commit_t'].append(time.perf_counter() - t0)
                t0 = time.perf_counter(); ok = True
                if roots[0] != ckpt_root(W, keys[j], 0): ok = False
                if ckpt_root(trajs[j][0][-1], keys[j], S) != roots[S]: ok = False   # submitted local model W_S is bound to the head
                cap = cfg['lr'] * cfg['clip'] * (1 + 1e-4)
                for s_ in range(S):
                    if ckpt_root(traj[s_ + 1], keys[j], s_ + 1) != roots[s_ + 1]: ok = False
                    if np.linalg.norm(flat(traj[s_ + 1]).astype(np.float64) - flat(traj[s_])) > cap: ok = False
                st['s1_t'].append(time.perf_counter() - t0)
                if not ok:
                    keep[a] = False; expelled.add(j); st['audit_fail'] += 1; st['s1_fail'] += 1; continue
                # ---- Stage 2: data-level replay + clinical check (consumes disclosure budget)
                need = rep[j] == 0 or rng.random() < max(cfg['amin'], 1.0 / (1 + rep[j]))
                if not need: continue                       # accepted on certificate + reputation
                steps = sorted(rng.choice(S, size=min(cfg['q'], S), replace=False).tolist())
                new_ids = set()
                for s_ in steps: new_ids |= set(parts[j][sch[s_]].tolist())
                if len(disclosed[j] | new_ids) > cfg['t'] * len(parts[j]):
                    st['budget_fallback'] += 1
                    if rep[j] == 0 and flags[a]: keep[a] = False
                    continue
                disclosed[j] |= new_ids; st['audits'] += 1
                t0 = time.perf_counter()
                for s_ in steps:
                    b = sch[s_]; Xb = Xs[parts[j][b]]; yb = labels[j][b]
                    den = np.linalg.norm(flat(traj[s_ + 1]).astype(np.float64) - flat(traj[s_])) + 1e-12
                    Wr = sgd_step(traj[s_], Xb, yb, cfg['lr'], cfg['clip'])            # reference float32 spec
                    dev = np.linalg.norm(flat(Wr).astype(np.float64) - flat(traj[s_ + 1])) / den
                    W64 = sgd_step(traj[s_], Xb, yb, cfg['lr'], cfg['clip'], dtype=np.float64)  # cross-precision
                    if j not in mal: st['replay_dev'].append(dev); st['dev64'].append(np.linalg.norm(flat(W64) - flat(traj[s_ + 1])) / den)
                    if dev > cfg['eps']: ok = False
                dis = np.array(sorted(new_ids)); chk = rng.choice(dis, size=min(cfg['mc'], len(dis)), replace=False)
                pos = {gid: t for t, gid in enumerate(parts[j])}
                if any(labels[j][pos[g]] != y[g] for g in chk): ok = False
                st['audit_t'].append(time.perf_counter() - t0)
                if not ok:
                    keep[a] = False; expelled.add(j); st['audit_fail'] += 1
                else:
                    rep[j] += 1
                    if j == 0 and flags[a]: st['rare_audit_pass'] += 1
            agg = (n_w[keep, None] * U[keep]).sum(0) / n_w[keep].sum() if keep.any() else np.zeros(d)
        # bookkeeping
        if 0 in ids:
            st['rare_rounds'] += 1; a0 = int(np.where(ids == 0)[0][0])
            if keep is not None:
                st['rare_flag'] += int(detector(U, cfg['kappa'])[a0]); st['rare_drop'] += int(not keep[a0])
        for a, j in enumerate(ids):
            if j in mal:
                st['mal_total'] += 1
                if keep is not None: st['mal_in'] += int(keep[a])
        W = unflat(Wf + agg.astype(DT), W)
    p = predict(W, Xs[te]); yt = y[te]
    rec = [((p == c) & (yt == c)).sum() / max(1, (yt == c).sum()) for c in range(C)]
    prec = [((p == c) & (yt == c)).sum() / max(1, (p == c).sum()) for c in range(C)]
    f1 = [2 * a * b / (a + b) if a + b > 0 else 0 for a, b in zip(rec, prec)]
    out = dict(dataset=dataset, method=method, attack=attack, seed=seed, acc=float((p == yt).mean()), rec=[float(r) for r in rec],
               bacc=float(np.mean(rec)), mf1=float(np.mean(f1)), rare_rec=float(rec[rare]), d=d,
               rare_flag=st['rare_flag'], rare_drop=st['rare_drop'], rare_rounds=st['rare_rounds'],
               mal_total=st['mal_total'], mal_in=st['mal_in'], audits=st['audits'], audit_fail=st['audit_fail'],
               budget_fallback=st['budget_fallback'], rare_audit_pass=st['rare_audit_pass'],
               commit_ms=1e3 * float(np.mean(st['commit_t'])) if st['commit_t'] else np.nan,
               audit_ms=1e3 * float(np.mean(st['audit_t'])) if st['audit_t'] else np.nan,
               replay_dev_max=float(np.max(st['replay_dev'])) if st['replay_dev'] else np.nan,
               expelled=len(expelled & set(mal)), expelled_honest=len(expelled - set(mal)),
               disclosed_frac0=len(disclosed[0]) / len(parts[0]), s1_fail=st['s1_fail'],
               s1_ms=1e3 * float(np.mean(st['s1_t'])) if st['s1_t'] else np.nan,
               dev64=[float(x) for x in st['dev64']],
               n0=len(parts[0]), S0=int(math.ceil(len(parts[0]) / cfg['B']) * cfg['E']))
    return out

CFG = dict(K={'thyroid': 10, 'derm': 6, 'dermimg': 10, 'pneumo': 10}, mal={'thyroid': [8, 9], 'derm': [5], 'dermimg': [8, 9], 'pneumo': [8, 9]}, hidden=[64, 32],
           R=40, E=2, B=32, lr=0.05, clip=5.0, kappa=2.5, q=3, t=0.3, pi=0.1, eps=1e-3, mc=16, root=100, kfab=4, amin=0.2,
           over={'derm': dict(B=8, q=2, t=0.6), 'dermimg': dict(E=2, R=30), 'pneumo': dict(E=1, R=30)})
