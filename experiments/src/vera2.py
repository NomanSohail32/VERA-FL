"""VERA-FL revised simulator (major revision).
Changes vs vera.py: RFC 6962 Merkle trees with domain separation and length binding; exact replay
(eps=0) by default; norm-aware challenges (top-q + random); tolerant cumulative clinical test with
honest label noise; budget-exhaustion policy P2 (clip, not accept); new baselines (NormBound,
NormClip, RFA, bucketing, FLAME, PoL verifier); VERA ablations; adaptive attacks (last-k norm-matched
spoof, Min-Max, backdoor with ASR, sleeper); natural-partition Fed-Heart-Disease."""
import os as _os
DATA = _os.environ.get('VERA_DATA', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', 'data'))
import hashlib, hmac, math, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
from scipy.stats import norm as _norm, binom
import vera as V
from vera import flat, unflat, sgd_step, schedule, local_train, predict, DT

H = lambda b: hashlib.sha256(b).digest()

# ---------------------------------------------------------------- RFC 6962 Merkle tree
def mth(leaves):
    """Merkle tree hash with leaf prefix 0x00 and node prefix 0x01 (RFC 6962, no odd-node duplication)."""
    n = len(leaves)
    if n == 0: return H(b'')
    if n == 1: return H(b'\x00' + leaves[0])
    k = 1 << ((n - 1).bit_length() - 1)
    return H(b'\x01' + mth(leaves[:k]) + mth(leaves[k:]))

def commit_len(tag, leaves):  # length-bound commitment: H(0x02 || tag || n || MTH)
    return H(b'\x02' + tag + len(leaves).to_bytes(8, 'big') + mth(leaves))

CHUNK = 256
def salt(key, s, k): return hmac.new(key, b'%d|%d' % (s, k), hashlib.sha256).digest()[:16]
def ckpt_root(W, key, s):
    v = flat(W).astype(DT).tobytes(); n = (len(v) + 4 * CHUNK - 1) // (4 * CHUNK)
    return commit_len(b'ckpt', [salt(key, s, k) + v[k * 4 * CHUNK:(k + 1) * 4 * CHUNK] for k in range(n)])
def batch_root(ids, key, s): return commit_len(b'batch', [salt(key, -s - 1, 0) + b'%d' % i for i in ids])
def record_leaf(x, label, rid): return b'%d|' % rid + x.astype(DT).tobytes() + b'|%d' % label

def commit_trajectory(traj, sch, key, rnd, j):
    c = H(b'chain|%d|%d' % (rnd, j)); roots = []
    for s, W in enumerate(traj):
        r = ckpt_root(W, key, s); br = batch_root(sch[s], key, s) if s < len(sch) else b''
        c = H(c + s.to_bytes(4, 'big') + r + br); roots.append(r)
    return c, roots

# ---------------------------------------------------------------- data
def load_heart():
    import pyreadr, pandas as pd
    sites = []
    for n in ['cl', 'hu', 'va', 'ch']:
        r = pyreadr.read_r(_os.path.join(DATA, 'heart', f'hd_{n}.rda')); df = list(r.values())[0]
        df = df.drop(columns=['slope', 'ca', 'thal']); df['site'] = n; sites.append(df)
    df = pd.concat(sites, ignore_index=True)
    num = df.pop('num')
    y = ((num.cat.codes if str(num.dtype) == 'category' else num.astype(float)) > 0).astype(int).values
    site = df.pop('site').values
    for c in df.columns:
        if str(df[c].dtype) == 'category':
            codes = df[c].cat.codes.astype(float); df[c] = codes.where(codes >= 0)
    X = df.astype(float).values
    return X, y, site

def split_heart(X, y, site, seed, test=0.3):
    rng = np.random.default_rng(seed); parts, te, te_site = [], [], []
    for k, n in enumerate(['cl', 'hu', 'va', 'ch']):
        tr_k = []
        for c in [0, 1]:
            idx = rng.permutation(np.where((site == n) & (y == c))[0]); m = int(round(len(idx) * test))
            te += list(idx[:m]); te_site += [k] * m; tr_k += list(idx[m:])
        parts.append(np.array(sorted(tr_k)))
    tr = np.concatenate(parts); med = np.nanmedian(X[tr], 0)
    Xf = np.where(np.isnan(X), med, X); mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-8
    return ((Xf - mu) / sd).astype(DT), y, parts, np.array(te), np.array(te_site)

def setup(dataset, seed, cfg):
    """Returns Xs, y, parts, te, extra (dict with rare class / outlier-site test idx)."""
    if dataset == 'heart':
        X, y, site = load_heart(); Xs, y, parts, te, te_site = split_heart(X, y, site, seed)
        return Xs, y, parts, te, dict(rare=None, outlier_te=te[te_site == 3], specialist=3)
    if dataset in V.IMG:
        X, y, rare, ntr = V.load_img(V.IMG[dataset])
    else:
        X, y, rare = V.load(dataset); ntr = None
    Xs, y, parts, te = V.split(X, y, rare, cfg['K'], seed, rare_share=cfg.get('rare_share', 0.8), alpha=cfg.get('dir_alpha', 1.0), ntr=ntr)
    return Xs, y, parts, te, dict(rare=rare, outlier_te=None, specialist=0)

def init_model(Xs, C, seed, cfg):
    if Xs.ndim == 4: return V._cnn.cnn_init(Xs.shape[-1], C, seed)
    return V.init([Xs.shape[1]] + cfg['hidden'] + [C], seed)

# ---------------------------------------------------------------- backdoor
def add_trigger(X):
    X = X.copy()
    if X.ndim == 4: X[:, -5:-1, -5:-1, :] = X.max()          # 4x4 bright patch, bottom-right
    else: X[:, :3] = 3.0                                        # three standardised features set to +3
    return X

# ---------------------------------------------------------------- aggregation rules
def krum_scores(U, f):
    n = len(U); D = ((U[:, None] - U[None]) ** 2).sum(-1); k = max(1, n - f - 2)
    return np.array([np.sort(D[i][np.arange(n) != i])[:k].sum() for i in range(n)])

def geomed(U, w, iters=50, nu=1e-6):
    z = (w[:, None] * U).sum(0) / w.sum()
    for _ in range(iters):
        d = np.maximum(np.linalg.norm(U - z, axis=1), nu); a = w / d; z = (a[:, None] * U).sum(0) / a.sum()
    return z

def flame(U, w, rng, lam=0.001):
    from sklearn.cluster import HDBSCAN
    n = len(U); Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    D = np.clip(1 - Un @ Un.T, 0, 2).astype(np.float64)
    lab = HDBSCAN(min_cluster_size=n // 2 + 1, min_samples=1, metric='precomputed', allow_single_cluster=True, copy=True).fit(D).labels_
    adm = lab == np.bincount(lab[lab >= 0]).argmax() if (lab >= 0).any() else np.ones(n, bool)
    nr = np.linalg.norm(U, axis=1); St = np.median(nr)
    Uc = U[adm] * np.minimum(1, St / (nr[adm] + 1e-12))[:, None]
    return Uc.mean(0) + rng.standard_normal(U.shape[1]) * lam * St, adm

def aggregate(name, U, w, f, rng, root=None, S=None, cfg=None):
    if name == 'fedavg': return (w[:, None] * U).sum(0) / w.sum(), None
    if name == 'normbound':      # clip each update to its maximal honest norm S_j * eta * G (Sun et al.)
        nr = np.linalg.norm(U, axis=1); b = S * cfg['lr'] * cfg['clip']
        Uc = U * np.minimum(1, b / (nr + 1e-12))[:, None]; return (w[:, None] * Uc).sum(0) / w.sum(), None
    if name == 'normclip':       # clip to median norm
        nr = np.linalg.norm(U, axis=1); b = np.median(nr)
        Uc = U * np.minimum(1, b / (nr + 1e-12))[:, None]; return (w[:, None] * Uc).sum(0) / w.sum(), None
    if name == 'krum': return U[krum_scores(U, f).argmin()], None
    if name == 'mkrum':
        sel = np.argsort(krum_scores(U, f))[:len(U) - f]; keep = np.zeros(len(U), bool); keep[sel] = True
        return (w[sel, None] * U[sel]).sum(0) / w[sel].sum(), keep
    if name == 'median': return np.median(U, 0), None
    if name == 'trim':
        k = max(1, int(0.2 * len(U))) if len(U) > 4 else 1; Ss = np.sort(U, 0); return Ss[k:len(U) - k].mean(0), None
    if name == 'rfa': return geomed(U, w), None
    if name == 'bucket':
        perm = rng.permutation(len(U)); B = [U[perm[i:i + 2]].mean(0) for i in range(0, len(U), 2)]
        return np.median(np.array(B), 0), None
    if name == 'flame':
        a, adm = flame(U, w, rng); return a, adm
    if name == 'fltrust':
        g0 = root; cs = U @ g0 / (np.linalg.norm(U, axis=1) * np.linalg.norm(g0) + 1e-12)
        ts = np.maximum(cs, 0); Un = U * (np.linalg.norm(g0) / (np.linalg.norm(U, axis=1) + 1e-12))[:, None]
        return (ts[:, None] * Un).sum(0) / (ts.sum() + 1e-12), ts > 0
    raise ValueError(name)

def detector(U, tau):
    med = np.median(U, 0); d = np.linalg.norm(U - med, axis=1)
    m = np.median(d); mad = np.median(np.abs(d - m)) + 1e-12
    return (d - m) / (1.4826 * mad) > tau

# ---------------------------------------------------------------- attacks
def crafted(kind, u_h, benign, f, rng, u_bd=None, cfg=None):
    if kind == 'sf': return -3.0 * u_h
    if kind == 'gn': return rng.standard_normal(u_h.shape) * (3 * benign.std(0) + 1e-6)
    if kind == 'lie':
        n = len(benign) + f; s = n // 2 + 1 - f; z = _norm.ppf((n - s) / n); return benign.mean(0) - z * benign.std(0)
    if kind == 'minmax':   # Shejwalkar & Houmansadr AGR-agnostic Min-Max, perturbation -std
        mu, p = benign.mean(0), -benign.std(0)
        dmax = max(np.linalg.norm(a - b) for a in benign for b in benign)
        lo, hi = 0.0, 50.0
        for _ in range(30):
            g = (lo + hi) / 2; m = mu + g * p
            if np.max(np.linalg.norm(benign - m, axis=1)) <= dmax: lo = g
            else: hi = g
        return mu + lo * p
    if kind == 'bd': return cfg['bd_boost'] * u_bd
    raise ValueError(kind)

def spoof(W0, X, y, cfg, seed, target_u, rng, k, placement='last', norm_match=True):
    """Fabricate k steps (last-k or random), each pushed towards target_u, with norm capped at
    eta*G (Stage-1 bound) and, if norm_match, just below the largest honest step norm (evades top-q)."""
    sch = schedule(len(y), cfg['B'], cfg['E'], seed); S = len(sch)
    traj_h, _ = local_train(W0, X, y, cfg, seed); u_h = flat(traj_h[-1]) - flat(W0)
    hn = [np.linalg.norm(flat(traj_h[s + 1]).astype(np.float64) - flat(traj_h[s])) for s in range(S)]
    cap = cfg['lr'] * cfg['clip']
    if norm_match: cap = min(cap, 0.999 * max(hn))
    k = min(k, S)
    fab = set(range(S - k, S)) if placement == 'last' else set(rng.choice(S, size=k, replace=False).tolist())
    traj = [W0]; W = W0
    for s_, b in enumerate(sch):
        Wn = sgd_step(W, X[b], y[b], cfg['lr'], cfg['clip'])
        if s_ in fab:
            remaining = target_u - (flat(W).astype(np.float64) - flat(W0))
            left = len([t for t in fab if t >= s_])
            step = remaining / left
            nrm = np.linalg.norm(step)
            if nrm > cap: step *= cap / nrm
            Wn = unflat(flat(W) + step.astype(DT), W)
        W = Wn; traj.append(W)
    return traj, sch, fab

# ---------------------------------------------------------------- run
VERA_M = {'vera', 'vera_s1', 'vera_noclin', 'vera_norep', 'vera_p1', 'vera_strict', 'pol'}

def run(dataset, method, attack, seed, cfg):
    cfg = dict(cfg, **cfg.get('over', {}).get(dataset, {}))
    rng = np.random.default_rng(1000 + seed)
    Xs, y, parts, te, ex = setup(dataset, seed, cfg)
    K = len(parts); mal = cfg['mal'][dataset][:cfg.get('f', len(cfg['mal'][dataset]))]; f = len(mal)
    C = int(y.max() + 1); spec = ex['specialist']
    W = init_model(Xs, C, seed, cfg); d = flat(W).size
    Xc = [Xs[p].copy() for p in parts]; labels = [y[p].copy() for p in parts]
    poisoned = [np.zeros(len(p), bool) for p in parts]
    tgt = cfg['bd_target'][dataset]
    if attack == 'lf':
        for j in mal: labels[j] = C - 1 - labels[j]; poisoned[j] = labels[j] != y[parts[j]]
    if attack == 'bd':
        for j in mal:
            cand = np.where(labels[j] != tgt)[0]; pick = rng.choice(cand, size=min(len(cand), int(cfg['bd_rho'] * len(labels[j]))), replace=False)
            Xc[j][pick] = add_trigger(Xc[j][pick]); labels[j][pick] = tgt; poisoned[j][pick] = True
    # natural (honest) clinical disagreement: per record, independent re-reading disagrees with prob phi_h
    noise = [rng.random(len(p)) < cfg['phi_h'] for p in parts]
    root_idx = rng.choice(np.concatenate(parts), size=min(cfg['root'], sum(len(p) for p in parts)), replace=False)
    keys = [H(b'key%d|%d' % (seed, j)) for j in range(K)]
    t0 = time.perf_counter()
    droots = [commit_len(b'dataset', [record_leaf(Xc[j][t], labels[j][t], i) for t, i in enumerate(parts[j])]) for j in range(K)]
    t_enrol = time.perf_counter() - t0
    disclosed = [set() for _ in range(K)]; rep = [0] * K; expelled = set()
    chk = [0] * K; mis = [0] * K
    if cfg.get('sleeper') and method in VERA_M:
        for j in mal: rep[j] = 1; disclosed[j] = set(parts[j].tolist())
    st = dict(spec_flag=0, spec_excl=0, spec_clip=0, mal_total=0, mal_in=0, audits=0, s2=0, fails=0, s1_fails=0,
              budget_hits=0, commit_t=[], s1_t=[], s2_t=[], honest_expelled=0, fer_events=0)
    is_vera = method in VERA_M and method != 'pol'
    curve, disc_curve, expel_rnd, srv_t = [], [], {}, []
    for rnd in range(cfg['R']):
        Wf = flat(W); U, ids, trajs, nw = [], [], {}, []
        honest = {}
        for j in range(K):
            if j in expelled: continue
            sd = seed * 100003 + rnd * 101 + j
            traj, sch = local_train(W, Xc[j], labels[j], cfg, sd)
            trajs[j] = (traj, sch); honest[j] = flat(traj[-1]).astype(np.float64) - Wf
        t_srv0 = time.perf_counter(); t_loc = 0.0
        benign = np.array([honest[j] for j in honest if j not in mal]) if any(j not in mal for j in honest) else None
        for j in honest:
            u = honest[j]
            if j in mal and attack in ('sf', 'gn', 'lie', 'minmax', 'bd'):
                tu = crafted(attack, u, benign, f, rng, u_bd=u, cfg=cfg)
                bounded = method in VERA_M or cfg.get('attack_mode') == 'bounded'
                if bounded:
                    sd = seed * 100003 + rnd * 101 + j
                    if method in VERA_M and not cfg.get('sleeper'):
                        k, pl, nm = cfg['kfab'], cfg['placement'], method != 'vera_s1'
                        if method == 'vera_s1': k, pl = 10 ** 9, 'last'          # no replay: fabricate everything
                    else:
                        k, pl, nm = 10 ** 9, 'last', False                         # bounded attacker vs baselines / sleeper
                    traj, sch, _ = spoof(W, Xc[j], labels[j], cfg, sd, tu, rng, k, pl, nm)
                    trajs[j] = (traj, sch); u = flat(traj[-1]).astype(np.float64) - Wf
                else: u = tu
            U.append(u); ids.append(j); nw.append(len(parts[j]))
        if not U: break                                   # every institution expelled
        U = np.array(U); ids = np.array(ids); nw = np.array(nw, float)
        Ss = np.array([len(trajs[j][1]) for j in ids])
        keep = np.ones(len(ids), bool); scale = np.ones(len(ids))
        if method in ('fedavg', 'normbound', 'normclip', 'krum', 'mkrum', 'median', 'trim', 'rfa', 'bucket', 'flame', 'fltrust'):
            root_u = None
            if method == 'fltrust':
                tr, _ = local_train(W, Xs[root_idx], y[root_idx], cfg, seed + rnd); root_u = flat(tr[-1]).astype(np.float64) - Wf
            agg, kp = aggregate(method, U, nw, f, rng, root_u, Ss, cfg)
            if kp is not None: keep = kp
        else:
            flags = detector(U, cfg['tau'])
            unflag_med = np.max(np.linalg.norm(U[~flags], axis=1)) if (~flags).any() else np.median(np.linalg.norm(U, axis=1))  # P2 cap: largest unflagged norm
            for a, j in enumerate(ids):
                sel = flags[a] or (is_vera and rng.random() < cfg['pi'])
                if not sel: continue
                if method == 'drop': keep[a] = False; continue
                traj, sch = trajs[j]; S = len(sch); st['audits'] += 1
                t0 = time.perf_counter(); head, roots = commit_trajectory(traj, sch, keys[j], rnd, j); st['commit_t'].append(time.perf_counter() - t0)
                # ---- Stage 1 (VERA) / log inspection (PoL)
                t0 = time.perf_counter(); ok = True
                L = cfg['stride']; idxs = list(range(0, S, L)) + [S]
                for s_ in idxs:
                    if ckpt_root(traj[s_], keys[j], s_) != roots[s_]: ok = False
                if ckpt_root(W, keys[j], 0) != roots[0]: ok = False
                norms = np.array([np.linalg.norm(flat(traj[s_ + 1]).astype(np.float64) - flat(traj[s_])) for s_ in range(S)])
                if is_vera:
                    cap = cfg['lr'] * cfg['clip'] * (1 + 1e-6)
                    for a_, b_ in zip(idxs[:-1], idxs[1:]):
                        if np.linalg.norm(flat(traj[b_]).astype(np.float64) - flat(traj[a_])) > (b_ - a_) * cap: ok = False
                st['s1_t'].append(time.perf_counter() - t0)
                if not ok:
                    keep[a] = False; expelled.add(j); st['fails'] += 1; st['s1_fails'] += 1; continue
                if method == 'vera_s1': continue
                # ---- Stage 2 decision
                if method == 'pol': need = True
                elif method == 'vera_norep': need = True
                else: need = rep[j] == 0 or rng.random() < max(cfg['amin'], 1.0 / (1 + rep[j]))
                if not need: continue
                qt, qr = (cfg['q'], 0) if method == 'pol' else (cfg['q_top'], cfg['q'] - cfg['q_top'])
                if is_vera and cfg['stride'] > 1: qt, qr = 0, cfg['q']   # per-step norms unknown with stride
                top = list(np.argsort(-norms)[:qt]); rest = [s_ for s_ in range(S) if s_ not in top]
                steps = sorted(top + list(rng.choice(rest, size=min(qr, len(rest)), replace=False)))
                new = set()
                for s_ in steps: new |= set(parts[j][sch[s_]].tolist())
                lim = cfg['t'] * len(parts[j]) * (1.0 if flags[a] else cfg['reserve'])   # random audits may use only part of the budget
                if len(disclosed[j] | new) > lim:
                    st['budget_hits'] += 1
                    if method == 'vera_p1':
                        if rep[j] == 0 and flags[a]: keep[a] = False
                    elif flags[a]:
                        scale[a] = min(1.0, unflag_med / (np.linalg.norm(U[a]) + 1e-12))
                        if j == spec: st['spec_clip'] += 1
                    continue
                disclosed[j] |= new; st['s2'] += 1
                t0 = time.perf_counter()
                loc = {g: t for t, g in enumerate(parts[j])}
                for s_ in steps:
                    b = sch[s_]
                    Wr = sgd_step(traj[s_], Xc[j][b], labels[j][b], cfg['lr'], cfg['clip'])
                    if method == 'pol':
                        dev = np.linalg.norm(flat(Wr).astype(np.float64) - flat(traj[s_ + 1])) / (norms[s_] + 1e-12)
                        if dev > cfg['pol_delta']: ok = False
                    elif cfg['eps'] == 0:
                        if not np.array_equal(flat(Wr), flat(traj[s_ + 1])): ok = False
                    else:
                        dev = np.linalg.norm(flat(Wr).astype(np.float64) - flat(traj[s_ + 1])) / (norms[s_] + 1e-12)
                        if dev > cfg['eps']: ok = False
                if method not in ('pol', 'vera_noclin'):
                    dis = np.array(sorted(new)); smp = rng.choice(dis, size=min(cfg['mc'], len(dis)), replace=False)
                    m_ = sum(int(poisoned[j][loc[g]] or noise[j][loc[g]]) for g in smp)
                    if method == 'vera_strict':
                        if m_ > 0: ok = False
                    else:
                        chk[j] += len(smp); mis[j] += m_
                        if binom.sf(mis[j] - 1, chk[j], cfg['phi0']) < cfg['alpha']: ok = False
                st['s2_t'].append(time.perf_counter() - t0)
                if not ok:
                    keep[a] = False; expelled.add(j); st['fails'] += 1
                    if j not in mal: st['honest_expelled'] += 1
                else: rep[j] += 1
            Ua = U * scale[:, None]
            agg = (nw[keep, None] * Ua[keep]).sum(0) / nw[keep].sum() if keep.any() else np.zeros(d)
            if spec in ids:
                a0 = int(np.where(ids == spec)[0][0]); st['spec_flag'] += int(flags[a0])
        if spec in ids:
            a0 = int(np.where(ids == spec)[0][0]); st['spec_excl'] += int(not keep[a0])
        for a, j in enumerate(ids):
            if j in mal: st['mal_total'] += 1; st['mal_in'] += int(keep[a])
        W = unflat(Wf + agg.astype(DT), W)
        srv_t.append(time.perf_counter() - t_srv0)
        for j in list(expelled):
            expel_rnd.setdefault(int(j), rnd)
        if cfg.get('curve'):
            pc = predict(W, Xs[te]); ytc = y[te]
            rc = [((pc == c) & (ytc == c)).sum() / max(1, (ytc == c).sum()) for c in range(C)]
            pt = dict(r=rnd, bacc=float(np.mean(rc)))
            if ex['rare'] is not None: pt['rare'] = float(rc[ex['rare']])
            if attack == 'bd':
                ntc = te[y[te] != tgt]; pt['asr'] = float((predict(W, add_trigger(Xs[ntc])) == tgt).mean())
            curve.append(pt)
            disc_curve.append([len(disclosed[j]) / len(parts[j]) for j in range(K)])
    # ---------------- evaluation
    p = predict(W, Xs[te]); yt = y[te]
    rec = [((p == c) & (yt == c)).sum() / max(1, (yt == c).sum()) for c in range(C)]
    out = dict(dataset=dataset, method=method, attack=attack, seed=seed, acc=float((p == yt).mean()), bacc=float(np.mean(rec)),
               rec=[float(r) for r in rec], d=int(d), **{k: v for k, v in st.items() if not k.endswith('_t')},
               commit_ms=1e3 * float(np.mean(st['commit_t'])) if st['commit_t'] else None,
               s1_ms=1e3 * float(np.mean(st['s1_t'])) if st['s1_t'] else None,
               s2_ms=1e3 * float(np.mean(st['s2_t'])) if st['s2_t'] else None,
               enrol_ms=1e3 * t_enrol, expelled_mal=len(expelled & set(mal)), expelled_honest=len(expelled - set(mal)),
               disclosed_spec=len(disclosed[spec]) / len(parts[spec]), attack_mode=cfg.get('attack_mode', 'unbounded'))
    out['srv_ms'] = 1e3 * float(np.mean(srv_t)); out['expel_rnd'] = expel_rnd; out['mal'] = [int(m) for m in mal]
    if cfg.get('curve'): out['curve'] = curve; out['disc_curve'] = disc_curve
    if ex['rare'] is not None: out['rare_rec'] = float(rec[ex['rare']])
    if ex['outlier_te'] is not None:
        po = predict(W, Xs[ex['outlier_te']]); out['rare_rec'] = float((po == y[ex['outlier_te']]).mean())  # outlier-site accuracy
    if attack == 'bd':
        nt = te[y[te] != tgt]; pt = predict(W, add_trigger(Xs[nt])); out['asr'] = float((pt == tgt).mean())
    return out

CFG = dict(K=10, mal={'thyroid': [8, 9], 'pneumo': [8, 9], 'heart': [2]}, hidden=[64, 32],
           R=40, E=2, B=32, lr=0.05, clip=1.0, tau=2.5, q=3, q_top=1, t=0.3, pi=0.1, eps=0.0, mc=16, root=100,
           kfab=4, placement='last', amin=0.2, phi_h=0.03, phi0=0.05, alpha=1e-3, stride=1, pol_delta=1e-2,
           reserve=0.5, bd_rho=0.3, bd_boost=3.0, bd_target={'thyroid': 1, 'pneumo': 0, 'heart': 0}, attack_mode='unbounded',
           over={'pneumo': dict(E=1, R=30), 'heart': dict(K=4, R=40, B=8, q=2, t=0.5)})
