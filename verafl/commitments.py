"""Sections IV-B and IV-C: dataset commitment, minibatch schedule, checkpoint and minibatch commitments, hash chain.

Equation numbers refer to the manuscript.
"""
import math

import numpy as np

from .crypto import H, i8, com, salt_ckpt, salt_batch

DT = np.float32
CHUNK = 256  # float32 parameters per checkpoint leaf


# ------------------------------------------------------------------ Section IV-B: dataset commitment
def record_leaf(rid, x, y):
    """Leaf id_i || x_i || y_i of the dataset tree."""
    return i8(rid) + np.asarray(x, DT).tobytes() + i8(int(y))


def dataset_commitment(ids, X, y):
    """Lambda_j = Com(dataset, id_i || x_i || y_i : i in D_j), registered at enrollment. Binds content, labels and n_j."""
    return com('dataset', [record_leaf(i, X[t], y[t]) for t, i in enumerate(ids)])


# ------------------------------------------------------------------ Eq. (6): minibatch schedule
class HashDRBG:
    """Deterministic integer stream from a seed (SHA-256 in counter mode)."""

    def __init__(self, seed):
        self.seed, self.ctr = seed, 0

    def below(self, m):
        """Unbiased integer in [0, m) by rejection sampling."""
        lim = (2 ** 64 // m) * m
        while True:
            v = int.from_bytes(H(self.seed, i8(self.ctr))[:8], 'big')
            self.ctr += 1
            if v < lim:
                return v % m


def perm(n, seed):
    """Perm_n(seed): seeded Fisher-Yates shuffle of the positions 0..n-1."""
    p, g = list(range(n)), HashDRBG(seed)
    for i in range(n - 1, 0, -1):
        j = g.below(i + 1)
        p[i], p[j] = p[j], p[i]
    return p


def schedule(n, B, E, nu, j):
    """beta_{j,s} for s = e*M_j + m: sigma = H(sched || nu || j), Pi_e = Perm_n(H(sigma || e)),
    beta = {Pi_e(mB + b) : 0 <= b < min(B, n - mB)}. Positions index the institution's record list."""
    sigma = H(b'sched', nu, i8(j))
    M = math.ceil(n / B)
    out = []
    for e in range(E):
        P = perm(n, H(sigma, i8(e)))
        for m in range(M):
            out.append(P[m * B:min(n, (m + 1) * B)])
    return out


# ------------------------------------------------------------------ Eq. (8): checkpoint and minibatch commitments
def flat(W):
    return np.concatenate([w.ravel() for w in W]).astype(DT)


def unflat(v, like):
    out, o = [], 0
    for w in like:
        out.append(v[o:o + w.size].reshape(w.shape).astype(DT))
        o += w.size
    return out


def n_chunks(d):
    return math.ceil(d / CHUNK)


def ckpt_leaves(Wf, salts):
    return [salts[k] + Wf[k * CHUNK:(k + 1) * CHUNK].tobytes() for k in range(n_chunks(Wf.size))]


def R_commit(Wf, key, r, s):
    """R_{j,s} = Com(ckpt, rho_{s,k} || chunk_k(W_{j,s}) : k <= ceil(d/256))."""
    return com('ckpt', ckpt_leaves(Wf, [salt_ckpt(key, r, s, k) for k in range(n_chunks(Wf.size))]))


def Q_commit(ids, key, r, s):
    """Q_{j,s} = Com(batch, rho'_{s,i} || id_i : i in beta_{j,s}). Q_{j,S_j} is the empty string."""
    if ids is None:
        return b''
    return com('batch', [salt_batch(key, r, s, i) + i8(i) for i in ids])


# ------------------------------------------------------------------ Eq. (9): hash chain and anchored head
def chain(r, j, R, Q):
    """c_0 = H(chain || r || j), c_{s+1} = H(c_s || s || R_{j,s} || Q_{j,s}); returns the head h_j^r = c_{S_j+1}."""
    c = H(b'chain', i8(r), i8(j))
    for s in range(len(R)):
        c = H(c, i8(s), R[s], Q[s])
    return c
