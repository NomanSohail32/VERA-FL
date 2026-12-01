"""Models and the clipped SGD step of Eq. (1), in single-threaded float32 NumPy (the arithmetic specification).

Copied unchanged from the experiment code, so the reference protocol replays exactly the arithmetic that
produced the results of Section VI. Set OPENBLAS_NUM_THREADS=1 before importing NumPy.
"""
import math
import numpy as np
from . import cnn as _cnn

DT = np.float32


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


def init_model(X, C, seed, hidden=(64, 32)):
    """MLP with the hidden layers of Section VI-A for tabular data, the two-layer CNN for images."""
    if X.ndim == 4:
        return _cnn.cnn_init(X.shape[-1], C, seed)
    return init([X.shape[1]] + list(hidden) + [C], seed)
