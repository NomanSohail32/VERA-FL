"""Small deterministic NumPy CNN (float32) used for the MedMNIST experiments.
conv3x3(Cin->8)-ReLU-maxpool2 -> conv3x3(8->16)-ReLU-crop10-maxpool2 -> FC(400->64)-ReLU -> FC(64->C)"""
import math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv


def cnn_init(cin, C, seed):
    rng = np.random.default_rng(seed); f32 = np.float32
    he = lambda shape, fan: (rng.standard_normal(shape) * math.sqrt(2.0 / fan)).astype(f32)
    return [he((3, 3, cin, 8), 9 * cin), np.zeros(8, f32), he((3, 3, 8, 16), 72), np.zeros(16, f32),
            he((400, 64), 400), np.zeros(64, f32), he((64, C), 64), np.zeros(C, f32)]


def _im2col(X):  # (N,H,W,C) -> (N,Ho,Wo,9C)
    P = swv(X, (3, 3), axis=(1, 2))           # N,Ho,Wo,C,3,3
    N, Ho, Wo, C = P.shape[:4]
    return np.ascontiguousarray(P.transpose(0, 1, 2, 4, 5, 3)).reshape(N, Ho, Wo, 9 * C)


def _pool(x):
    N, H, W, C = x.shape
    r = x.reshape(N, H // 2, 2, W // 2, 2, C); m = r.max(axis=(2, 4))
    return m, r


def cnn_forward(W, X, cache=False):
    K1, b1, K2, b2, F1, c1, F2, c2 = W
    col1 = _im2col(X); z1 = col1 @ K1.reshape(-1, 8) + b1; a1 = np.maximum(z1, 0)          # N,26,26,8
    p1, r1 = _pool(a1)                                                                       # N,13,13,8
    col2 = _im2col(p1); z2 = col2 @ K2.reshape(-1, 16) + b2; a2 = np.maximum(z2, 0)[:, :10, :10]  # N,10,10,16
    p2, r2 = _pool(a2)                                                                       # N,5,5,16
    h0 = p2.reshape(len(X), -1); z3 = h0 @ F1 + c1; h1 = np.maximum(z3, 0)
    out = h1 @ F2 + c2
    if not cache: return out
    return out, (col1, z1, a1, p1, r1, col2, z2, a2, p2, r2, h0, z3, h1)


def _unpool(dp, r, m):
    mask = (r == m[:, :, None, :, None, :])
    return (mask * dp[:, :, None, :, None, :]).reshape(r.shape[0], r.shape[1] * 2, r.shape[3] * 2, r.shape[5])


def cnn_grads(W, X, y):
    K1, b1, K2, b2, F1, c1, F2, c2 = W
    out, (col1, z1, a1, p1, r1, col2, z2, a2, p2, r2, h0, z3, h1) = cnn_forward(W, X, True)
    z = out - out.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    g = p; g[np.arange(len(y)), y] -= 1; g /= len(y)
    gF2 = h1.T @ g; gc2 = g.sum(0)
    g = (g @ F2.T) * (z3 > 0)
    gF1 = h0.T @ g; gc1 = g.sum(0)
    g = (g @ F1.T).reshape(p2.shape)
    da2 = _unpool(g, r2, p2)                                     # N,10,10,16
    dz2 = np.zeros(z2.shape, z2.dtype); dz2[:, :10, :10] = da2 * (z2[:, :10, :10] > 0)
    gK2 = (col2.reshape(-1, col2.shape[-1]).T @ dz2.reshape(-1, 16)).reshape(K2.shape); gb2 = dz2.sum((0, 1, 2))
    dcol = (dz2.reshape(-1, 16) @ K2.reshape(-1, 16).T).reshape(dz2.shape[:3] + (3, 3, 8))
    dp1 = np.zeros(p1.shape, p1.dtype); Ho, Wo = dz2.shape[1:3]
    for i in range(3):
        for j in range(3): dp1[:, i:i + Ho, j:j + Wo] += dcol[:, :, :, i, j]
    dz1 = _unpool(dp1, r1, p1) * (z1 > 0)
    gK1 = (col1.reshape(-1, col1.shape[-1]).T @ dz1.reshape(-1, 8)).reshape(K1.shape); gb1 = dz1.sum((0, 1, 2))
    return [gK1, gb1, gK2, gb2, gF1, gc1, gF2, gc2]


if __name__ == '__main__':  # gradient check
    rng = np.random.default_rng(0)
    W = [w.astype(np.float64) for w in cnn_init(3, 4, 0)]
    X = rng.standard_normal((3, 28, 28, 3)); y = np.array([0, 2, 3])
    def loss(W):
        o = cnn_forward(W, X); o = o - o.max(1, keepdims=True)
        return float((-o[np.arange(3), y] + np.log(np.exp(o).sum(1))).mean())
    G = cnn_grads(W, X, y)
    for l in range(8):
        idx = tuple(rng.integers(0, s) for s in W[l].shape); e = 1e-6
        W[l][idx] += e; lp = loss(W); W[l][idx] -= 2 * e; lm = loss(W); W[l][idx] += e
        print(l, (lp - lm) / (2 * e), G[l][idx])
