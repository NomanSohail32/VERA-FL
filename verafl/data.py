"""Datasets and partitions of Section VI-A: Thyroid and PneumoniaMNIST with a specialist centre and a
Dirichlet split, and Fed-Heart-Disease with its natural four-hospital split. Copied from the experiment code."""
import os as _os
import numpy as np
import pandas as pd

DT = np.float32
DATA = _os.environ.get('VERA_DATA', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'data'))


def load(name):
    if name == 'thyroid':
        df = pd.read_csv(_os.path.join(DATA, 'ann_thyroid.tsv.gz'), sep='\t')
        y = df.pop('target').values.astype(int)
        y = y - 1                      # 0 = hyperthyroid (rare), 1 = hypothyroid, 2 = normal
        rare = 0
    X = df.values.astype(np.float64)
    return X, y, rare


def load_img(name):
    d = np.load(_os.path.join(DATA, 'img', f'{name}mnist.npz'), allow_pickle=False)
    X = np.concatenate([d['train_images'], d['val_images'], d['test_images']]).astype(np.float64) / 255.0
    if X.ndim == 3: X = X[..., None]
    y = np.concatenate([d['train_labels'], d['val_labels'], d['test_labels']]).ravel().astype(int)
    ntr = len(d['train_labels']) + len(d['val_labels'])
    rare = {'pneumonia': 0}[name]      # vascular lesions (1.4%); normal (minority) chest X-rays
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


def add_trigger(X):
    X = X.copy()
    if X.ndim == 4: X[:, -5:-1, -5:-1, :] = X.max()          # 4x4 bright patch, bottom-right
    else: X[:, :3] = 3.0                                        # three standardised features set to +3
    return X


def load_federation(dataset, seed, K=10, rare_share=0.8, dir_alpha=1.0):
    """Returns X (standardised float32), y, the institutions' record indices, the test indices, and extra info:
    the rare class, the specialist institution, and the outlier-site test indices for Fed-Heart-Disease."""
    if dataset == 'heart':
        X, y, site = load_heart()
        Xs, y, parts, te, te_site = split_heart(X, y, site, seed)
        return Xs, y, parts, te, dict(rare=None, specialist=3, outlier_te=te[te_site == 3], bd_target=0)
    if dataset == 'pneumo':
        X, y, rare, ntr = load_img('pneumonia')
    elif dataset == 'thyroid':
        (X, y, rare), ntr = load('thyroid'), None
    else:
        raise ValueError(dataset)
    Xs, y, parts, te = split(X, y, rare, K, seed, rare_share=rare_share, alpha=dir_alpha, ntr=ntr)
    return Xs, y, parts, te, dict(rare=rare, specialist=0, outlier_te=None, bd_target={'thyroid': 1, 'pneumo': 0}[dataset])
