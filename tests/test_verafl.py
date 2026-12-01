"""Tests of the reference implementation against the statements of the paper.
Run with `python -m pytest tests` or `python tests/test_verafl.py` (no pytest needed)."""
import os
import sys
from math import comb

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np  # noqa: E402
from scipy.stats import binom  # noqa: E402

from verafl import crypto as cr, commitments as cm, data as dt, model as md  # noqa: E402
from verafl.auditor import Auditor  # noqa: E402
from verafl.config import for_dataset  # noqa: E402
from verafl.institution import Institution, Fabricator, LabelFlipper, Swapper, Tamperer  # noqa: E402
from verafl.randomness import audit_seed, auditor_commitment, check_reveal  # noqa: E402


# ------------------------------------------------------------------ Section IV-A
def test_merkle_and_commitments():
    a, b, c = b'a', b'b', b'c'
    assert cr.mth([a]) == cr.H(b'\x00', a)
    assert cr.mth([a, b, c]) == cr.H(b'\x01', cr.mth([a, b]), cr.mth([c]))          # RFC 6962 split, no duplication
    assert cr.mth([a, b]) != cr.H(b'\x00', cr.H(b'\x00', a) + cr.H(b'\x00', b))    # leaf / node separation
    assert cr.com('t', [a, b]) != cr.com('t', [a, b, b''])                           # length binding, Eq. (3)
    assert cr.com('t', [a, b]) != cr.com('u', [a, b])                                # type binding


def test_multiproof_roundtrip_and_proposition_1():
    rng = np.random.default_rng(0)
    for n in list(range(2, 80)) + [200, 500, 1000]:
        leaves = [rng.bytes(24) for _ in range(n)]
        C = cr.com('dataset', leaves)
        for m in sorted(m for m in {1, 2, 5, n // 3, n // 2, n - 1} if 0 < m < n):
            I = sorted(rng.choice(n, size=m, replace=False).tolist())
            pr = cr.mp_prove(leaves, I)
            assert cr.mp_verify(C, 'dataset', n, {i: leaves[i] for i in I}, pr)
            assert len(pr) <= cr.mp_bound(n, m)                                      # Eq. (5)
            bad = {i: leaves[i] for i in I}
            bad[I[0]] = b'x' + bad[I[0]]
            assert not cr.mp_verify(C, 'dataset', n, bad, pr)                       # binding
            assert not cr.mp_verify(C, 'dataset', n + 1, {i: leaves[i] for i in I}, pr)


# ------------------------------------------------------------------ Sections IV-C and IV-D
def test_schedule_visits_every_record_once_per_epoch():
    S = cm.schedule(10, 3, 2, b'nonce', 1)
    assert [len(b) for b in S] == [3, 3, 3, 1, 3, 3, 3, 1]
    assert sorted(sum(S[:4], [])) == list(range(10)) and sorted(sum(S[4:], [])) == list(range(10))
    assert cm.schedule(10, 3, 2, b'nonce', 1) == S and cm.schedule(10, 3, 2, b'other', 1) != S


def test_commit_reveal_seed():
    rng = np.random.default_rng(1)
    xa, xm, h = rng.bytes(16), rng.bytes(16), rng.bytes(32)
    c = auditor_commitment(5, xa)
    assert check_reveal(5, xa, c) and not check_reveal(5, rng.bytes(16), c)
    g = audit_seed(5, 2, h, xm, xa)
    assert g != audit_seed(5, 2, h, rng.bytes(16), xa) and g != audit_seed(5, 2, h, xm, rng.bytes(16))


# ------------------------------------------------------------------ forced audits (Stage 1 and Stage 2)
def _setup():
    cfg = for_dataset('thyroid', t=1.0, rho_rs=1.0, E=1)
    Xs, y, parts, te, ex = dt.load_federation('thyroid', 0, K=6)
    W = md.init_model(Xs, int(y.max() + 1), 0)
    truth = {i: int(l) for i, l in enumerate(y)}
    return cfg, Xs, y, parts, W, truth


def _audit(I, cfg, W, truth, rng, r=0):
    au = Auditor(cfg, lambda rec: truth[rec[0]])
    au.register(I.j, I.enroll(), I.n)
    nu = rng.bytes(16)
    W_sub, head = I.local_train(W, r, nu, cfg)
    gamma = audit_seed(r, I.j, head, rng.bytes(16), rng.bytes(16))
    ok1, why, norms, S, Q = au.stage1(I, r, head, W, W_sub)
    if not ok1:
        return 'stage1', why, S
    ok2, why, _ = au.stage2(I, nu, au.challenges(gamma, norms, S), Q, gamma)
    return ('pass' if ok2 else 'stage2'), why, S


def test_honest_institution_passes():
    cfg, Xs, y, parts, W, truth = _setup()
    rng = np.random.default_rng(2)
    I = Institution(3, parts[3], Xs[parts[3]], y[parts[3]], b'k3')
    assert all(_audit(I, cfg, W, truth, rng, r)[0] == 'pass' for r in range(5))


def test_tampering_after_anchoring_fails_stage1():                                  # Lemma 2
    cfg, Xs, y, parts, W, truth = _setup()
    I = Tamperer(3, parts[3], Xs[parts[3]], y[parts[3]], b'k3')
    assert _audit(I, cfg, W, truth, np.random.default_rng(3))[0] == 'stage1'


def test_swapped_records_fail_provenance():                                         # Eq. (15)
    cfg, Xs, y, parts, W, truth = _setup()
    I = Swapper(3, parts[3], Xs[parts[3]], y[parts[3]], b'k3')
    res, why, _ = _audit(I, cfg, W, truth, np.random.default_rng(4))
    assert res == 'stage2' and why.startswith('provenance')


def test_label_flipping_fails_clinical_test():                                      # Eq. (17), Proposition 2
    cfg, Xs, y, parts, W, truth = _setup()
    I = LabelFlipper(3, parts[3], Xs[parts[3]], y[parts[3]], b'k3', int(y.max() + 1))
    res, why, _ = _audit(I, cfg, W, truth, np.random.default_rng(5))
    assert res == 'stage2' and why.startswith('clinical')


def test_fabrication_detection_matches_theorem_2(trials=80):                       # Eq. (24)
    cfg, Xs, y, parts, W, truth = _setup()
    rng = np.random.default_rng(6)
    I = Fabricator(3, parts[3], Xs[parts[3]], y[parts[3]], b'k3')
    res = [_audit(I, cfg, W, truth, rng, r) for r in range(trials)]
    S, k = res[0][2], cfg.k_fab
    p_k = 1 - comb(S - cfg.q_t - k, cfg.q_r) / comb(S - cfg.q_t, cfg.q_r)
    det = np.mean([v != 'pass' for v, _, _ in res])
    se = np.sqrt(p_k * (1 - p_k) / trials)
    print(f'fabricated last {k} of S={S} steps: detected {det:.3f}, Theorem 2: {p_k:.3f}')
    assert abs(det - p_k) < 4 * se + 0.02


def test_clinical_test_false_rejection_below_alpha():                              # Proposition 2
    cfg = for_dataset('thyroid')
    rng = np.random.default_rng(7)
    rej = 0
    for _ in range(20000):
        x = rng.binomial(cfg.m_c, cfg.phi0)                  # honest disagreement at the tolerated rate
        rej += binom.sf(x - 1, cfg.m_c, cfg.phi0) < cfg.alpha
    assert rej / 20000 <= cfg.alpha


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    for n, f in tests:
        f()
        print('passed', n)
    print(f'all {len(tests)} tests passed')
