"""The Model Manager MM: one round of VERA-FL (Sections IV-D and IV-H, Algorithm 1), plus the two reference
aggregation rules FedAvg and Detect&Drop."""
import numpy as np

from . import commitments as cm
from .crypto import LAMBDA
from .randomness import auditor_commitment, check_reveal, audit_seed, selected, coin


def detector(U, tau):
    """Eq. (10): robust z-score of the distance to the coordinate-wise median, flagged if above tau."""
    med = np.median(U, 0)
    d = np.linalg.norm(U - med, axis=1)
    mad = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-12
    return (d - np.median(d)) / mad > tau


class ModelManager:
    def __init__(self, cfg, auditor, rng, method='vera'):
        self.cfg, self.au, self.rng, self.method = cfg, auditor, rng, method
        self.expelled = set()
        self.log = []

    def run_round(self, r, W, insts):
        cfg, au = self.cfg, self.au
        # broadcast W^r, the schedule nonce nu^r, and AU's commitment c_hat^r (Section IV-D, step 1)
        nu = self.rng.bytes(LAMBDA)
        xi_au = self.rng.bytes(LAMBDA)                    # drawn by AU
        c_hat = auditor_commitment(r, xi_au)
        active = [I for I in insts if I.j not in self.expelled]
        subs = {I.j: I.local_train(W, r, nu, cfg) for I in active}
        ids = sorted(subs)
        Wf = cm.flat(W).astype(np.float64)
        U = np.array([cm.flat(subs[j][0]).astype(np.float64) - Wf for j in ids])
        flags = dict(zip(ids, detector(U, cfg.tau)))
        # step 2: MM's contribution after all heads; step 3: AU reveals, anyone checks
        xi_mm = self.rng.bytes(LAMBDA)
        assert check_reveal(r, xi_au, c_hat)
        unfl = [np.linalg.norm(U[a]) for a, j in enumerate(ids) if not flags[j]]
        N_r = max(unfl) if unfl else 0.0
        verdict, reason = {}, {}
        by_j = {I.j: I for I in active}
        for j in ids:
            if self.method == 'fedavg':
                verdict[j], reason[j] = 'Accept', 'no audit'
            elif self.method == 'drop':
                verdict[j], reason[j] = ('Drop', 'flagged') if flags[j] else ('Accept', 'unflagged')
            else:
                verdict[j], reason[j] = self.audit(by_j[j], r, nu, subs[j], W, flags[j], xi_mm, xi_au)
        # Eq. (22): aggregation with bounded acceptance
        num, den = np.zeros_like(Wf), 0.0
        for a, j in enumerate(ids):
            v = verdict[j]
            if v == 'Reject':
                self.expelled.add(j)
                continue
            if v == 'Drop':
                continue
            u = U[a] if v == 'Accept' else min(1.0, N_r / (np.linalg.norm(U[a]) + 1e-12)) * U[a]
            num += au.db[j].n * u
            den += au.db[j].n
        self.log.append({j: dict(verdict=verdict[j], flagged=bool(flags[j]), reason=reason[j]) for j in ids})
        return cm.unflat((Wf + num / max(den, 1e-12)).astype(np.float32), W) if den else W

    def audit(self, I, r, nu, sub, W, flagged, xi_mm, xi_au):
        """Algorithm 1 and Eq. (21) for one institution."""
        cfg, au, j = self.cfg, self.au, I.j
        W_sub, head = sub
        gamma = audit_seed(r, j, head, xi_mm, xi_au)                        # Eq. (11)
        if not selected(gamma, flagged, cfg.pi):                             # Eq. (12)
            return 'Accept', 'not selected'
        ok1, why, norms, S, Qroots = au.stage1(I, r, head, W, W_sub)         # Eq. (13)
        if not ok1:
            return 'Reject', why
        if coin(gamma) >= au.theta(j):                                       # Eq. (20)
            return 'Accept', 'stage 1 only (reputation)'
        Qset = au.challenges(gamma, norms, S)                                # Eq. (14)
        sch = cm.schedule(au.db[j].n, cfg.B, cfg.E, nu, j)
        N = {p for s in Qset for p in sch[s]}
        if not au.budget_ok(j, N, flagged):                                  # Eq. (19)
            if not flagged:
                return 'Accept', 'random audit, budget reserve reached'
            if cfg.exhaustion_policy == 'P1' and au.db[j].a > 0:
                return 'Accept', 'budget exhausted, accepted on reputation (P1)'
            return 'Scale', 'budget exhausted, bounded acceptance'
        ok2, why, _ = au.stage2(I, nu, Qset, Qroots, gamma)                  # Eqs. (15)-(18)
        if not ok2:
            return 'Reject', why
        au.db[j].a += 1                                                      # Eq. (23)
        return 'Accept', 'stage 2 passed'
