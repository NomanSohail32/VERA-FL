"""The Auditor AU: Stage-1 certificate, challenges, Stage-2 provenance, replay and clinical test, privacy budget,
and reputation (Sections IV-E to IV-G). Every check returns a reason, so that a rejection can be justified."""
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom

from . import commitments as cm
from . import model as md
from .crypto import H, com, i8, mp_verify
from .randomness import step_rank, reread_rank

DT = np.float32


@dataclass
class InstitutionRecord:
    Lambda: bytes
    n: int
    U: set = field(default_factory=set)            # disclosed record positions (Eq. 19)
    contents: dict = field(default_factory=dict)   # hash of disclosed content -> identifier (Eq. 15)
    a: int = 0                                     # reputation: passed Stage-2 audits (Eq. 20)
    c: int = 0                                     # re-read records (Eq. 17)
    x: int = 0                                     # disagreements (Eq. 17)


class Auditor:
    def __init__(self, cfg, clinician):
        self.cfg, self.clinician = cfg, clinician
        self.db = {}
        self.repeats = []      # repeated contents seen in disclosures: (institution, id, earlier id)

    def register(self, j, Lambda, n):
        self.db[j] = InstitutionRecord(Lambda, n)

    # ---------------------------------------------------------------- Eq. (13): Stage-1 certificate
    def stage1(self, inst, r, head, W_r, W_sub):
        cfg = self.cfg
        op = inst.open_stage1(cfg.L)
        o, S = op['o'], op['o'][-1]
        R = []
        for s in range(S + 1):
            if s in op['ckpts']:
                Wf, salts = op['ckpts'][s]
                R.append(com('ckpt', cm.ckpt_leaves(Wf, salts)))
            else:
                R.append(op['R'][s])
        if cm.chain(r, inst.j, R, op['Q']) != head:
            return False, 'stage 1: openings do not reproduce the anchored head', {}, S, op['Q']
        if not np.array_equal(op['ckpts'][o[0]][0], cm.flat(W_r)):
            return False, 'stage 1: W_{j,0} differs from W^r', {}, S, op['Q']
        if not np.array_equal(op['ckpts'][o[-1]][0], cm.flat(W_sub)):
            return False, 'stage 1: last checkpoint differs from the submitted model', {}, S, op['Q']
        norms = {}
        for i in range(len(o) - 1):
            d = float(np.linalg.norm(op['ckpts'][o[i + 1]][0].astype(np.float64) - op['ckpts'][o[i]][0]))
            if d > (o[i + 1] - o[i]) * cfg.lr * cfg.clip * (1 + 1e-6):
                return False, f'stage 1: segment {o[i]}-{o[i + 1]} exceeds the clipped-SGD bound', {}, S, op['Q']
            if o[i + 1] - o[i] == 1:
                norms[o[i]] = d
        return True, 'stage 1 passed', norms, S, op['Q']

    # ---------------------------------------------------------------- Eq. (14): challenges
    def challenges(self, gamma, norms, S):
        cfg = self.cfg
        qt, qr = (cfg.q_t, cfg.q_r) if cfg.L == 1 else (0, cfg.q)
        top = sorted(range(S), key=lambda s: (-norms.get(s, 0.0), s))[:qt]
        rest = sorted((s for s in range(S) if s not in top), key=lambda s: (step_rank(gamma, s), s))[:qr]
        return sorted(top + rest)

    # ---------------------------------------------------------------- Eq. (19): privacy budget
    def budget_ok(self, j, N, flagged):
        rec = self.db[j]
        return len(rec.U | N) <= self.cfg.t * rec.n * (1.0 if flagged else self.cfg.rho_rs)

    # ---------------------------------------------------------------- Eq. (20): Stage-2 probability
    def theta(self, j):
        return max(self.cfg.a_min, 1.0 / (1 + self.db[j].a))

    # ---------------------------------------------------------------- Eqs. (15)-(18): Stage 2
    def stage2(self, inst, nu, Qset, Qroots, gamma):
        """Returns (V_2, reason, disclosed positions). Updates U_j, the clinical counters, and the content index."""
        cfg, j = self.cfg, inst.j
        rec = self.db[j]
        op = inst.open_stage2(Qset)
        N = set(op['records'])
        rec.U |= N                                                     # Eq. (23): U_j grows whenever Stage 2 runs
        id2pos = {rid: p for p, (rid, _, _) in op['records'].items()}
        sch = cm.schedule(rec.n, cfg.B, cfg.E, nu, j)
        # Eq. (15), conditions 1-2: schedule and minibatch commitments
        for s in Qset:
            ids = op['batches'][s]
            if [id2pos.get(i) for i in ids] != list(sch[s]):
                return False, f'provenance: minibatch {s} does not follow the schedule of Eq. (6)', N
            if com('batch', [op['salts'][s][i] + i8(i) for i in ids]) != Qroots[s]:
                return False, f'provenance: minibatch {s} does not match Q_(j,s)', N
        # Eq. (15), condition 3: records against Lambda_j with one multiproof
        opened = {p: cm.record_leaf(rid, x, y) for p, (rid, x, y) in op['records'].items()}
        if not mp_verify(rec.Lambda, 'dataset', rec.n, opened, op['proof']):
            return False, 'provenance: disclosed records do not match Lambda_j', N
        # Eq. (15), condition 4: content repeated under a different identifier
        for p, (rid, x, y) in op['records'].items():
            hx = H(np.asarray(x, DT).tobytes())
            first = rec.contents.setdefault(hx, rid)
            if first != rid:
                self.repeats.append((j, rid, first))
                if cfg.duplicate_policy == 'reject':
                    return False, f'provenance: record {rid} repeats the content of record {first}', N
        # Eq. (16): exact replay (eps = 0) or relative tolerance eps
        for s in Qset:
            W0, W1 = op['ckpt'][s]
            pos = [id2pos[i] for i in op['batches'][s]]
            Xb = np.stack([op['records'][p][1] for p in pos])
            yb = np.array([op['records'][p][2] for p in pos])
            Wn = cm.flat(md.sgd_step(cm.unflat(W0, inst._st['like']), Xb, yb, cfg.lr, cfg.clip))
            ok = np.array_equal(Wn, W1) if cfg.eps == 0 else \
                np.linalg.norm(Wn.astype(np.float64) - W1) <= cfg.eps * np.linalg.norm(W1.astype(np.float64) - W0)
            if not ok:
                return False, f'replay: step {s} does not reproduce the committed checkpoint', N
        # Eq. (17): cumulative clinical test on the re-read records M
        M = sorted(N, key=lambda p: reread_rank(gamma, op['records'][p][0]))[:min(cfg.m_c, len(N))]
        rec.c += len(M)
        rec.x += sum(int(self.clinician(op['records'][p]) != op['records'][p][2]) for p in M)
        p_j = float(binom.sf(rec.x - 1, rec.c, cfg.phi0))           # Pr[Bin(c_j, phi_0) >= x_j]
        if p_j < cfg.alpha:
            return False, f'clinical test: {rec.x} disagreements in {rec.c} re-read records (p = {p_j:.1e})', N
        return True, 'stage 2 passed', N
