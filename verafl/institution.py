"""The institution C_j (a hospital edge server): enrollment, committed local training (Section IV-C), and the
openings it gives to the Auditor in Stage 1 and Stage 2. Malicious behaviours of Section VI-A are subclasses."""
import numpy as np

from . import commitments as cm
from . import model as md
from .crypto import mp_prove, salt_ckpt, salt_batch

DT = np.float32


class Institution:
    """Honest institution. `ids` are global record identifiers, `X`, `y` the records as committed in Lambda_j."""

    role = 'honest'

    def __init__(self, j, ids, X, y, key):
        self.j, self.ids, self.X, self.y, self.key = j, list(map(int, ids)), X, np.asarray(y, int), key
        self.n = len(self.ids)
        self._st = None

    # ---------------------------------------------------------------- Section IV-B
    def enroll(self):
        """Lambda_j, registered with MM and AU before any global model exists."""
        return cm.dataset_commitment(self.ids, self.X, self.y)

    # ---------------------------------------------------------------- Section IV-C, Eqs. (6)-(9)
    def honest_trajectory(self, W0, sch, cfg):
        traj, W = [cm.flat(W0)], W0
        for b in sch:
            W = md.sgd_step(W, self.X[b], self.y[b], cfg.lr, cfg.clip)
            traj.append(cm.flat(W))
        return traj

    def trajectory(self, W0, sch, cfg, ctx):
        """Checkpoints W_{j,0..S_j} actually committed. Overridden by malicious institutions."""
        return self.honest_trajectory(W0, sch, cfg)

    def local_train(self, W0, r, nu, cfg, ctx=None):
        """Trains on the schedule of Eq. (6), commits by Eqs. (8)-(9), returns (submitted model, head h_j^r)."""
        sch = cm.schedule(self.n, cfg.B, cfg.E, nu, self.j)
        traj = self.trajectory(W0, sch, cfg, ctx or {})
        R = [cm.R_commit(traj[s], self.key, r, s) for s in range(len(traj))]
        Q = [cm.Q_commit([self.ids[p] for p in b], self.key, r, s) for s, b in enumerate(sch)] + [b'']
        self._st = dict(r=r, traj=traj, sch=sch, R=R, Q=Q, like=W0)
        self.after_commit()
        return cm.unflat(traj[-1], W0), cm.chain(r, self.j, R, Q)

    def after_commit(self):
        pass

    # ---------------------------------------------------------------- openings
    def open_stage1(self, L):
        """Opens W_{j,o_0..o_M} with salts and sends the other R_{j,s} and all Q_{j,s} (Section IV-E)."""
        st = self._st
        S = len(st['sch'])
        M = -(-S // L)
        o = [min(i * L, S) for i in range(M + 1)]
        ck = {s: (st['traj'][s], [salt_ckpt(self.key, st['r'], s, k) for k in range(cm.n_chunks(st['traj'][s].size))]) for s in o}
        return dict(o=o, ckpts=ck, R={s: st['R'][s] for s in range(S + 1) if s not in ck}, Q=st['Q'])

    def disclosed_positions(self, Qset):
        return sorted({p for s in Qset for p in self._st['sch'][s]})

    def open_stage2(self, Qset):
        """Discloses N with the minibatch salts, the challenged checkpoints, and one multiproof against Lambda_j."""
        st = self._st
        pos = self.disclosed_positions(Qset)
        leaves = [cm.record_leaf(i, self.X[t], self.y[t]) for t, i in enumerate(self.ids)]
        return dict(
            batches={s: [self.ids[p] for p in st['sch'][s]] for s in Qset},
            salts={s: {self.ids[p]: salt_batch(self.key, st['r'], s, self.ids[p]) for p in st['sch'][s]} for s in Qset},
            ckpt={s: (st['traj'][s], st['traj'][s + 1]) for s in Qset},
            records={p: (self.ids[p], self.X[p], int(self.y[p])) for p in pos},
            proof=mp_prove(leaves, pos))

    def planned_disclosure(self, Qset):
        return set(self.disclosed_positions(Qset))


# ==================================================================== malicious institutions (Section VI-A)
class LabelFlipper(Institution):
    """LF: enrolls and trains with labels y -> C-1-y. Caught by the clinical test of Eq. (17)."""
    role = 'lf'

    def __init__(self, j, ids, X, y, key, C):
        super().__init__(j, ids, X, C - 1 - np.asarray(y, int), key)


class Fabricator(Institution):
    """Model poisoning by last-k fabrication: an honest trajectory whose last k steps are pushed towards a
    crafted update, each capped at eta*G and just below the largest honest step norm (escapes top-q_t)."""
    role = 'fabricate'

    def target(self, W0, honest_update, ctx, cfg):
        return cfg.sf_factor * honest_update            # SF: -3 * honest update

    def trajectory(self, W0, sch, cfg, ctx):
        h = self.honest_trajectory(W0, sch, cfg)
        S = len(sch)
        norms = [np.linalg.norm(h[s + 1].astype(np.float64) - h[s]) for s in range(S)]
        cap = min(cfg.lr * cfg.clip, 0.999 * max(norms))
        tgt = self.target(W0, h[-1].astype(np.float64) - h[0], ctx, cfg)
        k = min(cfg.k_fab, S)
        fab = range(S - k, S)
        traj, W = [h[0]], W0
        for s, b in enumerate(sch):
            Wn = md.sgd_step(W, self.X[b], self.y[b], cfg.lr, cfg.clip)
            if s in fab:
                step = (tgt - (cm.flat(W).astype(np.float64) - h[0])) / (S - s)
                nrm = np.linalg.norm(step)
                if nrm > cap:
                    step *= cap / nrm
                Wn = cm.unflat(cm.flat(W) + step.astype(DT), W)
            W = Wn
            traj.append(cm.flat(W))
        return traj


class BackdoorAttacker(Fabricator):
    """Backdoor: a fraction bd_rho of the records gets the trigger and the target label (committed in Lambda_j),
    and the update is boosted bd_boost times through fabricated last steps."""
    role = 'bd'

    def __init__(self, j, ids, X, y, key, target_label, rng, cfg, add_trigger):
        X, y = X.copy(), np.asarray(y, int).copy()
        cand = np.where(y != target_label)[0]
        pick = rng.choice(cand, size=min(len(cand), int(cfg.bd_rho * len(y))), replace=False)
        X[pick] = add_trigger(X[pick])
        y[pick] = target_label
        super().__init__(j, ids, X, y, key)

    def target(self, W0, honest_update, ctx, cfg):
        return cfg.bd_boost * honest_update


class Swapper(Institution):
    """Trains on its schedule but discloses other records in Stage 2. Caught by Eq. (15)."""
    role = 'swap'

    def disclosed_positions(self, Qset):
        return sorted({(p + 1) % self.n for p in super().disclosed_positions(Qset)})


class Tamperer(Institution):
    """Changes a committed checkpoint after anchoring the head. Caught by Stage 1 (Lemma 2)."""
    role = 'tamper'

    def after_commit(self):
        tr = self._st['traj']
        s = min(3, len(tr) - 2)
        tr[s] = tr[s] + np.float32(1e-3)
