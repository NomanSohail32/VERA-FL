"""A complete VERA-FL federation: datasets, honest and malicious institutions, the simulated clinician, the
Auditor and the Model Manager, and the metrics of Section VI (balanced accuracy, rare-class recall or
outlier-site accuracy, backdoor ASR, expulsions, disclosed records)."""
import time
from dataclasses import asdict

import numpy as np

from . import data as dt
from . import model as md
from .auditor import Auditor
from .config import for_dataset
from .crypto import H, i8
from .institution import Institution, LabelFlipper, Fabricator, BackdoorAttacker, Swapper, Tamperer
from .manager import ModelManager

ATTACKS = ('none', 'lf', 'sf', 'bd', 'swap', 'tamper')


def make_institutions(Xs, y, parts, cfg, attack, bd_target, rng):
    C = int(y.max() + 1)
    insts = []
    for j in range(cfg.K):
        ids, Xj, yj, key = parts[j], Xs[parts[j]], y[parts[j]], H(b'institution-key', i8(j))
        if j in cfg.mal and attack != 'none':
            if attack == 'lf':
                I = LabelFlipper(j, ids, Xj, yj, key, C)
            elif attack == 'sf':
                I = Fabricator(j, ids, Xj, yj, key)
            elif attack == 'bd':
                I = BackdoorAttacker(j, ids, Xj, yj, key, bd_target, rng, cfg, dt.add_trigger)
            elif attack == 'swap':
                I = Swapper(j, ids, Xj, yj, key)
            elif attack == 'tamper':
                I = Tamperer(j, ids, Xj, yj, key)
            else:
                raise ValueError(attack)
        else:
            I = Institution(j, ids, Xj, yj, key)
        insts.append(I)
    return insts


def evaluate(W, Xs, y, te, ex, attack):
    p = md.predict(W, Xs[te])
    yt = y[te]
    C = int(y.max() + 1)
    rec = [float(((p == c) & (yt == c)).sum() / max(1, (yt == c).sum())) for c in range(C)]
    out = dict(bacc=float(np.mean(rec)))
    if ex['rare'] is not None:
        out['rare_recall'] = rec[ex['rare']]
    if ex['outlier_te'] is not None:
        out['outlier_acc'] = float((md.predict(W, Xs[ex['outlier_te']]) == y[ex['outlier_te']]).mean())
    if attack == 'bd':
        nt = te[y[te] != ex['bd_target']]
        out['asr'] = float((md.predict(W, dt.add_trigger(Xs[nt])) == ex['bd_target']).mean())
    return out


def run(dataset='thyroid', attack='none', method='vera', seed=0, verbose=True, **overrides):
    """Runs one federation and returns its configuration, final metrics, per-round log and audit statistics."""
    cfg = for_dataset(dataset, **overrides)
    rng = np.random.default_rng(seed)
    Xs, y, parts, te, ex = dt.load_federation(dataset, seed, K=cfg.K, rare_share=cfg.rare_share, dir_alpha=cfg.dir_alpha)
    truth = {int(i): int(l) for i, l in enumerate(y)}
    C = int(y.max() + 1)

    def clinician(record):
        """Appointed clinician: re-reads the record and disagrees with the true label at rate phi_h."""
        rid = record[0]
        if rng.random() < cfg.phi_h:
            return int(rng.choice([c for c in range(C) if c != truth[rid]]))
        return truth[rid]

    insts = make_institutions(Xs, y, parts, cfg, attack, ex['bd_target'], rng)
    au = Auditor(cfg, clinician)
    for I in insts:
        au.register(I.j, I.enroll(), I.n)
    mm = ModelManager(cfg, au, rng, method)
    W = md.init_model(Xs, C, seed, cfg.hidden)
    t0 = time.perf_counter()
    for r in range(cfg.R):
        W = mm.run_round(r, W, insts)
        if verbose:
            m = evaluate(W, Xs, y, te, ex, attack)
            ev = {j: v['verdict'] for j, v in mm.log[-1].items() if v['verdict'] != 'Accept' or v['flagged']}
            print(f'round {r + 1:2d}  bacc {m["bacc"]:.3f}' + (f'  asr {m["asr"]:.2f}' if 'asr' in m else '')
                  + f'  flagged/non-accepted {ev}  expelled {sorted(mm.expelled)}', flush=True)
    res = evaluate(W, Xs, y, te, ex, attack)
    mal = set(cfg.mal) if attack != 'none' else set()
    stats = dict(
        expelled_malicious=sorted(mm.expelled & mal), expelled_honest=sorted(mm.expelled - mal),
        disclosed_fraction={j: round(len(au.db[j].U) / au.db[j].n, 3) for j in au.db},
        reputation={j: au.db[j].a for j in au.db}, repeated_contents=len(au.repeats),
        rejections=[(r + 1, j, v['reason']) for r, lg in enumerate(mm.log) for j, v in lg.items() if v['verdict'] == 'Reject'],
        seconds=round(time.perf_counter() - t0, 1))
    return dict(dataset=dataset, attack=attack, method=method, seed=seed, config=asdict(cfg), metrics=res, stats=stats, log=mm.log)
