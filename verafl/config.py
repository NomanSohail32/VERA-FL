"""Parameters of VERA-FL and of the federation, with the defaults of Section VI-A."""
from dataclasses import dataclass, field, replace


@dataclass
class Config:
    # federation and training (Section VI-A)
    K: int = 10                 # institutions
    R: int = 40                 # rounds
    E: int = 2                  # local epochs
    B: int = 32                 # batch size
    lr: float = 0.05            # eta
    clip: float = 1.0           # G
    hidden: tuple = (64, 32)    # MLP hidden layers
    rare_share: float = 0.8     # share of rare-class records held by the specialist centre
    dir_alpha: float = 1.0      # Dirichlet concentration of the other records
    # detection and selection, Eqs. (10) and (12)
    tau: float = 2.5
    pi: float = 0.1
    # Stage 1, Eq. (13)
    L: int = 1
    # Stage 2, Eqs. (14)-(18)
    q_t: int = 1
    q_r: int = 2
    eps: float = 0.0
    m_c: int = 16
    phi0: float = 0.05
    alpha: float = 1e-3
    duplicate_policy: str = 'report'  # repeated contents (Eq. 15): 'report' (default) or 'reject' (stricter, rejects honest coincident records)
    # budget and reputation, Eqs. (19)-(20)
    t: float = 0.3
    rho_rs: float = 0.5
    a_min: float = 0.2
    exhaustion_policy: str = 'P2'     # 'P2' bounded acceptance (VERA-FL), 'P1' accept on reputation (ablation)
    # simulated clinician and attackers (Section VI-A)
    phi_h: float = 0.03               # honest inter-rater disagreement
    k_fab: int = 4                    # fabricated last steps
    bd_rho: float = 0.3               # poisoned fraction of an attacker's records
    bd_boost: float = 3.0             # backdoor update boost
    sf_factor: float = -3.0           # SF target: -3 * honest update
    mal: tuple = (8, 9)               # malicious institutions

    @property
    def q(self):
        return self.q_t + self.q_r


PRESETS = {
    'thyroid': dict(),
    'pneumo': dict(R=30, E=1),
    'heart': dict(K=4, B=8, q_t=1, q_r=1, t=0.5, mal=(2,)),
}


def for_dataset(name, **overrides):
    """Default configuration of Section VI-A for a dataset, with optional overrides."""
    return replace(Config(), **{**PRESETS[name], **overrides})
