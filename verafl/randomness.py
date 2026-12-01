"""Section IV-D: joint audit seed by commit and reveal, and the audit decisions derived from it.

Equation numbers refer to the manuscript. Lemma 3 shows that the seed is unpredictable to an institution
when it fixes its head, as long as either the Model Manager or the Auditor follows the protocol.
"""
from .crypto import H, i8, to_unit


def auditor_commitment(r, xi_au):
    """c_hat^r = H(nonce || r || xi_AU^r), published by AU before round r and broadcast with W^r."""
    return H(b'nonce', i8(r), xi_au)


def check_reveal(r, xi_au, c_hat):
    """Anyone checks the revealed xi_AU^r against c_hat^r."""
    return auditor_commitment(r, xi_au) == c_hat


def audit_seed(r, j, head, xi_mm, xi_au):
    """Eq. (11): gamma_j^r = H(seed || r || j || h_j^r || xi_MM^r || xi_AU^r)."""
    return H(b'seed', i8(r), i8(j), head, xi_mm, xi_au)


# ------------------------------------------------------------------ Eq. (12): derived decisions
def selected(gamma, flagged, pi):
    """sel_j = 1[flagged] or 1[U(H(sel || gamma)) < pi]."""
    return bool(flagged) or to_unit(H(b'sel', gamma)) < pi


def coin(gamma):
    """coin_j = U(H(coin || gamma)), compared with theta(a_j) in Eq. (20)."""
    return to_unit(H(b'coin', gamma))


def step_rank(gamma, s):
    """rk_j(s) = H(steps || gamma || s), chooses the random challenges of Eq. (14)."""
    return H(b'steps', gamma, i8(s))


def reread_rank(gamma, rid):
    """rk'_j(i) = H(reread || gamma || i), chooses the re-read records of Eq. (17)."""
    return H(b'reread', gamma, i8(rid))
