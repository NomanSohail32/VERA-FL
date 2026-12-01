"""Section IV-A: hashing, RFC 6962 Merkle trees, length-bound commitments, salts, and multiproofs.

Equation numbers refer to the manuscript.
"""
import hashlib
import hmac
import math
import struct

LAMBDA = 16  # bytes: 128-bit salts and nonces (lambda = 128)


def H(*parts):
    """SHA-256 of the concatenation of byte strings (modelled as a random oracle)."""
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.digest()


def i8(n):
    """8-byte big-endian encoding of integers (lengths, rounds, indices)."""
    return struct.pack('>q', int(n))


def _b(x):
    return x.encode() if isinstance(x, str) else x


def to_unit(d):
    """U(x) = int(x) / 2^256, the map from a digest to [0, 1)."""
    return int.from_bytes(d, 'big') / 2.0 ** 256


# ------------------------------------------------------------------ Eq. (2): RFC 6962 Merkle tree hash
def split_point(n):
    """k = 2^(ceil(log2 n) - 1), the largest power of two smaller than n > 1."""
    return 1 << ((n - 1).bit_length() - 1)


def mth(leaves):
    """MTH(l_1..l_n): leaves hashed with prefix 0x00, internal nodes with 0x01, no duplication of odd nodes."""
    n = len(leaves)
    if n == 0:
        return H(b'')
    if n == 1:
        return H(b'\x00', leaves[0])
    k = split_point(n)
    return H(b'\x01', mth(leaves[:k]), mth(leaves[k:]))


# ------------------------------------------------------------------ Eq. (3): length- and type-bound commitment
def com(tag, leaves):
    """Com(tag, l_1..l_n) = H(0x02 || tag || n || MTH(l_1..l_n)), with n in 8 bytes."""
    return H(b'\x02', _b(tag), i8(len(leaves)), mth(leaves))


# ------------------------------------------------------------------ Eq. (4): salts from one institutional key
def prf(key, *parts):
    """HMAC-SHA-256 truncated to lambda = 128 bits, with domain-separated inputs."""
    msg = b'|'.join(_b(p) if isinstance(p, (str, bytes)) else str(p).encode() for p in parts)
    return hmac.new(key, msg, hashlib.sha256).digest()[:LAMBDA]


def salt_ckpt(key, r, s, k):
    """rho_{s,k} = PRF_kappa(ckpt || r || s || k), salt of chunk k of checkpoint s."""
    return prf(key, 'ckpt', r, s, k)


def salt_batch(key, r, s, i):
    """rho'_{s,i} = PRF_kappa(batch || r || s || i), salt of record identifier i in minibatch s."""
    return prf(key, 'batch', r, s, i)


# ------------------------------------------------------------------ multiproofs and Proposition 1
def mp_prove(leaves, I):
    """MP_I: roots of the maximal subtrees that contain no leaf of I, in left-to-right order."""
    I = sorted(set(I))
    out = []

    def rec(lo, hi, J):
        if not J:
            out.append(mth(leaves[lo:hi]))
            return
        if hi - lo == 1:
            return
        k = lo + split_point(hi - lo)
        rec(lo, k, [i for i in J if i < k])
        rec(k, hi, [i for i in J if i >= k])

    rec(0, len(leaves), I)
    return out


def mp_root(n, opened, proof):
    """Recompute MTH from the opened leaves {position: leaf} and MP_I through Eq. (2). None if malformed."""
    it = iter(proof)

    def rec(lo, hi, J):
        if not J:
            return next(it)
        if hi - lo == 1:
            return H(b'\x00', opened[lo])
        k = lo + split_point(hi - lo)
        return H(b'\x01', rec(lo, k, [i for i in J if i < k]), rec(k, hi, [i for i in J if i >= k]))

    if not opened or any(not 0 <= p < n for p in opened):
        return None
    try:
        root = rec(0, n, sorted(opened))
    except StopIteration:
        return None
    return None if next(it, None) is not None else root


def mp_verify(commitment, tag, n, opened, proof):
    """Vrfy of Eq. (15): the opened leaves and MP_I reproduce the length-bound commitment."""
    root = mp_root(n, opened, proof)
    return root is not None and H(b'\x02', _b(tag), i8(n), root) == commitment


def mp_bound(n, m):
    """Eq. (5): |MP_I| <= m * ceil(log2(n/m)) + m for 1 <= m < n."""
    return 0 if m >= n else m * math.ceil(math.log2(n / m)) + m
