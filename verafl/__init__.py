"""VERA-FL: verification-based, poisoning-resilient federated learning for healthcare.

Reference implementation of the scheme of Section IV:
  crypto        Section IV-A   Eqs. (2)-(5), Proposition 1
  commitments   IV-B, IV-C     dataset commitment, Eqs. (6)-(9)
  randomness    IV-D           Eqs. (11)-(12), Lemma 3
  institution   IV-C           committed training, openings, attacker behaviours of Section VI-A
  auditor       IV-E to IV-G   Eqs. (13)-(20)
  manager       IV-D, IV-H     Eq. (10), Eqs. (21)-(23), Algorithm 1
  model, data   Section VI-A   Eq. (1), datasets and partitions
  federation    -              a complete federation with metrics
"""
from .config import Config, for_dataset
from .federation import run

__all__ = ['Config', 'for_dataset', 'run']
