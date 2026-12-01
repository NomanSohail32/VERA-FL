# VERA-FL

Implementation of **VERA-FL: Commitment-Anchored Verification of Outlier Updates for Poisoning-Resilient Federated
Learning in the Internet of Medical Things** (M. N. Sohail and G. Lax). Instead of discarding unusual model updates, which penalises honest specialist
centres, VERA-FL audits them: every hospital commits to its training trajectory before detection, and an auditor
checks a bounded clipped-SGD certificate (Stage 1), exactly replays challenged steps, verifies the provenance of
the replayed records, and re-reads their labels with a tolerant clinical test (Stage 2), within a per-hospital
privacy budget.

The repository has two parts:

| Part | What it is |
|---|---|
| `verafl/` | **Reference implementation of Section IV**, one module per part of the scheme, every function annotated with the equation, lemma or proposition it implements. Runs complete federations from the command line. |
| `experiments/` | The simulation code, raw results and analysis scripts that produced **every table and figure of Section VI**. |

Both use the same data, models and clipped SGD step (`verafl/model.py` and `verafl/data.py` are copied unchanged
from the experiment code), so a step replayed by the reference auditor is bit-identical to the experiments.

## Installation

Python 3.10 or newer.

```bash
conda create -n verafl python=3.11 -y && conda activate verafl
pip install -r requirements.txt
```

`torch` is only needed for `experiments/src/torch_exp.py` (cross-framework replay, gradient inversion, ResNet-18).

**Always use one BLAS thread.** Single-threaded float32 arithmetic is the *arithmetic specification* of the paper,
and multi-threaded BLAS changes the reduction order, so exact replay would fail. `python -m verafl` sets it
automatically; for anything else run `export OPENBLAS_NUM_THREADS=1` (Windows: `set OPENBLAS_NUM_THREADS=1`).

## Quick start

```bash
python -m verafl --dataset thyroid --attack lf          # 40 rounds, ~5 s: the label flipper is expelled in round 2
python -m verafl --dataset heart --attack bd            # natural four-hospital split
python -m verafl --dataset pneumo --attack sf           # CNN on PneumoniaMNIST, ~1 s per round
python -m verafl --dataset thyroid --method drop        # Detect&Drop, for comparison (also: fedavg)
python -m verafl --dataset thyroid --attack bd --set t=0.5 q_r=1 exhaustion_policy=P1 --out result.json
python tests/test_verafl.py                             # 10 tests of the paper's statements (~2 min)
```

Each round prints the balanced accuracy (and the ASR under the backdoor), the flagged or non-accepted updates with
their verdicts, and the expelled institutions. At the end, every rejection is listed with its reason, for example
`round 2: institution 8 rejected (clinical test: 15 disagreements in 16 re-read records (p = 4.7e-19))`.

Attacks (`--attack`): `none`, `lf` (label flipping, committed at enrollment), `sf` (sign flipping through last-*k*
fabricated steps, norm-matched to escape the top-*q_t* challenge), `bd` (backdoor: 30% triggered records committed
at enrollment and a boosted update through fabricated steps), `swap` (discloses other records in Stage 2),
`tamper` (changes a checkpoint after anchoring the head). The full attack suite of Section VI (Min-Max, LIE,
sleepers, all 13 baselines) is in `experiments/`.

From Python:

```python
from verafl import run
res = run('thyroid', attack='bd', method='vera', seed=0, verbose=False, R=40, t=0.5)
print(res['metrics'], res['stats']['expelled_malicious'], res['stats']['rejections'])
```

## Code map (Section IV)

| Module | Paper | Content |
|---|---|---|
| `crypto.py` | IV-A, Eqs. (2)–(5), Prop. 1 | SHA-256, RFC 6962 Merkle tree hash, length- and type-bound commitments, HMAC salts, multiproofs and their size bound |
| `commitments.py` | IV-B, IV-C, Eqs. (6), (8), (9) | dataset commitment Λ_j, minibatch schedule, checkpoint and minibatch commitments, hash chain and head |
| `randomness.py` | IV-D, Eqs. (11)–(12), Lemma 3 | Auditor's commitment, joint audit seed γ, selection, Stage-2 coin, challenge and re-read ranks |
| `institution.py` | IV-C, Eq. (7) | committed local training, Stage-1 and Stage-2 openings, attacker behaviours of Section VI-A |
| `auditor.py` | IV-E to IV-G, Eqs. (13)–(20) | Stage-1 certificate, challenges, provenance with one multiproof, exact replay, cumulative clinical test, budget, reputation |
| `manager.py` | IV-D, IV-H, Eqs. (10), (21)–(23), Alg. 1 | detector, commit–reveal, verdict, aggregation with bounded acceptance, state updates; FedAvg and Detect&Drop |
| `model.py`, `data.py` | Eq. (1), Section VI-A | MLP, CNN, clipped SGD in float32, datasets and partitions |
| `federation.py`, `__main__.py` | | complete federation with the simulated clinician and the metrics of Section VI |
| `tests/test_verafl.py` | | Merkle/commitment binding, Prop. 1, schedule, commit–reveal, honest audits pass, tampering fails Stage 1 (Lemma 2), swapped records fail Eq. (15), label flipping fails the clinical test, detection of fabricated steps matches Theorem 2 / Eq. (24), false rejection of the clinical test below α (Prop. 2) |

## Parameters

`verafl/config.py` holds the defaults of Section VI-A, overridable with `--set KEY=VALUE` or keyword arguments:

| Parameter | Default | Meaning |
|---|---|---|
| `K`, `R`, `E`, `B` | 10, 40, 2, 32 | institutions, rounds, local epochs, batch size (PneumoniaMNIST: R=30, E=1; Fed-Heart-Disease: K=4, B=8) |
| `lr`, `clip` | 0.05, 1 | η and G of clipped SGD |
| `tau`, `pi` | 2.5, 0.1 | detection threshold, random-audit rate |
| `L`, `q_t`, `q_r`, `eps` | 1, 1, 2, 0 | Stage-1 stride, top-norm and random challenges, replay tolerance |
| `m_c`, `phi0`, `alpha` | 16, 0.05, 1e-3 | re-read records per audit, tolerated disagreement, test level |
| `t`, `rho_rs`, `a_min` | 0.3, 0.5, 0.2 | privacy budget, random-audit reserve, minimum Stage-2 probability (Fed-Heart-Disease: t=0.5, q=2) |
| `exhaustion_policy` | `P2` | bounded acceptance on budget exhaustion; `P1` accepts on reputation (ablation) |
| `duplicate_policy` | `report` | repeated contents among disclosed records are reported, not rejected, because genuine records can coincide (111 of the 7,200 thyroid patients share their feature vector with another patient); `reject` expels the institution |
| `phi_h`, `k_fab`, `bd_rho`, `bd_boost` | 0.03, 4, 0.3, 3 | honest clinical disagreement, fabricated steps, poisoned fraction, backdoor boost |
| `rare_share`, `dir_alpha` | 0.8, 1 | specialist centre's share of the rare class, Dirichlet concentration |

## Reproducing Section VI

See `experiments/README.md`. The raw results of every experiment are included, so all figures and LaTeX tables
can be regenerated in seconds:

```bash
cd experiments/results
python ../src/make_figs2.py; python ../src/fig_concentration.py; python ../src/figs_rev.py
python ../src/fig_inversion.py 8; python ../src/fig_conv.py; python ../src/extra_an.py
```

`experiments/run_all.sh` reruns everything from scratch (about one to two days of CPU time).

## Data

`data/` contains the three datasets with their sources and licences (`data/README.md`): Thyroid (UCI/PMLB),
the Heart Disease data of four hospitals (UCI, the Fed-Heart-Disease split of FLamby), and PneumoniaMNIST (MedMNIST v2).

## PyCharm

Open the `VERA-FL` folder, select the `verafl` conda interpreter, and in *Run → Edit Configurations → Edit
configuration templates → Python* add the environment variable `OPENBLAS_NUM_THREADS=1`. Run the module
`verafl` (Module name instead of Script path) with parameters such as `--dataset thyroid --attack lf`. For the
experiment scripts, set the working directory to `experiments/results`.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{sohail2026verafl,
  author  = {Muhammad Noman Sohail and Gianluca Lax},
  title   = {{VERA-FL}: Commitment-Anchored Verification of Outlier Updates for Poisoning-Resilient Federated Learning in the {Internet} of {Medical} {Things}},
  year    = {2026},
  note    = {Code: https://github.com/NomanSohail32/VERA-FL}
}
```

## License

The code is released under the MIT License (see `LICENSE`). The datasets in `data/` keep their original
CC BY 4.0 licences, listed in `data/README.md`.
