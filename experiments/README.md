# Experiments of Section VI

Simulation code, raw results and analysis scripts behind every table and figure of the paper. Run all scripts
from `experiments/results` with `OPENBLAS_NUM_THREADS=1`.

## Mapping to the paper

| Paper item | Experiment | Raw results (in `results/`) | Analysis |
|---|---|---|---|
| Table II (main results) | `run2.py` grids in `run_all.sh` | `r2_thyroid.jsonl`, `r2_heart.jsonl`, `r2_pneumo*.jsonl` | `make_figs2.py` → `tab_main.tex` |
| Table III (audit statistics) | same runs | same | `make_figs2.py` → `tab_audit.tex` |
| Table IV (ablation) | `run2.py` with `vera_s1`, `vera_noclin`, `vera_norep` | same | `make_figs2.py` → `tab_ablation.tex` |
| Fig. 3 (rare-case concentration) | `aux_exp.py e6` | `results_e6.json` | `fig_concentration.py` |
| Fig. 4 (a, b) (detection, displacement) | `aux2.py detect kfab` | `s2_detect.json`, `s2_kfab.json` | `figs_rev.py` |
| Fig. 4 (c) (replay across platforms) | `torch_exp.py det` | `s2_det.json` | `figs_rev.py` |
| Table V (label noise, sleepers, thresholds, budget) | `aux2.py noise sleeper sens tradeoff stride` | `s2_noise.json`, `s2_sleeper.json`, `s2_sens.json`, `s2_tradeoff.json`, `s2_stride.json` | values read from the JSON files |
| Fig. 5, Table VI (behaviour over training and at scale) | `extra.py`, `extra2.py` | `x_conv.jsonl`, `x_noniid.jsonl`, `x_frac.jsonl`, `x_scale.jsonl`, `x_small.jsonl` | `fig_conv.py`, `extra_an.py` |
| Fig. 6, leakage of the audit | `torch_exp.py inv`, `aux2.py mi` | `s2_inv*.json`, `inv_pneumo_B*.npz`, `s2_mi.json` | `fig_inversion.py 8` |
| Table VII (overhead), multiproof sizes | timings in `r2_*.jsonl`, `aux2.py merkle_scaling`, `torch_exp.py resnet`, `multiproof_check.py` | `s2_merkle.json`, `s2_resnet.json` | values read from the JSON files |

## Files in `src/`

| File | Content |
|---|---|
| `vera2.py` | Simulation of a federated run: commitments, partitions, backdoor trigger, the 13 baselines (FedAvg, NormBd, NormClip, Krum, Multi-Krum, Median, TrMean, RFA, Bucketing, FLAME, FLTrust, Detect&Drop, PoL-style verifier), the attacks (LF, SF, Min-Max, LIE, backdoor, norm-matched last-*k* spoofing, sleepers), the VERA-FL audit and its ablations, and `run()`. `CFG` holds the parameters of Section VI-A. |
| `vera.py`, `cnn.py` | Data loading and partitions, MLP, CNN, clipped SGD (identical to `verafl/model.py` and `verafl/data.py`), and the first-version runner used only for Fig. 3. |
| `run2.py` | Resumable grid runner: `python ../src/run2.py OUT DATASET METHODS ATTACKS SEEDS [json-overrides]`, e.g. `python ../src/run2.py my.jsonl thyroid vera,drop sf,bd 3 '{"t": 0.5}'`. |
| `aux2.py`, `aux_exp.py`, `torch_exp.py` | Auxiliary studies, concentration study, PyTorch experiments. |
| `extra.py`, `extra2.py` | Section VI-C grids. |
| `make_figs2.py`, `fig_*.py`, `figs_rev.py`, `extra_an.py`, `multiproof_check.py` | Analysis, figures and tables. |
| `smoke_test.py` | Two-round runs of five defences on each dataset (~1 min). |

## Relation to the reference implementation

`verafl/` implements Section IV literally. The simulation implements the same checks with two shortcuts that
leave the results unchanged: the audit randomness is drawn from NumPy streams instead of the joint seed of
Eqs. (11)–(12), with the same distributions, and disclosed records are verified against Λ_j one by one instead of
with one multiproof, which changes only the proof size (Proposition 1, measured by `multiproof_check.py`).
Repeated contents among disclosed records do not lead to rejection in either.

Each run is identified by dataset, method, attack, seed and overrides, and the runners skip runs already in their
output file, so interrupted grids resume. Thyroid and Fed-Heart-Disease runs take 1–35 s, PneumoniaMNIST runs
several minutes in the simulation, and the complete reproduction about one to two days of CPU time.
