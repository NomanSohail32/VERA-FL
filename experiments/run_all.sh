#!/usr/bin/env bash
# Reproduces every result of the paper. Results are written to ./results, figures and LaTeX tables to ./outputs.
# Total time on one machine: about 1-2 days of CPU time (PneumoniaMNIST dominates). Steps are resumable.
set -e
export OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")/results"
S=../src

# Table II (main results), Table III (audit statistics), Table IV (ablation): 13 defences x 6 attacks
python3 $S/run2.py r2_thyroid.jsonl thyroid fedavg,normbound,normclip,krum,mkrum,median,trim,rfa,bucket,flame,fltrust,drop,pol,vera none,lf,sf,minmax,lie,bd 10
python3 $S/run2.py r2_heart.jsonl   heart   fedavg,normbound,normclip,krum,mkrum,median,trim,rfa,bucket,flame,fltrust,drop,pol,vera none,lf,sf,minmax,lie,bd 10
python3 $S/run2.py r2_pneumo.jsonl  pneumo  fedavg,normbound,mkrum,median,rfa,bucket,flame,fltrust,drop,pol,vera none,lf,sf,minmax,bd 5
python3 $S/run2.py r2_pneumo_b.jsonl pneumo fedavg,normbound,normclip,mkrum,median,trim,rfa,bucket,flame,fltrust,drop,pol,vera,vera_s1 none,lf,sf,minmax,lie,bd 3-4
#   adaptive attackers against norm-based defences (clipped-step variant)
python3 $S/run2.py r2_thyroid.jsonl thyroid fedavg,normbound,normclip,mkrum,flame,drop sf,minmax,bd 10 '{"attack_mode":"bounded"}'
python3 $S/run2.py r2_heart.jsonl   heart   fedavg,normbound,normclip,mkrum,flame,drop sf,minmax,bd 10 '{"attack_mode":"bounded"}'
python3 $S/run2.py r2_pneumo.jsonl  pneumo  fedavg,normbound,mkrum,flame,drop sf,minmax,bd 0-2 '{"attack_mode":"bounded"}'
#   ablation variants
python3 $S/run2.py r2_thyroid.jsonl thyroid vera_s1,vera_noclin,vera_norep none,lf,sf,minmax,lie,bd 5
python3 $S/run2.py r2_heart.jsonl   heart   vera_s1,vera_noclin,vera_norep none,lf,sf,minmax,lie,bd 5

# Fig. 3 (rare-case concentration)
python3 $S/aux_exp.py e6

# Fig. 4(a,b) detection and displacement, Table V (label noise, sleepers, sensitivity, budget, stride), Table VII (Merkle scaling), membership inference
python3 $S/aux2.py detect kfab sleeper noise sens stride tradeoff merkle_scaling mi

# Fig. 4(c) cross-platform replay, Fig. 6 gradient inversion, Table VII ResNet-18 overhead (needs PyTorch)
python3 $S/torch_exp.py det inv resnet

# Section VI-C: convergence, expulsion, budget use, heterogeneity, attacker fraction, scalability (Fig. 5, Table VI)
python3 $S/extra.py
python3 $S/extra2.py

# Figures and tables
python3 $S/make_figs2.py          # Tables II, III, IV: tab_main.tex, tab_audit.tex, tab_ablation.tex
python3 $S/fig_concentration.py   # concentration.pdf (Fig. 3)
python3 $S/figs_rev.py            # soundness.pdf (Fig. 4), figfacts.json
python3 $S/fig_inversion.py 8     # inversion.pdf (Fig. 6)
python3 $S/extra_an.py            # extra_facts.json (Table VI numbers)
python3 $S/fig_conv.py            # convergence.pdf (Fig. 5), conv_facts.json
python3 $S/multiproof_check.py    # Proposition 1 and the multiproof sizes of Section VI-D
