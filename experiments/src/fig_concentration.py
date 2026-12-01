"""Fig. 3: thyroid without attack as the specialist centre's share of rare cases grows (input: results_e6.json from `aux_exp.py e6`)."""
import json, os, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
FIG = os.environ.get('VERA_FIG', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs'))
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.6, 'lines.linewidth': 1.6, 'legend.frameon': False})
COL = {'vera': '#2a78d6', 'drop': '#eb6834', 'fedavg': '#1baf7a', 'fltrust': '#eda100', 'mkrum': '#e87ba4'}
NAME = {'fedavg': 'FedAvg', 'mkrum': 'Multi-Krum', 'fltrust': 'FLTrust', 'drop': 'Detect&Drop', 'vera': 'VERA-FL'}
e6 = pd.DataFrame(json.load(open('results_e6.json'))['E6'])
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
for m in ['fedavg', 'drop', 'mkrum', 'fltrust', 'vera']:
    g = e6[e6.method == m].groupby('rare_share')
    for k, met in enumerate(['rare_rec', 'bacc']):
        mu = g[met].mean()
        ax[k].plot(mu.index, mu.values, marker='o', ms=4, color=COL[m], label=NAME[m], lw=2.2 if m == 'vera' else 1.4, zorder=3 if m == 'vera' else 2)
for k, yl in enumerate(['Rare-class recall', 'Balanced accuracy']):
    ax[k].set_xlabel('Share of rare cases held by the specialist centre'); ax[k].set_ylabel(yl); ax[k].set_xticks([0.5, 0.65, 0.8, 0.95])
ax[0].set_title('(a) Rare-class recall', fontsize=8); ax[1].set_title('(b) Balanced accuracy', fontsize=8)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, ncol=5, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(os.path.join(FIG, 'concentration.pdf'))
print('wrote', os.path.join(FIG, 'concentration.pdf'))
