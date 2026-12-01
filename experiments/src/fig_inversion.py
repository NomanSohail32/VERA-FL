"""Fig. 6: gradient inversion of one Stage-1 step (input: inv_pneumo_B8.npz from `torch_exp.py inv`)."""
import os, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 8})
FIG = os.environ.get('VERA_FIG', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs'))
B = sys.argv[1] if len(sys.argv) > 1 else '8'
d = np.load(f'inv_pneumo_B{B}.npz'); T, Rc = d['true'][..., 0], d['rec'][..., 0]
n = len(T); fig, ax = plt.subplots(2, n, figsize=(7.0, 1.9))
for i in range(n):
    for r, img in enumerate([T[i], Rc[i]]):
        a = ax[r, i]; a.imshow(img, cmap='gray'); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_linewidth(0.8)
ax[0, 0].set_ylabel('true', fontsize=7); ax[1, 0].set_ylabel('recon.', fontsize=7)
fig.subplots_adjust(wspace=0.04, hspace=0.06, left=0.04, right=0.995, top=0.99, bottom=0.01)
fig.savefig(os.path.join(FIG, 'inversion.pdf')); print('wrote', os.path.join(FIG, 'inversion.pdf'))
