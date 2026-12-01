import os as _os
FIG = _os.environ.get('VERA_FIG', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'outputs'))
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from math import comb
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e4e3df','grid.linewidth':0.6,'legend.frameon':False})
B='#2a78d6'; O='#eb6834'; G='#52514e'; P='#6250d6'; A='#1baf7a'
d=pd.DataFrame(json.load(open('s2_detect.json')))
fig,ax=plt.subplots(1,3,figsize=(7.16,2.25))
S=int(d.S.iloc[0])
ks=np.array(sorted(d.k.unique()))
theo=[1-comb(S-1-k,2)/comb(S-1,2) if S-1-k>=2 else 1 for k in ks]
r=d[(d.placement=='random')&(~d.norm_match)]; l=d[(d.placement=='last')&(d.norm_match)]
ax[0].plot(ks,theo,'--',color=G,lw=1.2,label='Thm. 2 ($q_t$=1, $q_r$=2)')
ax[0].plot(r.k,r.det_rand,'o',color=O,ms=4,label='random placement, $q_r$=3')
ax[0].plot(l.k,l.det_top,'o-',color=B,ms=4,lw=1.4,label='last-$k$ norm-matched')
ax[0].set_xscale('log',base=2); ax[0].set_xticks([1,2,4,8,16,32]); ax[0].set_xticklabels(['$2^0$','$2^1$','$2^2$','$2^3$','$2^4$','$2^5$'])
ax[0].set_xlabel('Fabricated steps $k$'); ax[0].set_ylabel('Detection prob. (one audit)'); ax[0].legend(fontsize=6,loc='upper left'); ax[0].set_title('(a) Detection, $S$=%d'%S,fontsize=8)
lr=d[(d.placement=='last')&(~d.norm_match)]
ax[1].plot(lr.k,lr.disp,'o-',color=B,ms=4,label='last-$k$ (measured)')
ax[1].plot(r.k,r.disp,'s-',color=O,ms=3.5,lw=1.0,label='random placement')
ax[1].plot(lr.k,lr.bound,'--',color=G,lw=1.2,label='$k\\eta G$')
ax[1].axhline(lr.target.iloc[0],color=P,ls=':',lw=1.0,label='desired (SF)')
ax[1].set_xscale('log',base=2); ax[1].set_yscale('log'); ax[1].set_xticks([1,2,4,8,16,32]); ax[1].set_xticklabels(['$2^0$','$2^1$','$2^2$','$2^3$','$2^4$','$2^5$'])
ax[1].set_xlabel('Fabricated steps $k$'); ax[1].set_ylabel('Displacement $\\Gamma$'); ax[1].legend(fontsize=6,loc='upper left'); ax[1].set_title('(b) Injected displacement',fontsize=8)
det=json.load(open('s2_det.json')); eps=np.logspace(-7,0,57)
cols={'torch_fp32_t1':(B,'fp32'),'torch_fp64':(A,'fp64'),'torch_bf16_autocast':(O,'bf16')}
for ds,ls in [('thyroid','-'),('pneumo','--')]:
    for k,(c,lab) in cols.items():
        v=np.array(det[ds][k]); ax[2].plot(eps,[(v>e).mean() for e in eps],ls,color=c,lw=1.3,label=f'{lab}' if ds=='thyroid' else None)
ax[2].set_xscale('log'); ax[2].set_xlabel('Tolerance $\\varepsilon$'); ax[2].set_ylabel('Honest replays rejected')
ax[2].set_title('(c) Cross-platform replay',fontsize=8); ax[2].legend(fontsize=6,loc='lower left',title='PyTorch',title_fontsize=6)
fig.tight_layout(); fig.savefig(_os.path.join(FIG, 'soundness.pdf'))
out={'theo':dict(zip(map(int,ks),theo)),'last_nm':l[['k','det_top','disp']].to_dict('records'),'rand':r[['k','det_rand','disp']].to_dict('records'),'last':lr[['k','det_top','disp','bound']].to_dict('records')}
for ds in det:
    for k in cols: v=np.array(det[ds][k]); out[f'{ds}_{k}']={str(e):float((v>e).mean()) for e in [0,1e-5,1e-4,1e-3,1e-2,0.1,0.3]}
    sn=np.array(det[ds]['step_norms']); out[f'{ds}_stepnorm']=dict(med=float(np.median(sn)),max=float(sn.max()),sum_per_S=float(sn.mean()))
json.dump(out,open('figfacts.json','w'),indent=1)
print(json.dumps(out,indent=0)[:3000])
