"""Fig. 5: training over 40 rounds and budget use (input: x_conv.jsonl from `extra.py`)."""
import os as _os
FIG = _os.environ.get('VERA_FIG', _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', 'outputs'))
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e4e3df','grid.linewidth':0.6,'legend.frameon':False})
c=pd.DataFrame([json.loads(l) for l in open('x_conv.jsonl')])
M=[('fedavg','FedAvg','#52514e','-'),('drop','D&D','#eb6834','-'),('flame','FLAME','#6250d6','--'),('fltrust','FLTrust','#1baf7a','--'),('median','Median','#b5a642',':'),('vera','VERA-FL','#2a78d6','-')]
def series(ds,a,m,key):
    g=c[(c.dataset==ds)&(c.attack==a)&(c.method==m)]
    A=np.array([[p.get(key,np.nan) for p in cv] for cv in g.curve]); mu=np.nanmean(A,0); se=np.nanstd(A,0,ddof=1)/np.sqrt(len(A))
    return np.arange(1,A.shape[1]+1),mu,1.96*se
fig,ax=plt.subplots(1,4,figsize=(7.16,2.3))
pan=[('thyroid','sf','bacc','(a) Thyroid, SF','Balanced accuracy'),('thyroid','bd','asr','(b) Thyroid, backdoor','Attack success rate'),
     ('heart','sf','bacc','(c) Fed-Heart-Disease, SF','Balanced accuracy')]
for k,(ds,a,key,t,yl) in enumerate(pan):
    for m,lab,col,ls in M:
        x,mu,e=series(ds,a,m,key); lw=1.6 if m=='vera' else 1.0
        ax[k].plot(x,mu,ls,color=col,lw=lw,label=lab); ax[k].fill_between(x,mu-e,mu+e,color=col,alpha=0.12,lw=0)
    ax[k].set_title(t,fontsize=8); ax[k].set_xlabel('Round'); ax[k].set_ylabel(yl)
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=6,fontsize=7,bbox_to_anchor=(0.5,1.0))
# (d) privacy budget use over rounds (VERA, thyroid SF): specialist vs other honest vs attackers
g=c[(c.dataset=='thyroid')&(c.attack=='sf')&(c.method=='vera')]
sp=[];ho=[];ma=[]
for _,r in g.iterrows():
    D=np.array(r.disc_curve); sp.append(D[:,0]); ma.append(D[:,r.mal].mean(1)); ho.append(D[:,[j for j in range(D.shape[1]) if j!=0 and j not in r.mal]].mean(1))
x=np.arange(1,len(sp[0])+1)
for arr,lab,col in [(sp,'specialist $C_1$','#2a78d6'),(ho,'other honest','#52514e'),(ma,'attackers','#eb6834')]:
    A=np.array(arr); mu=A.mean(0); e=1.96*A.std(0,ddof=1)/np.sqrt(len(A))
    ax[3].plot(x,mu,color=col,lw=1.3,label=lab); ax[3].fill_between(x,mu-e,mu+e,color=col,alpha=0.12,lw=0)
ax[3].axhline(0.3,color='#6250d6',ls=':',lw=1.0,label='budget $t$'); ax[3].set_ylim(0,0.33)
ax[3].set_title('(d) Budget used, SF',fontsize=8); ax[3].set_xlabel('Round'); ax[3].set_ylabel('Records disclosed / $n_j$'); ax[3].legend(fontsize=6,loc='center right',bbox_to_anchor=(1.0,0.55))
fig.tight_layout(rect=(0,0,1,0.9)); fig.savefig(_os.path.join(FIG, 'convergence.pdf'))
# facts for text
out={}
for ds,a,key in [('thyroid','sf','bacc'),('thyroid','bd','asr'),('heart','sf','bacc'),('thyroid','none','bacc')]:
    for m,_,_,_ in M:
        x,mu,e=series(ds,a,m,key); out[f'{ds}|{a}|{key}|{m}']=dict(r5=float(mu[4]),r10=float(mu[9]),r20=float(mu[19]),final=float(mu[-1]),max=float(mu.max()))
out['budget']=dict(spec_final=float(np.array(sp).mean(0)[-1]),hon_final=float(np.array(ho).mean(0)[-1]),mal_final=float(np.array(ma).mean(0)[-1]),
                   spec_r10=float(np.array(sp).mean(0)[9]),spec_r20=float(np.array(sp).mean(0)[19]))
json.dump(out,open('conv_facts.json','w'),indent=1)

