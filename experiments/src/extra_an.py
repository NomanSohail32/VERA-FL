"""Numbers of Table VI (means and 95% t-intervals) from the x_*.jsonl files of `extra.py`."""
import json, numpy as np, pandas as pd, collections
from scipy import stats
def load(fn):
    try: return pd.DataFrame([json.loads(l) for l in open(fn)])
    except FileNotFoundError: return pd.DataFrame()
def ci(v):
    v=np.asarray(v,float); v=v[~np.isnan(v)]
    if len(v)<2: return (float(v.mean()) if len(v) else np.nan, 0.0, len(v))
    return float(v.mean()), float(stats.t.ppf(0.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))), len(v)
F={}
# ---------- E1 convergence / expulsion / budget / server time
c=load('x_conv.jsonl')
if len(c):
    tab=collections.defaultdict(dict)
    for (ds,a,m),g in c.groupby(['dataset','attack','method']):
        tab[f'{ds}|{a}'][m]=dict(bacc=ci(g.bacc), rare=ci(g.rare_rec), asr=ci(g.asr) if 'asr' in g and g.asr.notna().any() else None,
                                 srv=ci(g.srv_ms), n=len(g))
    F['conv_final']=tab
    # rounds to expel attackers (VERA)
    ex={}
    for (ds,a),g in c[c.method=='vera'].groupby(['dataset','attack']):
        rounds=[]; frac=[]; hon=[]
        for _,r in g.iterrows():
            e={int(k):v for k,v in r.expel_rnd.items()}
            for m in r.mal: rounds.append(e.get(m,np.nan))
            frac.append(np.mean([m in e for m in r.mal])); hon.append(len([k for k in e if k not in r.mal]))
        rr=np.array(rounds,float)
        ex[f'{ds}|{a}']=dict(expelled_frac=float(np.mean(frac)), median_round=float(np.nanmedian(rr)) if np.isfinite(rr).any() else None,
                            mean_round=float(np.nanmean(rr)) if np.isfinite(rr).any() else None, max_round=float(np.nanmax(rr)) if np.isfinite(rr).any() else None,
                            honest_expelled=float(np.mean(hon)), n=len(g))
    F['expel']=ex
    # budget use at the end (fraction of records disclosed), specialist vs other honest
    bu={}
    for (ds,a),g in c[c.method=='vera'].groupby(['dataset','attack']):
        sp=[];ho=[]
        for _,r in g.iterrows():
            last=r.disc_curve[-1]; spec=3 if ds=='heart' else 0
            sp.append(last[spec]); ho+= [last[j] for j in range(len(last)) if j!=spec and j not in r.mal]
        bu[f'{ds}|{a}']=dict(spec=ci(sp), honest=ci(ho))
    F['budget']=bu
# ---------- E2 non-IID
n=load('x_noniid.jsonl')
if len(n):
    n['al']=n.tag.map(lambda t: json.loads(t)['dir_alpha'])
    F['noniid']={f'{al}|{a}|{m}':dict(bacc=ci(g.bacc),rare=ci(g.rare_rec),asr=ci(g.asr) if a=='bd' else None, exp_h=float(g.expelled_honest.mean()),n=len(g))
                 for (al,a,m),g in n.groupby(['al','attack','method'])}
# ---------- E3 attacker fraction
f=load('x_frac.jsonl')
if len(f):
    f['f']=f.tag.map(lambda t: json.loads(t)['fr'])
    F['frac']={f'{k}|{a}|{m}':dict(bacc=ci(g.bacc),rare=ci(g.rare_rec),asr=ci(g.asr) if a=='bd' else None,exp_mal=float(g.expelled_mal.mean()),n=len(g))
               for (k,a,m),g in f.groupby(['f','attack','method'])}
# ---------- E4 scalability
s=load('x_scale.jsonl')
if len(s):
    s['K']=s.tag.map(lambda t: json.loads(t)['K'])
    F['scale']={f'{K}|{a}|{m}':dict(bacc=ci(g.bacc),rare=ci(g.rare_rec),asr=ci(g.asr) if a=='bd' else None,srv=ci(g.srv_ms),
                 audits=float(g.audits.mean()),s2=float(g.s2.mean()),exp_mal=float(g.expelled_mal.mean()),exp_h=float(g.expelled_honest.mean()),n=len(g))
                for (K,a,m),g in s.groupby(['K','attack','method'])}
json.dump(F,open('extra_facts.json','w'),indent=1,default=float)
def show(sec):
    for k,v in F.get(sec,{}).items(): print(sec,k,{kk:(tuple(round(x,3) if isinstance(x,float) else x for x in vv) if isinstance(vv,tuple) else vv) for kk,vv in v.items()} if isinstance(v,dict) and 'n' in v else v)
if __name__=='__main__':
    import sys
    for sec in sys.argv[1:]: show(sec)
