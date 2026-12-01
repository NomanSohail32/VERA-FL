"""Size-aware setting (q=1, t=0.5) at K=50 and alpha=0.1 for Table VI and Section VI-C."""
import os, json, itertools
os.environ['OPENBLAS_NUM_THREADS']='1'
from multiprocessing import Pool
import vera2
def tasks():
    T=[]
    small=dict(q=1,q_top=1,t=0.5)
    for s,a in itertools.product(range(5),['none','sf','bd']):
        T.append(('x_small','thyroid','vera',a,s,dict(K=50,mal={'thyroid':list(range(40,50)),'pneumo':[8,9],'heart':[2]},**small)))
    for s,a in itertools.product(range(10),['none','sf','bd']):
        T.append(('x_small','thyroid','vera',a,s,dict(dir_alpha=0.1,**small)))
    return T
def work(t):
    out,ds,m,a,s,ov=t; r=vera2.run(ds,m,a,s,dict(vera2.CFG,**ov)); r['tag']=json.dumps(ov,sort_keys=True); return out,r
if __name__=='__main__':
    T=tasks(); T.sort(key=lambda t:-t[5].get('K',10))
    with Pool(2) as P:
        for out,r in P.imap_unordered(work,T):
            open(out+'.jsonl','a').write(json.dumps(r)+'\n')
    print('DONE')
