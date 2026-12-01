"""Section VI-C grid (Fig. 5, Table VI). python extra.py  -> writes x_*.jsonl (resumable)"""
import os, sys, json, itertools
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from multiprocessing import Pool
import vera2

def tasks():
    T = []
    base6 = ['fedavg', 'drop', 'flame', 'fltrust', 'median', 'vera']
    # E1 convergence, expulsion, budget use, server time
    for ds, ns in [('thyroid', 10), ('heart', 10)]:
        atks = ['none', 'sf', 'bd'] if ds == 'thyroid' else ['none', 'sf', 'lf']
        for s, a, m in itertools.product(range(ns), atks, base6):
            T.append(('x_conv', ds, m, a, s, dict(curve=True)))
        for s, a in itertools.product(range(ns), ['lf', 'minmax', 'lie'] if ds == 'thyroid' else ['minmax', 'lie', 'bd']):
            T.append(('x_conv', ds, 'vera', a, s, dict(curve=True)))
    # E2 non-IID degree
    for al, s, a, m in itertools.product([0.1, 0.3, 1.0, 10.0], range(10), ['none', 'sf', 'bd'], base6):
        T.append(('x_noniid', 'thyroid', m, a, s, dict(dir_alpha=al)))
    # E3 attacker fraction (K=10)
    for f, s, a, m in itertools.product([1, 2, 3, 4], range(10), ['sf', 'bd'], ['fedavg', 'drop', 'flame', 'median', 'vera']):
        T.append(('x_frac', 'thyroid', m, a, s, dict(mal={'thyroid': list(range(10 - f, 10)), 'pneumo': [8, 9], 'heart': [2]}, fr=f)))
    # E4 scalability in K (f = 20% of K)
    for K, s, a, m in itertools.product([10, 20, 50], range(5), ['none', 'sf', 'bd'], ['fedavg', 'drop', 'flame', 'vera']):
        f = K // 5
        T.append(('x_scale', 'thyroid', m, a, s, dict(K=K, mal={'thyroid': list(range(K - f, K)), 'pneumo': [8, 9], 'heart': [2]})))
    return T

def key(t):
    return (t[0], t[1], t[2], t[3], t[4], json.dumps(t[5], sort_keys=True))

def work(t):
    out, ds, m, a, s, ov = t
    r = vera2.run(ds, m, a, s, dict(vera2.CFG, **ov)); r['tag'] = json.dumps(ov, sort_keys=True)
    return out, r

if __name__ == '__main__':
    T = tasks(); done = set()
    for fn in set(t[0] for t in T):
        if os.path.exists(fn + '.jsonl'):
            for l in open(fn + '.jsonl'):
                try: r = json.loads(l)
                except Exception: continue
                done.add((fn, r['dataset'], r['method'], r['attack'], r['seed'], r['tag']))
    T = [t for t in T if key(t) not in done]
    # cheap first: order by K
    T.sort(key=lambda t: t[5].get('K', 10))
    print('todo', len(T), flush=True)
    with Pool(2) as P:
        for i, (out, r) in enumerate(P.imap_unordered(work, T, chunksize=1)):
            with open(out + '.jsonl', 'a') as f: f.write(json.dumps(r) + '\n')
            if i % 50 == 0: print(i, flush=True)
    print('DONE', flush=True)
