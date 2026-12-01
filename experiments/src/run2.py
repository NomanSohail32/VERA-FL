"""Resumable grid runner: python run2.py OUT DATASET METHODS ATTACKS NSEEDS [json-overrides]"""
import os, sys, json, itertools
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import vera2
out, ds, ms, atk, ns = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(','), sys.argv[5]
seeds = range(int(ns.split('-')[0]), int(ns.split('-')[1]) + 1) if '-' in ns else range(int(ns))
extra = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
tag = json.dumps(extra, sort_keys=True)
done = set()
if os.path.exists(out):
    for l in open(out):
        try: r = json.loads(l)
        except Exception: continue; done.add((r['dataset'], r['method'], r['attack'], r['seed'], r.get('tag', '{}')))
with open(out, 'a') as f:
    for s, a, m in itertools.product(seeds, atk, ms):
        if (ds, m, a, s, tag) in done: continue
        r = vera2.run(ds, m, a, s, dict(vera2.CFG, **extra)); r['tag'] = tag
        f.write(json.dumps(r) + '\n'); f.flush()
