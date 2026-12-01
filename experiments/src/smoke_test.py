"""Quick check that the installation works: two-round runs of every defence on each dataset (about 1-2 min)."""
import os, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import vera2
for ds in ['thyroid', 'heart', 'pneumo']:
    for m in ['fedavg', 'drop', 'flame', 'fltrust', 'vera']:
        t = time.time(); r = vera2.run(ds, m, 'sf', 0, dict(vera2.CFG, R=2, over={'pneumo': dict(E=1, R=1), 'heart': dict(K=4, R=2, B=8, q=2, t=0.5)}))
        print(f'{ds:8s} {m:8s} bacc={r["bacc"]:.3f} audits={r["audits"]} stage2={r["s2"]} ({time.time() - t:.1f}s)', flush=True)
print('smoke test passed')
