"""Command-line entry point: python -m verafl --dataset thyroid --attack lf --rounds 10"""
import argparse
import json
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from .federation import run, ATTACKS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='Run a VERA-FL federation (reference implementation of Section IV).')
    ap.add_argument('--dataset', default='thyroid', choices=['thyroid', 'heart', 'pneumo'])
    ap.add_argument('--attack', default='none', choices=ATTACKS)
    ap.add_argument('--method', default='vera', choices=['vera', 'fedavg', 'drop'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rounds', type=int, help='number of rounds R (default: Section VI-A)')
    ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE',
                    help='override parameters, e.g. t=0.5 q_r=1 duplicate_policy=report exhaustion_policy=P1')
    ap.add_argument('--out', help='write the full result (config, metrics, per-round log) as JSON')
    a = ap.parse_args()
    ov = {}
    for kv in a.set:
        k, v = kv.split('=', 1)
        try:
            ov[k] = json.loads(v)
        except json.JSONDecodeError:
            ov[k] = v
    if a.rounds:
        ov['R'] = a.rounds
    res = run(a.dataset, a.attack, a.method, a.seed, **ov)
    print('\nfinal metrics:', json.dumps(res['metrics']))
    s = res['stats']
    print('expelled malicious:', s['expelled_malicious'], ' expelled honest:', s['expelled_honest'])
    for rnd, j, why in s['rejections']:
        print(f'  round {rnd}: institution {j} rejected ({why})')
    print('disclosed fraction:', s['disclosed_fraction'], ' repeated contents seen:', s['repeated_contents'], f' time {s["seconds"]} s')
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1, default=str)


if __name__ == '__main__':
    main()
