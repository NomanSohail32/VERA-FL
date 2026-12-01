"""Tables and figures for the revised manuscript (from r2_*.jsonl and s2_*.json)."""
import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
OUT = os.environ.get('VERA_FIG', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'outputs')) + os.sep
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e4e3df', 'grid.linewidth': 0.6, 'lines.linewidth': 1.6, 'legend.frameon': False})
NAME = {'fedavg': 'FedAvg', 'normbound': 'NormBd', 'normclip': 'NormClip', 'krum': 'Krum', 'mkrum': 'M-Krum', 'median': 'Median',
        'trim': 'TrMean', 'rfa': 'RFA', 'bucket': 'Bucket', 'flame': 'FLAME', 'fltrust': 'FLTrust$^\\dagger$', 'drop': 'D\\&D',
        'pol': 'PoL', 'vera': '\\textbf{VERA}', 'vera_s1': 'S1 only', 'vera_noclin': 'No clin.', 'vera_norep': 'No rep.', 'vera_p1': 'P1'}
MAIN = ['fedavg', 'normbound', 'mkrum', 'median', 'rfa', 'bucket', 'flame', 'fltrust', 'drop', 'pol', 'vera']
ATK = ['none', 'lf', 'sf', 'minmax', 'lie', 'bd']; AN = {'none': 'No attack', 'lf': 'LF', 'sf': 'SF', 'minmax': 'Min-Max', 'lie': 'LIE', 'bd': 'Backdoor'}
DS = [('pneumo', 'PneumoniaMNIST (CNN)', 'Minority-class recall'), ('thyroid', 'Thyroid (MLP)', 'Rare-class recall'), ('heart', 'Fed-Heart-Disease (MLP, natural split)', 'Outlier-site (Zurich) accuracy')]
facts = {}

def load(ds):
    if not os.path.exists(f'r2_{ds}.jsonl'): return pd.DataFrame(columns=['dataset','method','attack','seed','attack_mode','bacc','rare_rec'])
    fs = [f'r2_{ds}.jsonl'] + ([f'r2_{ds}_b.jsonl'] if os.path.exists(f'r2_{ds}_b.jsonl') else [])
    rows = []
    for f in fs:
        for l in open(f):
            try: rows.append(json.loads(l))
            except Exception: pass
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=['dataset', 'method', 'attack', 'seed', 'attack_mode'])
    return df

def adaptive(df):
    """For each (method, attack, seed) keep the attacker mode (unbounded / bounded) that minimises bacc, chosen per
    (method, attack) on the mean, so the attacker adapts to each defence."""
    keep = []
    for (m, a), g in df.groupby(['method', 'attack']):
        if g.attack_mode.nunique() > 1:
            worst = g.groupby('attack_mode').bacc.mean().idxmin(); g = g[g.attack_mode == worst]
        keep.append(g)
    return pd.concat(keep)

def ci(x):
    x = np.asarray(x, float); n = len(x)
    return (x.mean(), stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)) if n > 1 else (x.mean(), 0.0)

def sig(a, b):
    """paired t-test p-value (two-sided) on seeds present in both"""
    j = a.join(b, how='inner', lsuffix='a', rsuffix='b')
    if len(j) < 3 or np.allclose(j.iloc[:, 0], j.iloc[:, 1]): return 1.0
    return stats.ttest_rel(j.iloc[:, 0], j.iloc[:, 1]).pvalue

def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj

def main_table():
    rows = []; sigsum = {}
    for ds, dsn, rn in DS:
        df = load(ds)
        if df.empty: continue
        df = adaptive(df); seeds = sorted(df.seed.unique())
        mets = [m for m in MAIN if m in df.method.unique()]
        for met, mn in [('bacc', 'Balanced accuracy'), ('rare_rec', rn)] + ([('asr', 'Backdoor ASR (lower is better)')] if 'asr' in df else []):
            atks = ['bd'] if met == 'asr' else ATK
            rows.append(f'\\midrule\n\\multicolumn{{{len(MAIN)+1}}}{{@{{}}l}}{{\\emph{{{dsn} -- {mn}}} ({len(seeds)} seeds)}}\\\\')
            for a in atks:
                g = df[(df.attack == a)]
                if g.empty: continue
                cells, mus = [], {}
                for m in MAIN:
                    x = g[g.method == m].set_index('seed')[met].dropna()
                    if len(x) == 0: cells.append('--'); continue
                    mu, h = ci(x); mus[m] = mu; cells.append((mu, h, m))
                best = (min if met == 'asr' else max)(mus.values())
                out = []
                vx = g[g.method == 'vera'].set_index('seed')[[met]]
                ps = {m: sig(vx, g[g.method == m].set_index('seed')[[met]]) for m in mus if m != 'vera'}
                adj = dict(zip(ps.keys(), holm(np.array(list(ps.values()))))) if ps else {}
                for c in cells:
                    if c == '--': out.append('--'); continue
                    mu, h, m = c; s_ = f'{mu:.2f}'
                    if abs(mu - best) < 5e-3: s_ = f'\\textbf{{{s_}}}'
                    mark = ''
                    if m != 'vera' and adj.get(m, 1) < 0.05:
                        vbetter = (mus['vera'] < mu) if met == 'asr' else (mus['vera'] > mu)
                        mark = '$^{\\ast}$' if vbetter else '$^{\\circ}$'
                        sigsum.setdefault((ds, met), {'better': 0, 'worse': 0, 'ns': 0})['better' if vbetter else 'worse'] += 1
                    elif m != 'vera': sigsum.setdefault((ds, met), {'better': 0, 'worse': 0, 'ns': 0})['ns'] += 1
                    out.append(f'{s_}{mark}{{\\tiny$\\pm${h:.2f}}}')
                rows.append(AN[a] + ' & ' + ' & '.join(out) + '\\\\')
                facts[f'{ds}|{met}|{a}'] = {m: round(float(v), 3) for m, v in mus.items()}
    tab = ('\\begin{table*}[t]\n\\centering\n\\caption{Final-model metrics (mean and 95\\% confidence half-width over seeds). For each defence, model-poisoning attackers use the stronger of the unbounded crafted update and the clipped-step (bounded) update. Bold: best in row. $^\\ast$/$^\\circ$: VERA-FL significantly better/worse than that defence (paired $t$-test over seeds, Holm-corrected, $p<0.05$). $^\\dagger$FLTrust uses a 100-record clean server dataset.}\n'
           '\\label{tab:main}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.0pt}\n\\begin{tabular}{@{}l' + 'c' * len(MAIN) + '@{}}\n\\toprule\nSetting & ' + ' & '.join(NAME[m] for m in MAIN) + '\\\\\n' + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
    open(OUT + 'tab_main.tex', 'w').write(tab)
    facts['sigsum'] = {f'{k[0]}|{k[1]}': v for k, v in sigsum.items()}

def ablation_table():
    rows = []
    for ds, dsn, rn in DS[1:]:
        df = load(ds)
        if df.empty: continue
        df = df[df.attack_mode == 'unbounded']
        ms = ['vera', 'vera_s1', 'vera_noclin', 'vera_norep', 'normbound', 'drop']
        sub = df[df.method.isin(ms) & df.seed.isin(range(5))]
        for a in ATK:
            g = sub[sub.attack == a]; cells = []
            for m in ms:
                x = g[g.method == m]
                if x.empty: cells.append('--'); continue
                c = f'{x.bacc.mean():.2f}/{x.rare_rec.mean():.2f}'
                if a == 'bd': c += f'/{x.asr.mean():.2f}'
                cells.append(c)
            rows.append(f'{dsn.split(" (")[0] if a == "none" else ""} & {AN[a]} & ' + ' & '.join(cells) + '\\\\')
            facts[f'abl|{ds}|{a}'] = {m: dict(bacc=round(float(g[g.method == m].bacc.mean()), 3), rare=round(float(g[g.method == m].rare_rec.mean()), 3),
                                              asr=round(float(g[g.method == m].asr.mean()), 3) if a == 'bd' else None) for m in ms if not g[g.method == m].empty}
        rows.append('\\midrule')
    tab = ('\\begin{table*}[t]\n\\centering\n\\caption{Ablation (five seeds): balanced accuracy / rare-class (thyroid) or outlier-site (heart) metric, and backdoor ASR. S1 only: Stage~1 certificate without replay or clinical test (the attacker fabricates every step). No clin.: Stage~1 and replay without the clinical test. No rep.: Stage~2 at every selection, without reputation. NormBd: FedAvg with norm bounding at $S_j\\eta G$.}\n\\label{tab:ablation}\n\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n'
           '\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\nData & Attack & VERA-FL & S1 only & No clin. & No rep. & NormBd & D\\&D\\\\\n\\midrule\n' + '\n'.join(rows[:-1]) + '\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
    open(OUT + 'tab_ablation.tex', 'w').write(tab)

def audit_table():
    rows = []
    for ds, dsn, rn in DS:
        df = load(ds)
        if df.empty: continue
        df = df[df.attack_mode == 'unbounded']
        for a in ATK:
            v = df[(df.method == 'vera') & (df.attack == a)]; d = df[(df.method == 'drop') & (df.attack == a)]
            if v.empty: continue
            nm = {'pneumo': 2, 'thyroid': 2, 'heart': 1}[ds]
            R = {'pneumo': 30, 'thyroid': 40, 'heart': 40}[ds]
            mal = f"{v.mal_in.sum() / max(1, v.mal_total.sum()):.2f} & {v.expelled_mal.mean() / nm:.2f}" if a != 'none' else '-- & --'
            dm = f"{d.mal_in.sum() / max(1, d.mal_total.sum()):.2f}" if a != 'none' and not d.empty else '--'
            rows.append(f"{dsn.split(' (')[0] if a == 'none' else ''} & {AN[a]} & {d.spec_excl.mean():.1f} & {v.spec_flag.mean():.1f} & {v.spec_excl.mean():.1f} & {v.spec_clip.mean():.1f} & {dm} & {mal} & {v.s2.mean():.1f} & {int(v.expelled_honest.sum())}\\\\")
            facts[f'audit|{ds}|{a}'] = dict(dd_excl=round(float(d.spec_excl.mean()), 2), v_flag=round(float(v.spec_flag.mean()), 2), v_excl=round(float(v.spec_excl.mean()), 2), v_clip=round(float(v.spec_clip.mean()), 2),
                                            dd_mal=round(float(d.mal_in.sum() / max(1, d.mal_total.sum())), 3) if not d.empty else None,
                                            v_mal=round(float(v.mal_in.sum() / max(1, v.mal_total.sum())), 3), v_exp=round(float(v.expelled_mal.mean() / nm), 3), s2=round(float(v.s2.mean()), 2), hon=int(v.expelled_honest.sum()))
        rows.append('\\midrule')
    tab = ('\\begin{table*}[t]\n\\centering\n\\caption{Audit statistics (mean over seeds; 30 rounds for PneumoniaMNIST, 40 otherwise). Specialist/outlier site: rounds excluded by Detect\\&Drop, flagged, excluded, and scaled by VERA-FL. Fraction of malicious updates aggregated by D\\&D and VERA-FL, fraction of attackers expelled, Stage-2 audits per run, and honest institutions expelled (total over all runs).}\n\\label{tab:audit}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n'
           '\\begin{tabular}{@{}llccccccccc@{}}\n\\toprule\n& & \\multicolumn{4}{c}{Specialist / outlier site} & \\multicolumn{2}{c}{Mal.\\ aggregated} & & & \\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\n'
           'Data & Attack & D\\&D excl. & flagged & excl. & scaled & D\\&D & VERA & Expelled & Stage 2 & Honest exp.\\\\\n\\midrule\n' + '\n'.join(rows[:-1]) + '\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n')
    open(OUT + 'tab_audit.tex', 'w').write(tab)

if __name__ == '__main__':
    main_table(); ablation_table(); audit_table()
    json.dump(facts, open('facts2.json', 'w'), indent=1, default=float)
    print('ok', len(facts))
