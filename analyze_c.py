"""Aggregate CROSSBLOOM results into numbers_c.json (means, confidence intervals and tests)."""
import pickle, json, os, numpy as np, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, rankdata

R = lambda f: pickle.load(open(f'results/{f}.pkl', 'rb'))
CROPS = ['apple', 'pear', 'cherry', 'almond', 'peach', 'kiwifruit']
N = {}


def holm(ps):
    ps = np.asarray(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def rbc(d):
    d = np.asarray(d); d = d[d != 0]
    if len(d) == 0: return 0.0
    r = rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot(x, n=2000, seed=0):
    x = np.asarray(x); rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x))).mean(1); return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


# ---------------------------------------------------------------- E1
E1 = pd.DataFrame(R('e1')); d = E1[E1.backbone == 'dino']
N['e1'] = {}
for (m, B), g in d.groupby(['method', 'B']):
    pp = g.groupby(['source', 'target'])[['f1', 'vc', 'ece', 'nll', 'acc', 'waste', 'miss', 'regret', 'mean_evpi', 'pollen', 'dose_err']].mean()
    N['e1'][f'{m}|{B}'] = {k: float(pp[k].mean()) for k in pp.columns}
    N['e1'][f'{m}|{B}']['vc_ci'] = boot(pp['vc']); N['e1'][f'{m}|{B}']['f1_ci'] = boot(pp['f1'])
# tests: CROSSBLOOM vs baselines per budget (paired over 30 source-target pairs, seeds averaged)
tests = []
for B in [0, 80, 320]:
    base = d[(d.method == 'crossbloom') & (d.B == B)].groupby(['source', 'target'])[['vc', 'f1']].mean()
    for m in ['lr_joint', 'coral_lr', 'proto_full', 'lr_target', 'cb_proto']:
        g = d[(d.method == m) & (d.B == B)]
        if not len(g): continue
        o = g.groupby(['source', 'target'])[['vc', 'f1']].mean().loc[base.index]
        for k in ['vc', 'f1']:
            dd = base[k].values - o[k].values
            p = wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
            tests.append(dict(B=B, other=m, metric=k, diff=float(dd.mean()), p=float(p), rbc=rbc(dd), wins=int((dd > 0).sum()), n=len(dd)))
adj = holm([t['p'] for t in tests])
for t, a in zip(tests, adj): t['p_holm'] = a
N['tests_e1'] = tests
# backbone ablation
N['backbone'] = {f'{bb}|{m}|{B}': {k: float(v) for k, v in g[['f1', 'vc', 'ece']].mean().items()}
                 for (bb, m, B), g in E1.groupby(['backbone', 'method', 'B'])}
# per-target zero-label
z = d[(d.method == 'crossbloom') & (d.B == 0)]
N['per_target0'] = {c: {k: float(v) for k, v in g[['f1', 'vc']].mean().items()} for c, g in z.groupby('target')}
N['per_source0'] = {c: {k: float(v) for k, v in g[['f1', 'vc']].mean().items()} for c, g in z.groupby('source')}
# per-class F1 is not stored; confusion summary via waste/miss only

# ---------------------------------------------------------------- E2 label equivalence
E2 = R('e2'); LRB = [20, 40, 80, 160, 320, 640, 1000]
eq = {}
for r in E2:
    lr = np.array([np.mean([x['f1'] for x in r['lr'][B]]) for B in LRB])
    lrv = np.array([np.mean([x['vc'] for x in r['lr'][B]]) for B in LRB])
    for m in range(1, 6):
        for name in ['cb_proto', 'lr_joint', 'proto_full']:
            f = np.mean([x['f1'] for x in r['transfer'][(m, name)]]); v = np.mean([x['vc'] for x in r['transfer'][(m, name)]])
            def equiv(curve, val):
                if val <= curve[0]: return float(LRB[0])
                if val > curve[-1]: return float('inf')
                i = int(np.argmax(curve >= val)); x0, x1 = np.log(LRB[i - 1]), np.log(LRB[i]); y0, y1 = curve[i - 1], curve[i]
                return float(np.exp(x0 + (val - y0) / (y1 - y0) * (x1 - x0)))
            eq.setdefault(f'{name}|{m}', []).append(dict(target=r['target'], f1=float(f), vc=float(v), B_f1=equiv(lr, f), B_vc=equiv(lrv, v)))
    eq.setdefault('lr_curve', []).append(dict(target=r['target'], f1=lr.tolist(), vc=lrv.tolist()))
N['equiv'] = eq
N['equiv_summary'] = {}
for k, v in eq.items():
    if k == 'lr_curve': continue
    bf = [x['B_f1'] for x in v]; bv = [x['B_vc'] for x in v]
    N['equiv_summary'][k] = dict(f1=float(np.mean([x['f1'] for x in v])), vc=float(np.mean([x['vc'] for x in v])),
                                 B_f1_med=float(np.median(bf)), B_vc_med=float(np.median(bv)), n_inf_vc=int(np.sum(np.isinf(bv))), n_inf_f1=int(np.sum(np.isinf(bf))))
N['lr_curve_mean'] = dict(B=LRB, f1=np.mean([x['f1'] for x in eq['lr_curve']], 0).tolist(), vc=np.mean([x['vc'] for x in eq['lr_curve']], 0).tolist())

# ---------------------------------------------------------------- E3 active labelling
if os.path.exists('results/e3.pkl'):
    E3 = R('e3'); strats = sorted(set(r['strategy'] for r in E3))
    key = lambda r: (r['source'], r['target'], r['seed'])
    au = {st: {key(r): np.mean([x['vc'] for x in r['curve']]) for r in E3 if r['strategy'] == st} for st in strats}
    auf = {st: {key(r): np.mean([x['f1'] for x in r['curve']]) for r in E3 if r['strategy'] == st} for st in strats}
    keys = sorted(au['random'].keys())
    N['al'] = {}
    for st in strats:
        cur = np.array([[x['vc'] for x in r['curve']] for r in E3 if r['strategy'] == st])
        curf = np.array([[x['f1'] for x in r['curve']] for r in E3 if r['strategy'] == st])
        a = np.array([au[st][k] for k in keys]); b = np.array([au['random'][k] for k in keys])
        dd = a - b
        N['al'][st] = dict(aulc_vc=float(a.mean()), aulc_f1=float(np.mean([auf[st][k] for k in keys])), gain=float(dd.mean()), gain_ci=boot(dd),
                           p=float(wilcoxon(dd).pvalue) if st != 'random' else 1.0, rbc=rbc(dd), wins=int((dd > 0).sum()), n=len(dd),
                           vc_at={int(B): float(v) for B, v in zip([x['B'] for x in E3[0]['curve']], cur.mean(0))},
                           f1_at={int(B): float(v) for B, v in zip([x['B'] for x in E3[0]['curve']], curf.mean(0))},
                           t_acq=float(np.mean([r['t_acq'] for r in E3 if r['strategy'] == st])),
                           label_mix=np.mean([np.array(r['labels']) / max(sum(r['labels']), 1) for r in E3 if r['strategy'] == st], 0).tolist())
    nonr = [s for s in strats if s != 'random']
    adj = holm([N['al'][s]['p'] for s in nonr])
    for s, a in zip(nonr, adj): N['al'][s]['p_holm'] = a
    M = np.array([[au[s][k] for s in strats] for k in keys])
    N['al_friedman'] = dict(stat=float(friedmanchisquare(*M.T).statistic), p=float(friedmanchisquare(*M.T).pvalue),
                            ranks={s: float(r) for s, r in zip(strats, np.mean([rankdata(-row) for row in M], 0))})
    # DF-AL against the best non-decision baseline
    others = [s for s in strats if s not in ('dfal', 'dfal_nodens', 'evpi', 'random')]
    best = max(others, key=lambda s: N['al'][s]['aulc_vc'])
    dd = np.array([au['dfal'][k] - au[best][k] for k in keys])
    N['al_vs_best'] = dict(best=best, diff=float(dd.mean()), p=float(wilcoxon(dd).pvalue), rbc=rbc(dd), wins=int((dd > 0).sum()))
    # early budget (first 80 labels)
    early = {st: {key(r): np.mean([x['vc'] for x in r['curve'] if x['B'] <= 80]) for r in E3 if r['strategy'] == st} for st in strats}
    N['al_early'] = {st: float(np.mean([early[st][k] - early['random'][k] for k in keys])) for st in strats}
    dd = np.array([early['dfal'][k] - early['random'][k] for k in keys]); N['al_early_test'] = dict(p=float(wilcoxon(dd).pvalue), rbc=rbc(dd))

# ---------------------------------------------------------------- E4, E5, zero-shot, timing, hp
E4 = pd.DataFrame(R('e4'))
N['policy'] = {int(B): {k: float(v) for k, v in g.mean(numeric_only=True).items()} for B, g in E4.groupby('B')}
g = E4[E4.B == 0]; dd = g.bayes - g.donor_source
N['policy_test'] = dict(diff=float(dd.mean()), p=float(wilcoxon(dd).pvalue), wins=int((dd > 0).sum()))
dd = g.bayes - g.oracle_stage_donor; N['policy_test2'] = dict(diff=float(dd.mean()), p=float(wilcoxon(dd).pvalue), wins=int((dd > 0).sum()))
E5 = pd.DataFrame(R('e5'))
N['shift'] = {f'{B}|{sh}|{m}|{int(rc)}': {k: float(v) for k, v in gg[['f1', 'vc', 'ece']].mean().items()}
              for (B, sh, m, rc), gg in E5.groupby(['B', 'shift', 'method', 'recentre'])}
N['zeroshot'] = {c: {k: (float(v) if not isinstance(v, list) else v) for k, v in x.items()} for c, x in R('zeroshot').items()}
N['zeroshot_mean'] = {k: float(np.mean([N['zeroshot'][c][k] for c in CROPS])) for k in ['f1', 'vc', 'acc', 'ece']}
if os.path.exists('results/timing.pkl'): N['timing'] = R('timing')
N['hp'] = R('hp')['HP']
json.dump(N, open('numbers_c.json', 'w'), indent=1, default=float)
print('ok')

if os.path.exists('results/diag_al.pkl'):
    dg = pd.DataFrame(R('diag_al'))
    N['diag'] = {st: {k: float(v) for k, v in g[['bd', 'near', 'ece', 'vc']].mean().items()} for st, g in dg.groupby('st')}
    N['al_ece80'] = {st: float(np.mean([[x['ece'] for x in r['curve'] if x['B'] == 80][0] for r in R('e3') if r['strategy'] == st])) for st in N['al']}
    json.dump(N, open('numbers_c.json', 'w'), indent=1, default=float)
    print(N['al_ece80'])
