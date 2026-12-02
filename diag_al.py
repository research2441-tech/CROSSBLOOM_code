"""Diagnostic: how ambiguous (close to a stage boundary) are the images each rule selects?"""
import numpy as np, pickle
from multiprocessing import Pool
from exp_c import prepare, split, src, HPs, PAIRS, N_POOL
from crossbloom import *

def job(args):
    s, c, st = args
    D = prepare(); hp = HPs()[c]; U = utility(c)
    Zs, ys = src(D, [s]); Zp_all, yp_all, Zt, yt = split(D, c); t_all = D[c]['t'][:N_POOL]
    rng = np.random.default_rng(3); sub = rng.choice(N_POOL, 800, replace=False)
    Zp, yp, tp = Zp_all[sub], yp_all[sub], t_all[sub]
    L = np.array([], int)
    while len(L) < 80:
        m = CrossBloom(Zs, ys, **hp).fit(Zp[L], yp[L]); P = m.predict_proba(Zp)
        L = np.concatenate([L, acquire(st, m, Zp, L, P, U, rng, 20)])
    frac = tp[L] - np.floor(tp[L]); bd = np.minimum(frac, 1 - frac)
    m = CrossBloom(Zs, ys, **hp).fit(Zp[L], yp[L]); r = evaluate(m.predict_proba(Zt), yt, U)
    return dict(s=s, c=c, st=st, bd=float(bd.mean()), near=float(np.mean(bd < 0.1)), ece=r['ece'], vc=r['vc'])

if __name__ == '__main__':
    pairs = PAIRS[::3]
    with Pool(2) as p:
        res = p.map(job, [(s, c, st) for (s, c) in pairs for st in ['random', 'kmeans', 'entropy', 'evpi', 'dfal']])
    pickle.dump(res, open('results/diag_al.pkl', 'wb'))
    import pandas as pd; print(pd.DataFrame(res).groupby('st')[['bd', 'near', 'ece', 'vc']].mean().round(3))
