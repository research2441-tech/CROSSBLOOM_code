"""Per-stage and per-crop comparison of predicted EVPI with realised regret (B = 0 and B = 160)."""
import numpy as np, pickle
from exp_c import prepare, split, src, HPs, PAIRS, N_POOL
from crossbloom import *
D = prepare(); H = HPs(); rows = []
for B in [0, 160]:
    for (s, c) in PAIRS:
        Zs, ys = src(D, [s]); Zp, yp, Zt, yt = split(D, c); U = utility(c)
        L = np.random.default_rng(B).choice(N_POOL, B, replace=False)
        for name in ['crossbloom', 'lr_joint']:
            m = CrossBloom(Zs, ys, **H[c]) if name == 'crossbloom' else LinearProbe((Zs, ys), w_src=0.2)
            P = m.fit(Zp[L], yp[L]).predict_proba(Zt)
            ev = evpi(P, U); a = bayes_actions(P, U); reg = U.max(0)[yt] - U[a, yt]
            for k in range(K):
                mk = yt == k
                rows.append(dict(B=B, s=s, c=c, m=name, k=k, evpi=ev[mk].mean(), regret=reg[mk].mean(), n=int(mk.sum()), oracle=U.max(0)[yt].sum(), tot_evpi=ev.sum(), tot_reg=reg.sum()))
pickle.dump(rows, open('results/evpi.pkl', 'wb'))
import pandas as pd
d = pd.DataFrame(rows)
print(d.groupby(['B', 'm', 'k'])[['evpi', 'regret']].mean().round(4))
t = d.drop_duplicates(['B', 's', 'c', 'm']); t = t.assign(bnd=t.tot_evpi / t.oracle, gap=t.tot_reg / t.oracle)
print(t.groupby(['B', 'm'])[['bnd', 'gap']].mean().round(4))
