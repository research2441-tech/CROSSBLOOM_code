"""Row-normalised confusion matrices and per-stage F1 of CROSSBLOOM over the 30 single-source pairs."""
import numpy as np, pickle
from exp_c import prepare, split, src, HPs, PAIRS, N_POOL
from crossbloom import *
D = prepare(); H = HPs(); out = {}
for B in [0, 320]:
    C = np.zeros((K, K)); f1s = []
    for (s, c) in PAIRS:
        Zs, ys = src(D, [s]); Zp, yp, Zt, yt = split(D, c)
        L = np.random.default_rng(B).choice(N_POOL, B, replace=False)
        P = CrossBloom(Zs, ys, **H[c]).fit(Zp[L], yp[L]).predict_proba(Zt); pr = P.argmax(1)
        for a, b in zip(yt, pr): C[a, b] += 1
        f = []
        for k in range(K):
            tp = np.sum((pr == k) & (yt == k)); f.append(2 * tp / max(2 * tp + np.sum((pr == k) & (yt != k)) + np.sum((pr != k) & (yt == k)), 1))
        f1s.append(f)
    out[B] = dict(conf=(C / C.sum(1, keepdims=True)).tolist(), f1=np.mean(f1s, 0).tolist())
    print(B, np.round(out[B]['f1'], 3)); print(np.round(C / C.sum(1, keepdims=True), 3))
pickle.dump(out, open('results/conf.pkl', 'wb'))
