"""CROSSBLOOM: cross-crop transfer of flower-stage recognition and pollination dose policy
with foundation-model prototypes and decision-focused active labelling.

All recognition models operate on frozen foundation-model embeddings (DINOv2-S/14, CLIP ViT-B/32).
"""
import numpy as np, pickle
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans

CROPS = ['apple', 'pear', 'cherry', 'almond', 'peach', 'kiwifruit']
K = 5
STAGES = ['bud', 'balloon', 'open', 'ageing', 'petal fall']
DOSES = np.array([0.0, 0.5, 1.0, 2.0, 4.0])

# Stylised agronomic parameters: stage receptivity r_c(s), value of a set fruit v_c,
# pollen saturation scale delta_c and pollen cost per dose unit c_c.
AGRO = {
    'apple':     dict(r=[0, 0.25, 1.0, 0.45, 0], v=1.0, delta=0.7, cost=0.12),
    'pear':      dict(r=[0, 0.55, 1.0, 0.25, 0], v=1.0, delta=0.8, cost=0.12),
    'cherry':    dict(r=[0, 0.20, 1.0, 0.35, 0], v=0.8, delta=0.5, cost=0.15),
    'almond':    dict(r=[0, 0.30, 1.0, 0.50, 0], v=1.2, delta=0.6, cost=0.10),
    'peach':     dict(r=[0, 0.25, 1.0, 0.45, 0], v=0.9, delta=0.7, cost=0.12),
    'kiwifruit': dict(r=[0, 0.10, 1.0, 0.60, 0], v=2.0, delta=1.6, cost=0.25),
}


def utility(crop):
    """U[a, s]: fruit-set value gained minus pollen cost for dose DOSES[a] on a flower in stage s."""
    p = AGRO[crop]; r = np.array(p['r'])
    gain = p['v'] * r[None, :] * (1 - np.exp(-DOSES[:, None] / p['delta']))
    return gain - p['cost'] * DOSES[:, None]


# ----------------------------------------------------------------------------- features

def load(tag='main'):
    return pickle.load(open(f'feats_{tag}.pkl', 'rb'))


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def rep(F, backbone='dino'):
    if backbone == 'dino':
        return np.concatenate([l2n(F['dino_cls']), l2n(F['dino_mean'])], 1)
    if backbone == 'dino_cls':
        return l2n(F['dino_cls'])
    if backbone == 'clip':
        return l2n(F['clip'])
    raise ValueError(backbone)


def centre(Z, mu):
    """Domain centring followed by re-normalisation (one mean per crop)."""
    return l2n(Z - mu)


# ----------------------------------------------------------------------------- prototype model

def stage_subspace(Zs, ys, alpha=0.5, r=K - 1):
    """Regularised discriminant subspace of the source crops: whitening by the shrunk within-stage
    covariance followed by the leading eigenvectors of the whitened between-stage scatter."""
    ms = np.stack([Zs[ys == k].mean(0) for k in range(K)]); gm = Zs.mean(0)
    Xc = np.vstack([Zs[ys == k] - ms[k] for k in range(K)])
    Sw = np.cov(Xc, rowvar=False); Sw = (1 - alpha) * Sw + alpha * np.trace(Sw) / Sw.shape[0] * np.eye(Sw.shape[0])
    nk = np.bincount(ys, minlength=K).astype(float)
    Sb = ((ms - gm).T * nk) @ (ms - gm) / nk.sum()
    w, V = np.linalg.eigh(Sw); Wh = V @ np.diag(w ** -0.5) @ V.T
    e, E = np.linalg.eigh(Wh @ Sb @ Wh)
    return Wh @ E[:, ::-1][:, :r]


class BayesProto:
    """Bayesian stage prototypes in the source discriminant subspace.

    Target class mean mu_k ~ N(m_k + delta, t2 I) around the source prototype shifted by a
    stage-shared domain offset delta; features x ~ N(mu_k, I). The predictive density of class k is
    N(x; mhat_k, (1 + 1/(1/t2 + n_k)) I), tempered by T.
    """

    def __init__(self, ms, t2=0.5, T=2.0, lamd=5.0, prior=None):
        self.ms = ms; self.t2 = t2; self.T = T; self.lamd = lamd
        self.logpi = np.log(prior) if prior is not None else np.zeros(K)

    def fit(self, XL, yL, Xpool=None):
        self.XL, self.yL = XL, yL
        d = self.ms.shape[1]
        self.delta = (XL - self.ms[yL]).sum(0) / (len(yL) + self.lamd) if len(yL) else np.zeros(d)
        self.S = np.stack([XL[yL == k].sum(0) if (yL == k).any() else np.zeros(d) for k in range(K)])
        self.n = np.bincount(yL, minlength=K).astype(float) if len(yL) else np.zeros(K)
        self._params()
        return self

    def _params(self, S=None, n=None, delta=None):
        S = self.S if S is None else S; n = self.n if n is None else n; delta = self.delta if delta is None else delta
        prec = 1 / self.t2 + n
        m = ((self.ms + delta) / self.t2 + S) / prec[:, None]
        v = 1 + 1 / prec
        if S is self.S: self.m, self.v = m, v
        return m, v

    def _post(self, X, m, v):
        d = X.shape[1]
        ll = -((X[:, None, :] - m[None]) ** 2).sum(-1) / (2 * v[None]) - d / 2 * np.log(v[None]) + self.logpi
        a = ll / self.T; a -= a.max(1, keepdims=True); e = np.exp(a)
        return e / e.sum(1, keepdims=True)

    def predict_proba(self, X):
        return self._post(X, self.m, self.v)

    def lookahead(self, X, xj, k):
        """Posterior over X if item xj were labelled k (delta held fixed)."""
        S = self.S.copy(); n = self.n.copy(); S[k] += xj; n[k] += 1
        prec = 1 / self.t2 + n
        m = ((self.ms + self.delta) / self.t2 + S) / prec[:, None]; v = 1 + 1 / prec
        return self._post(X, m, v)


class CrossBloom:
    """Bayesian stage prototypes in the source discriminant subspace, fused with a target linear
    probe by a log-linear pool whose weight grows with the number of target labels."""

    def __init__(self, Zs, ys, t2=0.5, T=2.0, kappa=50.0, C=1.0, probe=True, lamd=1e9, alpha=0.5, subspace=True):
        self.A = stage_subspace(Zs, ys, alpha) if subspace else np.eye(Zs.shape[1])
        Xs = Zs @ self.A
        self.ms = np.stack([Xs[ys == k].mean(0) for k in range(K)])
        self.proto = BayesProto(self.ms, t2, T if subspace else T * Zs.shape[1] / (K - 1), lamd)
        self.kappa, self.C, self.use_probe = kappa, C, probe
        self._cache = {}

    def fit(self, ZL, yL, Zpool=None):
        self.proto.fit(ZL @ self.A, yL)
        self.B = len(yL)
        self.w = self.B / (self.B + self.kappa) if (self.use_probe and len(np.unique(yL)) >= 2) else 0.0
        self.lr = LinearProbe(None, C=self.C).fit(ZL, yL) if self.w > 0 else None
        self._cache = {}
        self.S, self.n = self.proto.S, self.proto.n
        return self

    def _probe(self, Z):
        key = (id(Z), len(Z), float(Z[0, 0]), float(Z[-1, -1]))
        if key not in self._cache:
            self._cache[key] = self.lr.predict_proba(Z) if self.lr is not None else None
        return self._cache[key]

    def _blend(self, P0, P1):
        if P1 is None or self.w == 0: return P0
        P = np.exp((1 - self.w) * np.log(P0 + 1e-9) + self.w * np.log(P1 + 1e-9))
        return P / P.sum(1, keepdims=True)

    def predict_proba(self, Z):
        return self._blend(self.proto.predict_proba(Z @ self.A), self._probe(Z))

    def lookahead(self, Z, zj, k):
        """Posterior over Z if zj were labelled k; the probe is held fixed (one-step approximation)."""
        return self._blend(self.proto.lookahead(Z @ self.A, zj @ self.A, k), self._probe(Z))

    def add_fantasy(self, zj, k):
        self.proto.S[k] += zj @ self.A; self.proto.n[k] += 1; self.proto._params()


def badge(model, Zpool, cand, P, b, rng):
    """BADGE: k-means++ seeding on gradient embeddings (p - onehot(argmax p)) x z of the probe."""
    g = (P[cand] - np.eye(K)[P[cand].argmax(1)])[:, :, None] * Zpool[cand][:, None, :]
    g = g.reshape(len(cand), -1)
    sel = [int(np.argmax((g ** 2).sum(1)))]
    d2 = ((g - g[sel[0]]) ** 2).sum(1)
    while len(sel) < b:
        p = d2 / d2.sum() if d2.sum() > 0 else None
        j = int(rng.choice(len(cand), p=p)); sel.append(j); d2 = np.minimum(d2, ((g - g[j]) ** 2).sum(1))
    return cand[np.array(sel)]


def src_prototypes(Zs, ys):
    return l2n(np.stack([Zs[ys == k].mean(0) for k in range(K)]))


class LinearProbe:
    def __init__(self, src=None, w_src=0.2, C=1.0):
        self.src = src; self.w_src = w_src; self.C = C

    def fit(self, ZL, yL, Zpool=None):
        if self.src is not None:
            Zs, ys = self.src
            X = np.vstack([Zs, ZL]) if len(ZL) else Zs; y = np.concatenate([ys, yL]) if len(ZL) else ys
            w = np.concatenate([np.full(len(ys), self.w_src), np.ones(len(yL))])
        else:
            X, y, w = ZL, yL, np.ones(len(yL))
        self.classes = np.unique(y)
        if len(self.classes) < 2:
            self.const = self.classes[0]; self.clf = None; return self
        self.clf = LogisticRegression(C=self.C, max_iter=2000).fit(X, y, sample_weight=w)
        return self

    def predict_proba(self, Z):
        P = np.full((len(Z), K), 1e-6)
        if self.clf is None:
            P[:, self.const] = 1.0
        else:
            P[:, self.clf.classes_] = self.clf.predict_proba(Z)
        return P / P.sum(1, keepdims=True)


def coral(Zs, Zt, eps=1.0):
    """Correlation alignment of source features to target second-order statistics."""
    Cs = np.cov(Zs, rowvar=False) + eps * np.eye(Zs.shape[1]) * 1e-2
    Ct = np.cov(Zt, rowvar=False) + eps * np.eye(Zt.shape[1]) * 1e-2
    ws, Vs = np.linalg.eigh(Cs); wt, Vt = np.linalg.eigh(Ct)
    A = Vs @ np.diag(ws ** -0.5) @ Vs.T @ Vt @ np.diag(wt ** 0.5) @ Vt.T
    return l2n((Zs - Zs.mean(0)) @ A + Zt.mean(0))


# ----------------------------------------------------------------------------- decisions and metrics

def bayes_actions(P, U):
    return np.argmax(P @ U.T, axis=1)


def value_captured(P, y, U):
    a = bayes_actions(P, U)
    got = U[a, y].sum(); best = U.max(0)[y].sum()
    return got / best


def decision_stats(P, y, U):
    a = bayes_actions(P, U)
    d = DOSES[a]
    oracle = U.argmax(0)[y]
    return dict(vc=U[a, y].sum() / U.max(0)[y].sum(),
                regret=float(np.mean(U.max(0)[y] - U[a, y])),
                waste=float(np.mean(d[(y == 0) | (y == 4)] > 0)),
                miss=float(np.mean(d[y == 2] == 0)),
                dose_err=float(np.mean(np.abs(d - DOSES[oracle]))),
                pollen=float(d.mean()))


def ece(P, y, bins=15):
    c = P.max(1); pred = P.argmax(1); acc = pred == y
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (c > lo) & (c <= hi)
        if m.any(): e += m.mean() * abs(acc[m].mean() - c[m].mean())
    return e


def macro_f1(y, pred):
    f = []
    for k in range(K):
        tp = np.sum((pred == k) & (y == k)); fp = np.sum((pred == k) & (y != k)); fn = np.sum((pred != k) & (y == k))
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def evaluate(P, y, U):
    pred = P.argmax(1)
    out = dict(acc=float(np.mean(pred == y)), f1=macro_f1(y, pred), ece=float(ece(P, y)),
               nll=float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-9))))
    out.update(decision_stats(P, y, U))
    return out


# ----------------------------------------------------------------------------- acquisition

def evpi(P, U):
    """Expected value of perfect stage information for each item under its posterior."""
    EU = P @ U.T                         # (n, A) expected utility of each action
    return (P * U.max(0)[None, :]).sum(1) - EU.max(1)


def acquire(strategy, model, Zpool, labelled, P, U, rng, b, extra=None):
    """Return b pool indices to label next."""
    cand = np.setdiff1d(np.arange(len(Zpool)), labelled)
    if strategy == 'random':
        return rng.choice(cand, b, replace=False)
    if strategy == 'entropy':
        s = -(P[cand] * np.log(P[cand] + 1e-12)).sum(1)
        return cand[np.argsort(-s)[:b]]
    if strategy == 'margin':
        q = np.sort(P[cand], 1)
        return cand[np.argsort(q[:, -1] - q[:, -2])[:b]]
    if strategy == 'coreset':
        sel = []
        dist = lambda A, B_: ((A[:, None, :] - B_[None]) ** 2).sum(-1)
        if len(labelled):
            md = dist(Zpool[cand], Zpool[labelled]).min(1)
        else:
            first = rng.integers(len(cand)); sel.append(cand[first]); md = dist(Zpool[cand], Zpool[cand[first]][None])[:, 0]
        while len(sel) < b:
            j = int(np.argmax(md)); sel.append(cand[j]); md = np.minimum(md, dist(Zpool[cand], Zpool[cand[j]][None])[:, 0])
        return np.array(sel[:b])
    if strategy == 'kmeans':
        # cold-start typical-sample selection: one per k-means cluster, nearest to its centroid (non-adaptive)
        n_lab = len(labelled); km = extra['kmeans'][n_lab + b] if extra and (n_lab + b) in extra.get('kmeans', {}) else None
        if km is None:
            km = KMeans(n_lab + b, n_init=3, random_state=int(rng.integers(1e6))).fit(Zpool)
        d = ((Zpool[cand][:, None, :] - km.cluster_centers_[None]) ** 2).sum(-1)
        covered = set(km.labels_[labelled]) if len(labelled) else set()
        sel = []
        for c in np.argsort(-np.bincount(km.labels_, minlength=n_lab + b)):
            if c in covered: continue
            j = cand[int(np.argmin(d[:, c]))]
            if j not in sel: sel.append(j)
            if len(sel) == b: break
        while len(sel) < b:
            j = rng.choice(cand)
            if j not in sel: sel.append(j)
        return np.array(sel)
    if strategy == 'badge':
        return badge(model, Zpool, cand, P, b, rng)
    if strategy == 'evpi':
        s = evpi(P[cand], U)
        return cand[np.argsort(-s)[:b]]
    if strategy in ('dfal', 'dfal_nodens'):
        return dfal(model, Zpool, cand, P, U, b, dens=(strategy == 'dfal'))
    raise ValueError(strategy)


def dfal(model, Zpool, cand, P, U, b, dens=True, M=30):
    """Decision-focused acquisition: greedy batch of items whose label most reduces the expected
    decision regret (EVPI) summed over the unlabelled pool, by one-step lookahead on the prototypes."""
    import copy
    mdl = copy.copy(model); mdl.proto = copy.copy(model.proto)
    mdl.proto.S = model.proto.S.copy(); mdl.proto.n = model.proto.n.copy(); mdl.proto._params()
    X = Zpool @ model.A
    sel = []; Pcur = P.copy()
    for _ in range(b):
        pool_risk = evpi(Pcur, U); base = pool_risk.sum()
        if dens:
            d2 = ((X[cand][:, None, :] - X[None]) ** 2).sum(-1)
            score0 = (np.exp(-d2 / 2.0) * pool_risk[None, :]).sum(1)
        else:
            score0 = pool_risk[cand].copy()
        score0[np.isin(cand, sel)] = -np.inf
        top = cand[np.argsort(-score0)[:M]]
        best, best_gain = None, -np.inf
        for j in top:
            g = 0.0
            for k in range(K):
                if Pcur[j, k] < 1e-3: continue
                r2 = evpi(mdl.lookahead(Zpool, Zpool[j], k), U); r2[j] = 0.0
                g += Pcur[j, k] * (base - r2.sum())
            if g > best_gain: best, best_gain = j, g
        sel.append(best)
        mdl.add_fantasy(Zpool[best], int(np.argmax(Pcur[best])))
        Pcur = mdl.predict_proba(Zpool)
    return np.array(sel)
