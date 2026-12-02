"""Experiments for CROSSBLOOM on frozen foundation-model features of the procedural flower-stage benchmark."""
import numpy as np, pickle, sys, time, itertools, os
from multiprocessing import Pool
from crossbloom import *

N_POOL = 1000
os.makedirs('results', exist_ok=True)
PAIRS = [(s, c) for s in CROPS for c in CROPS if s != c]


def prepare(backbone='dino', tag='main', centre_on=True):
    F = load(tag); m = F['meta']; Z = rep(F, backbone)
    D = {}
    for c in CROPS:
        idx = np.where(m['crop'] == c)[0]
        z = Z[idx]; mu = z[:N_POOL].mean(0) if (centre_on and tag == 'main') else (z.mean(0) if centre_on else np.zeros(z.shape[1]))
        D[c] = dict(Z=z, y=m['stage'][idx], t=m['t'][idx], mu=mu, Zc=centre(z, mu) if centre_on else z)
    return D


def split(D, c):
    d = D[c]
    return d['Zc'][:N_POOL], d['y'][:N_POOL], d['Zc'][N_POOL:], d['y'][N_POOL:]


def src(D, sources):
    return np.vstack([D[s]['Zc'] for s in sources]), np.concatenate([D[s]['y'] for s in sources])


HP_GRID = dict(t2=[0.25, 0.5, 1.0], T=[1.0, 2.0, 4.0], kappa=[25, 50, 100, 200])


def nll(P, y):
    return float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-9)))


def hp_select():
    """Nested selection: for each target crop, hyper-parameters minimising mean test NLL over
    development pairs that involve neither that crop as source nor as target."""
    D = prepare()
    scores = {}
    for (s, c) in PAIRS:
        Zs, ys = src(D, [s]); Zp, yp, Zt, yt = split(D, c)
        for B in [0, 80, 200]:
            L = np.random.default_rng(B).choice(N_POOL, B, replace=False)
            for t2, T in itertools.product(HP_GRID['t2'], HP_GRID['T']):
                m = CrossBloom(Zs, ys, t2=t2, T=T, kappa=1).fit(Zp[L], yp[L])
                P0 = m.proto.predict_proba(Zt @ m.A); P1 = m._probe(Zt)
                for kappa in HP_GRID['kappa']:
                    m.w = B / (B + kappa) if m.lr is not None else 0.0
                    scores.setdefault((s, c), {}).setdefault((t2, T, kappa), []).append(nll(m._blend(P0, P1), yt))
        print('hp', s, c, flush=True)
    HP = {}
    for c in CROPS:
        dev = [p for p in PAIRS if c not in p]
        keys = list(scores[dev[0]].keys())
        best = min(keys, key=lambda k: np.mean([np.mean(scores[p][k]) for p in dev]))
        HP[c] = dict(t2=best[0], T=best[1], kappa=best[2])
        print(c, HP[c], flush=True)
    pickle.dump(dict(HP=HP, scores=scores), open('results/hp.pkl', 'wb'))


def HPs():
    return pickle.load(open('results/hp.pkl', 'rb'))['HP']


# ----------------------------------------------------------------------------- E1 recognition and decisions with random labels
BUDGETS = [0, 20, 40, 80, 160, 320]
E1_METHODS = ['lr_target', 'lr_joint', 'coral_lr', 'proto_full', 'cb_shift', 'cb_proto', 'crossbloom']


def build(name, Zs, ys, Zp, hp):
    if name == 'crossbloom': return CrossBloom(Zs, ys, **hp)
    if name == 'cb_proto': return CrossBloom(Zs, ys, t2=hp['t2'], T=hp['T'], probe=False)
    if name == 'cb_shift': return CrossBloom(Zs, ys, t2=hp['t2'], T=hp['T'], kappa=hp['kappa'], lamd=5.0)
    if name == 'proto_full': return CrossBloom(Zs, ys, t2=hp['t2'], T=hp['T'], probe=False, subspace=False)
    if name == 'lr_target': return LinearProbe(None)
    if name == 'lr_joint': return LinearProbe((Zs, ys), w_src=0.2)
    if name == 'coral_lr': return LinearProbe((coral(Zs, Zp), ys), w_src=0.2)
    raise ValueError(name)


def e1_job(args):
    s, c, seed, backbone = args
    D = prepare(backbone) if backbone != 'nocentre' else prepare('dino', centre_on=False)
    hp = HPs()[c]; U = utility(c)
    Zs, ys = src(D, [s]); Zp, yp, Zt, yt = split(D, c)
    methods = E1_METHODS if backbone == 'dino' else ['crossbloom', 'cb_proto', 'lr_target']
    budgets = BUDGETS if backbone == 'dino' else [0, 80, 320]
    out = []
    for B in budgets:
        L = np.random.default_rng(1000 * seed + B).choice(N_POOL, B, replace=False)
        for name in methods:
            if name == 'lr_target' and B == 0: continue
            m = build(name, Zs, ys, Zp, hp).fit(Zp[L], yp[L])
            P = m.predict_proba(Zt)
            r = evaluate(P, yt, U); r['mean_evpi'] = float(evpi(P, U).mean())
            r.update(source=s, target=c, seed=seed, B=B, method=name, backbone=backbone); out.append(r)
    return out


def e1():
    jobs = [(s, c, sd, 'dino') for (s, c) in PAIRS for sd in range(3)] + \
           [(s, c, 0, bb) for bb in ['clip', 'dino_cls', 'nocentre'] for (s, c) in PAIRS]
    with Pool(2) as p:
        res = sum(p.map(e1_job, jobs, chunksize=1), [])
    pickle.dump(res, open('results/e1.pkl', 'wb'))


PROMPTS = ['a photo of a closed {c} flower bud', 'a photo of a swollen {c} blossom about to open, petals still closed',
           'a photo of a freshly opened {c} flower with fresh pollen on the anthers', 'a photo of an old {c} flower with browning petals and dark anthers',
           'a photo of a {c} flower after petal fall, with a small green fruitlet']


def clip_text(prompts):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('models/clip_tokenizer.json')
    ids = [(tok.encode(p).ids[:77] + [49407] * 77)[:77] for p in prompts]
    sess = ort.InferenceSession('models/clip_text_model.onnx', providers=['CPUExecutionProvider'])
    return l2n(sess.run(None, {'input_ids': np.array(ids, dtype=np.int64)})[0])


def zeroshot():
    F = load('main'); m = F['meta']; Zc = l2n(F['clip']); out = {}
    for c in CROPS:
        T = clip_text([p.format(c=c) for p in PROMPTS])
        idx = np.where(m['crop'] == c)[0][N_POOL:]
        a = Zc[idx] @ T.T / 0.01; a -= a.max(1, keepdims=True); P = np.exp(a); P /= P.sum(1, keepdims=True)
        out[c] = evaluate(P, m['stage'][idx], utility(c)); out[c]['pred_hist'] = np.bincount(P.argmax(1), minlength=K).tolist()
        print(c, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[c].items()}, flush=True)
    pickle.dump(out, open('results/zeroshot.pkl', 'wb'))


# ----------------------------------------------------------------------------- E2 label equivalence vs number of source crops
LR_B = [20, 40, 80, 160, 320, 640, 1000]


def e2_job(c):
    D = prepare(); hp = HPs()[c]; U = utility(c)
    Zp, yp, Zt, yt = split(D, c); others = [x for x in CROPS if x != c]
    out = dict(target=c, transfer={}, lr={})
    rng = np.random.default_rng(7)
    for m in range(1, 6):
        subsets = [tuple(others)] if m == 5 else [tuple(rng.choice(others, m, replace=False)) for _ in range(4)]
        for S in subsets:
            Zs, ys = src(D, list(S))
            for name in ['cb_proto', 'lr_joint', 'proto_full']:
                mdl = build(name, Zs, ys, Zp, hp).fit(Zp[:0], yp[:0])
                r = evaluate(mdl.predict_proba(Zt), yt, U)
                out['transfer'].setdefault((m, name), []).append(r)
    for B in LR_B:
        for sd in range(3 if B < 1000 else 1):
            L = np.random.default_rng(sd).choice(N_POOL, B, replace=False)
            r = evaluate(LinearProbe(None).fit(Zp[L], yp[L]).predict_proba(Zt), yt, U)
            out['lr'].setdefault(B, []).append(r)
    return out


def e2():
    with Pool(2) as p:
        res = p.map(e2_job, CROPS)
    pickle.dump(res, open('results/e2.pkl', 'wb'))


# ----------------------------------------------------------------------------- E3 active labelling
AL = ['random', 'entropy', 'margin', 'coreset', 'kmeans', 'badge', 'evpi', 'dfal_nodens', 'dfal']
ROUND, BMAX, POOL = 20, 320, 800


def e3_job(args):
    s, c, seed, strategy = args
    D = prepare(); hp = HPs()[c]; U = utility(c)
    Zs, ys = src(D, [s]); Zp_all, yp_all, Zt, yt = split(D, c)
    rng = np.random.default_rng(10 * seed + 3)
    sub = rng.choice(N_POOL, POOL, replace=False); Zp, yp = Zp_all[sub], yp_all[sub]
    L = np.array([], int); curve = []; t_acq = []
    while True:
        m = CrossBloom(Zs, ys, **hp).fit(Zp[L], yp[L])
        r = evaluate(m.predict_proba(Zt), yt, U); r['B'] = len(L); curve.append(r)
        if len(L) >= BMAX: break
        P = m.predict_proba(Zp)
        t0 = time.time(); new = acquire(strategy, m, Zp, L, P, U, rng, ROUND); t_acq.append(time.time() - t0)
        L = np.concatenate([L, new])
    return dict(source=s, target=c, seed=seed, strategy=strategy, curve=curve, labels=np.bincount(yp[L], minlength=K).tolist(), t_acq=float(np.mean(t_acq)))


def e3(strategies=AL):
    jobs = [(s, c, sd, st) for st in strategies for (s, c) in PAIRS for sd in range(2)]
    with Pool(2) as p:
        res = p.map(e3_job, jobs, chunksize=1)
    fn = 'results/e3.pkl'
    old = [r for r in (pickle.load(open(fn, 'rb')) if os.path.exists(fn) else []) if r['strategy'] not in strategies]
    pickle.dump(old + res, open(fn, 'wb'))


# ----------------------------------------------------------------------------- E4 dose-policy transfer, E5 robustness

def e4_job(args):
    s, c = args
    D = prepare(); hp = HPs()[c]; U = utility(c)
    Zs, ys = src(D, [s]); Zp, yp, Zt, yt = split(D, c)
    out = []
    for B in [0, 160]:
        L = np.random.default_rng(B).choice(N_POOL, B, replace=False)
        P = CrossBloom(Zs, ys, **hp).fit(Zp[L], yp[L]).predict_proba(Zt)
        best = U.max(0)[yt].sum()
        vc = lambda a: U[a, yt].sum() / best
        r = dict(source=s, target=c, B=B)
        r['bayes'] = vc(bayes_actions(P, U))
        r['plugin'] = vc(U.argmax(0)[P.argmax(1)])
        r['threshold'] = vc(np.where(P.argmax(1) == 2, U[:, 2].argmax(), 0))
        r['donor_source'] = vc(bayes_actions(P, utility(s)))
        r['donor_mean'] = float(np.mean([vc(bayes_actions(P, utility(d))) for d in CROPS if d != c]))
        r['fixed_all'] = vc(np.full(len(yt), U[:, 2].argmax()))
        r['oracle_stage_donor'] = vc(utility(s).argmax(0)[yt])
        out.append(r)
    return out


def e4():
    with Pool(2) as p:
        res = sum(p.map(e4_job, PAIRS), [])
    pickle.dump(res, open('results/e4.pkl', 'wb'))


def e5_job(args):
    s, c = args
    D = prepare(); hp = HPs()[c]; U = utility(c)
    Zs, ys = src(D, [s]); Zp, yp, Zt, yt = split(D, c)
    sets = {}
    for sh in ['dark', 'blur', 'occlusion', 'scale']:
        F = load(sh); Z = rep(F, 'dino'); mm = F['meta']; idx = mm['crop'] == c
        sets[sh] = (Z[idx], mm['stage'][idx])
    out = []
    for B in [0, 160]:
        L = np.random.default_rng(B).choice(N_POOL, B, replace=False)
        models = {n: build(n, Zs, ys, Zp, hp).fit(Zp[L], yp[L]) for n in ['crossbloom', 'lr_joint', 'proto_full']}
        for sh in ['none', 'dark', 'blur', 'occlusion', 'scale']:
            for rec in [False, True]:
                if sh == 'none':
                    if rec: continue
                    Ze, ye = Zt, yt
                else:
                    Zr, ye = sets[sh]; Ze = centre(Zr, Zr.mean(0) if rec else D[c]['mu'])
                for n, m in models.items():
                    if rec and n != 'crossbloom': continue
                    r = evaluate(m.predict_proba(Ze), ye, U); r.update(source=s, target=c, B=B, shift=sh, method=n, recentre=rec); out.append(r)
    return out


def e5():
    with Pool(2) as p:
        res = sum(p.map(e5_job, PAIRS), [])
    pickle.dump(res, open('results/e5.pkl', 'wb'))


def timing():
    D = prepare(); c, s = 'pear', 'apple'; hp = HPs()[c]; U = utility(c)
    Zs, ys = src(D, [s]); Zp, yp, Zt, yt = split(D, c)
    L = np.random.default_rng(0).choice(N_POOL, 160, replace=False)
    t0 = time.time(); m = CrossBloom(Zs, ys, **hp); t_sub = time.time() - t0
    t0 = time.time(); m.fit(Zp[L], yp[L]); t_fit = time.time() - t0
    m._cache = {}; t0 = time.time(); P = m.predict_proba(Zt); t_pred = (time.time() - t0) / len(Zt)
    t0 = time.time(); a = bayes_actions(P, U); t_dec = (time.time() - t0) / len(Zt)
    import onnxruntime as ort
    from render import render
    img = np.asarray(render('pear', 2.5, 1)).astype(np.float32)[None] / 255.0
    x = ((img - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])).transpose(0, 3, 1, 2).astype(np.float32)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    sess = ort.InferenceSession('models/dino_small.onnx', so, providers=['CPUExecutionProvider'])
    sess.run(None, {'pixel_values': x}); t0 = time.time()
    for _ in range(10): sess.run(None, {'pixel_values': x})
    t_dino = (time.time() - t0) / 10
    out = dict(subspace=t_sub, fit=t_fit, pred_ms=1000 * t_pred, dec_us=1e6 * t_dec, dino_ms=1000 * t_dino)
    print(out); pickle.dump(out, open('results/timing.pkl', 'wb'))


if __name__ == '__main__':
    for w in sys.argv[1:]:
        t0 = time.time()
        if w.startswith('e3:'): e3(w[3:].split(','))
        else: globals()[w]()
        print(w, 'done', round(time.time() - t0), flush=True)
