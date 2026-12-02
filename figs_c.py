"""Grayscale figures for the CROSSBLOOM manuscript."""
import pickle, sys, os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'font.size': 8, 'axes.linewidth': 0.6,
                     'axes.labelsize': 8, 'legend.fontsize': 6.8, 'legend.frameon': False, 'mathtext.fontset': 'stix'})
os.makedirs('figs', exist_ok=True)
CROPS = ['apple', 'pear', 'cherry', 'almond', 'peach', 'kiwifruit']
STAGES = ['bud', 'balloon', 'open', 'ageing', 'petal fall']
MK = ['o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h']
LS = ['-', '--', '-.', ':', (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1))]
GR = ['0.0', '0.25', '0.45', '0.6', '0.75']


def box(ax, x, y, w, h, text, fill='white', fs=6.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.06', fc=fill, ec='black', lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', linespacing=1.15)
    return dict(l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y))


def arrow(ax, p, q, dashed=False, text=None, off=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=0.8, color='black',
                                 linestyle=(0, (4, 2)) if dashed else '-', shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, ha='center', va='bottom', fontsize=6.2, style='italic')


def line(ax, pts, dashed=False):
    xs, ys = zip(*pts); ax.plot(xs, ys, color='black', lw=0.8, linestyle=(0, (4, 2)) if dashed else '-')


def fig_arch():
    fig = plt.figure(figsize=(7.0, 3.5)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 14); ax.set_ylim(0, 7); ax.axis('off')
    ax.text(3.3, 6.75, '(a) Source crops (labelled)', ha='center', fontsize=7.2, fontweight='bold')
    ax.text(10.4, 6.75, '(b) Target crop (unlabelled pool)', ha='center', fontsize=7.2, fontweight='bold')
    s1 = box(ax, 0.2, 5.3, 2.0, 0.95, 'Source images\n5 stages', '0.93')
    s2 = box(ax, 2.8, 5.3, 2.0, 0.95, 'Frozen DINOv2\nCLS + mean token')
    s3 = box(ax, 5.4, 5.3, 2.2, 0.95, 'Crop-wise centring\nand normalisation')
    arrow(ax, s1['r'], s2['l']); arrow(ax, s2['r'], s3['l'])
    s4 = box(ax, 5.4, 3.75, 2.2, 0.95, 'Stage subspace A\n(shrunk LDA, Eq. 10)', '0.88')
    s5 = box(ax, 2.6, 3.75, 2.2, 0.95, 'Source prototypes\n$m_k$ in subspace', '0.88')
    arrow(ax, s3['b'], s4['t']); arrow(ax, s4['l'], s5['r'])
    t1 = box(ax, 11.6, 5.3, 2.2, 0.95, 'Target images\n(pool, test)', '0.93')
    t2 = box(ax, 8.6, 5.3, 2.2, 0.95, 'Same encoder\nand centring')
    arrow(ax, t1['l'], t2['r'])
    p1 = box(ax, 8.6, 3.75, 2.2, 0.95, 'Bayesian prototypes\nposterior, Eqs. 11–13', '0.80')
    p2 = box(ax, 11.6, 3.75, 2.2, 0.95, 'Target probe\n(L2 logistic, Eq. 15)')
    arrow(ax, t2['b'], p1['t'])
    line(ax, [(10.4, 5.3), (10.4, 5.0), (12.7, 5.0)]); arrow(ax, (12.7, 5.0), p2['t'])
    line(ax, [s5['b'], (3.7, 3.35), (9.1, 3.35)]); arrow(ax, (9.1, 3.35), (9.1, 3.75))
    ax.text(6.5, 3.4, 'prior $\\mathcal{N}(m_k,t^2I)$', fontsize=6.2, ha='center', va='bottom', style='italic')
    f = box(ax, 8.6, 2.15, 5.2, 0.85, 'Log-linear pool, weight $w=B/(B+\\kappa)$  →  stage posterior $p(s\\,|\\,x)$', '0.88')
    arrow(ax, (10.2, 3.75), (10.2, 3.0)); arrow(ax, p2['b'], (12.7, 3.0))
    d = box(ax, 8.6, 0.45, 2.4, 1.05, 'Bayes dose action\n(expected utility, Eq. 3)', '0.80')
    o = box(ax, 11.7, 0.45, 2.1, 1.05, 'Dose per flower\nand expected value')
    arrow(ax, (9.8, 2.15), d['t']); arrow(ax, d['r'], o['l'])
    u = box(ax, 5.3, 0.45, 2.4, 1.05, 'Crop utility $U_c$\n(receptivity, dose\nresponse, pollen cost)', '0.93')
    arrow(ax, u['r'], d['l'])
    a = box(ax, 0.3, 1.9, 3.6, 1.15, 'Decision-focused acquisition\nEVPI lookahead, Eqs. 17–19', '0.80')
    lab = box(ax, 0.3, 0.45, 3.6, 0.95, 'Expert labels a batch\nof target images')
    line(ax, [(8.6, 2.58), (4.6, 2.58)], dashed=True); arrow(ax, (4.6, 2.58), (3.9, 2.58), dashed=True)
    ax.text(6.25, 2.65, 'pool posterior', fontsize=6.2, ha='center', va='bottom', style='italic')
    arrow(ax, a['b'], lab['t'], dashed=True)
    line(ax, [(2.1, 0.45), (2.1, 0.15), (13.93, 0.15), (13.93, 5.77)], dashed=True)
    arrow(ax, (13.93, 5.77), (13.8, 5.77), dashed=True)
    ax.text(4.9, 0.2, 'labelled batch joins the target set', fontsize=6.2, ha='left', va='bottom', style='italic')
    fig.savefig('figs/fig1_arch.png', dpi=300); plt.close(fig)


def fig_samples():
    sys.path.insert(0, '.')
    from render import render
    W = 112
    fig, axs = plt.subplots(6, 5, figsize=(3.45, 4.3)); fig.subplots_adjust(left=0.17, right=0.995, bottom=0.01, top=0.95, wspace=0.04, hspace=0.04)
    for i, c in enumerate(CROPS):
        for j in range(5):
            im = render(c, j + 0.5, 4000 + 13 * i + j).resize((W, W))
            axs[i, j].imshow(np.asarray(im)); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            for sp in axs[i, j].spines.values(): sp.set_linewidth(0.4)
            if i == 0: axs[i, j].set_title(STAGES[j], fontsize=7)
        axs[i, 0].set_ylabel(c, fontsize=7, rotation=90)
    fig.savefig('figs/fig2_samples.png', dpi=300); plt.close(fig)


def fig_utility():
    sys.path.insert(0, '.')
    from crossbloom import utility, DOSES
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw=dict(width_ratios=[1.5, 1])); fig.subplots_adjust(left=0.09, right=0.985, bottom=0.2, top=0.88, wspace=0.3)
    ax = axs[0]
    for i, c in enumerate(CROPS):
        U = utility(c)
        ax.plot(DOSES, U[:, 2], color=GR[i % 5] if i < 5 else '0.0', ls=LS[i], marker=MK[i], ms=3, lw=1.0, label=c)
    ax.axhline(0, color='0.6', lw=0.5)
    ax.set_xlabel('pollen dose $d$ (units)'); ax.set_ylabel('net value, open flower'); ax.set_title('(a) value of dosing an open flower', fontsize=8)
    ax.set_ylim(-0.42, 1.05); ax.legend(ncol=3, loc='lower right', fontsize=6.3)
    ax = axs[1]
    M = np.array([DOSES[utility(c).argmax(0)] for c in CROPS])
    im = ax.imshow(M, cmap='Greys', vmin=0, vmax=3.0, aspect='auto')
    for i in range(6):
        for j in range(5):
            ax.text(j, i, f'{M[i, j]:g}', ha='center', va='center', fontsize=6.5, color='white' if M[i, j] >= 1.5 else 'black')
    ax.set_xticks(range(5)); ax.set_xticklabels(['bud', 'balloon', 'open', 'ageing', 'p. fall'], fontsize=6.5)
    ax.set_yticks(range(6)); ax.set_yticklabels(CROPS, fontsize=6.5); ax.set_title('(b) optimal dose by stage', fontsize=8)
    fig.savefig('figs/fig3_utility.png', dpi=300); plt.close(fig)


NAMES = {'crossbloom': 'CROSSBLOOM', 'cb_proto': 'prototypes only', 'lr_joint': 'joint probe', 'coral_lr': 'CORAL + probe',
         'lr_target': 'target-only probe', 'proto_full': 'full-space prototypes'}


def fig_curves():
    E1 = pd.DataFrame(pickle.load(open('results/e1.pkl', 'rb'))); d = E1[E1.backbone == 'dino']
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.35)); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.31, top=0.9, wspace=0.33)
    meths = ['crossbloom', 'cb_proto', 'coral_lr', 'lr_joint', 'lr_target', 'proto_full']
    xs = [0, 20, 40, 80, 160, 320]; xp = [10 if x == 0 else x for x in xs]
    for ax, k, lab in [(axs[0], 'f1', 'macro-F1'), (axs[1], 'vc', 'value captured'), (axs[2], 'ece', 'ECE')]:
        for i, m in enumerate(meths):
            g = d[d.method == m].groupby('B')[k]; mu = g.mean(); se = g.std() / np.sqrt(g.count())
            B = [b for b in xs if b in mu.index]
            ax.errorbar([10 if b == 0 else b for b in B], mu[B], yerr=se[B], color='black' if i == 0 else GR[min(i, 4)], ls=LS[i], marker=MK[i], ms=3,
                        lw=1.1 if i == 0 else 0.9, capsize=1.2, label=NAMES[m])
        ax.set_xscale('log'); ax.set_xticks(xp); ax.set_xticklabels(['0'] + [str(x) for x in xs[1:]]); ax.minorticks_off()
        ax.set_xlabel('target labels $B$'); ax.set_ylabel(lab)
    axs[0].set_ylim(0, 0.9); axs[1].set_ylim(0.7, 0.97); axs[2].set_ylim(0, 0.5)
    for a, t in zip(axs, ['(a)', '(b)', '(c)']): a.set_title(t, fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig('figs/fig4_curves.png', dpi=300); plt.close(fig)


def fig_equiv():
    E2 = pickle.load(open('results/e2.pkl', 'rb'))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3)); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.2, top=0.9, wspace=0.25)
    ax = axs[0]
    LRB = [20, 40, 80, 160, 320, 640, 1000]
    lr = np.array([[np.mean([x['f1'] for x in r['lr'][B]]) for B in LRB] for r in E2]).mean(0)
    ax.plot(LRB, lr, color='0.5', ls='--', marker='s', ms=3, lw=1.0, label='target-only probe')
    for m, (lab, ls_) in enumerate([('1 source', ':'), ('2 sources', '-.'), ('3 sources', (0, (5, 1))), ('5 sources', '-')]):
        mm = [1, 2, 3, 5][m]
        v = np.mean([np.mean([x['f1'] for x in r['transfer'][(mm, 'cb_proto')]]) for r in E2])
        ax.axhline(v, color='black', ls=ls_, lw=0.9, label=f'transfer, {lab}')
    ax.set_xscale('log'); ax.set_xticks(LRB); ax.set_xticklabels([str(b) for b in LRB]); ax.minorticks_off()
    ax.set_xlabel('target labels for the probe'); ax.set_ylabel('macro-F1'); ax.set_ylim(0.2, 0.92); ax.set_title('(a) zero-label transfer against labelled training', fontsize=8)
    ax.legend(loc='lower right', fontsize=6.2)
    ax = axs[1]
    for i, name in enumerate(['cb_proto', 'lr_joint', 'proto_full']):
        y = [np.mean([np.mean([x['f1'] for x in r['transfer'][(m, name)]]) for r in E2]) for m in range(1, 6)]
        ax.plot(range(1, 6), y, color='black' if i == 0 else GR[i + 1], ls=LS[i], marker=MK[i], ms=3.2, lw=1.0, label={'cb_proto': 'stage-subspace prototypes', 'lr_joint': 'source probe', 'proto_full': 'full-space prototypes'}[name])
    ax.set_xticks(range(1, 6)); ax.set_xlabel('number of source crops'); ax.set_ylabel('macro-F1 with no target labels'); ax.set_ylim(0.5, 0.92)
    ax.set_title('(b) effect of source diversity', fontsize=8); ax.legend(loc='lower right', fontsize=6.3)
    fig.savefig('figs/fig5_equiv.png', dpi=300); plt.close(fig)


def fig_matrix():
    E1 = pd.DataFrame(pickle.load(open('results/e1.pkl', 'rb'))); d = E1[(E1.backbone == 'dino') & (E1.method == 'crossbloom') & (E1.B == 0)]
    M = np.full((6, 6), np.nan); V = np.full((6, 6), np.nan)
    for i, s in enumerate(CROPS):
        for j, c in enumerate(CROPS):
            x = d[(d.source == s) & (d.target == c)]
            if len(x): M[i, j] = x.f1.mean(); V[i, j] = x.vc.mean()
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.75)); fig.subplots_adjust(left=0.1, right=0.94, bottom=0.2, top=0.9, wspace=0.5)
    for ax, A, t, vmin in [(axs[0], M, '(a) macro-F1, no target labels', 0.5), (axs[1], V, '(b) value captured, no target labels', 0.8)]:
        im = ax.imshow(np.ma.masked_invalid(A), cmap='Greys', vmin=vmin, vmax=1.0)
        for i in range(6):
            for j in range(6):
                if not np.isnan(A[i, j]): ax.text(j, i, f'{A[i, j]:.2f}', ha='center', va='center', fontsize=6.2, color='white' if (A[i, j] - vmin) / (1 - vmin) > 0.6 else 'black')
        ax.set_xticks(range(6)); ax.set_xticklabels(CROPS, rotation=35, ha='right', fontsize=6.5); ax.set_yticks(range(6)); ax.set_yticklabels(CROPS, fontsize=6.5)
        ax.set_xlabel('target crop'); ax.set_ylabel('source crop'); ax.set_title(t, fontsize=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.ax.tick_params(labelsize=6); cb.set_ticks(np.linspace(vmin, 1.0, 5))
    fig.savefig('figs/fig6_matrix.png', dpi=300); plt.close(fig)


AL_NAMES = {'random': 'random', 'entropy': 'entropy', 'margin': 'margin', 'coreset': 'core-set', 'kmeans': 'k-means typical',
            'badge': 'BADGE', 'evpi': 'EVPI (myopic)', 'dfal_nodens': 'DF-AL, no density', 'dfal': 'DF-AL'}


def fig_al():
    E3 = pickle.load(open('results/e3.pkl', 'rb'))
    strats = ['random', 'entropy', 'margin', 'coreset', 'kmeans', 'badge', 'evpi', 'dfal_nodens', 'dfal']
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1.45, 1])); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.34, top=0.92, wspace=0.3)
    ax = axs[0]
    base = None
    for i, st in enumerate(strats):
        rs = [r for r in E3 if r['strategy'] == st]
        if not rs: continue
        B = [x['B'] for x in rs[0]['curve']]
        y = np.mean([[x['vc'] for x in r['curve']] for r in rs], 0)
        if st == 'random': base = y
        ax.plot(B, y, color='black' if st == 'dfal' else GR[i % 5], ls=LS[i % 7], marker=MK[i], ms=2.6, markevery=2, lw=1.2 if st == 'dfal' else 0.8, label=AL_NAMES[st])
    ax.set_xlabel('target labels $B$'); ax.set_ylabel('value captured'); ax.set_title('(a) learning curves (60 runs each)', fontsize=8)
    ax.legend(ncol=3, fontsize=6.2, loc='upper center', bbox_to_anchor=(0.5, -0.2))
    ax = axs[1]
    vals = []
    for st in strats:
        rs = [r for r in E3 if r['strategy'] == st]
        if not rs: continue
        a = np.array([[x['vc'] for x in r['curve']] for r in rs]); b = np.array([[x['vc'] for x in r['curve']] for r in E3 if r['strategy'] == 'random'])
        vals.append((AL_NAMES[st], 1000 * (a.mean(1) - b.mean(1)).mean(), 1000 * (a.mean(1) - b.mean(1)).std() / np.sqrt(len(a))))
    y = np.arange(len(vals))
    ax.barh(y, [v[1] for v in vals], xerr=[v[2] for v in vals], color=['0.25' if 'DF' in v[0] else '0.75' for v in vals], edgecolor='black', lw=0.5, capsize=1.5)
    ax.set_yticks(y); ax.set_yticklabels([v[0] for v in vals], fontsize=6.5); ax.axvline(0, color='black', lw=0.6)
    ax.set_xlabel('mean VC gain over random (×10$^{-3}$)'); ax.set_title('(b) area under the curve', fontsize=8); ax.invert_yaxis()
    fig.savefig('figs/fig7_al.png', dpi=300); plt.close(fig)


def fig_policy():
    E4 = pd.DataFrame(pickle.load(open('results/e4.pkl', 'rb')))
    cols = [('bayes', 'Bayes, target utility'), ('plugin', 'plug-in stage'), ('oracle_stage_donor', 'true stage,\nsource utility'),
            ('donor_source', 'Bayes,\nsource utility'), ('threshold', 'dose if open'), ('fixed_all', 'dose every flower')]
    fig, ax = plt.subplots(figsize=(3.45, 2.3)); fig.subplots_adjust(left=0.15, right=0.99, bottom=0.32, top=0.97)
    x = np.arange(len(cols)); w = 0.38
    for i, B in enumerate([0, 160]):
        g = E4[E4.B == B]
        ax.bar(x + (i - 0.5) * w, [g[c].mean() for c, _ in cols], w, yerr=[g[c].std() / np.sqrt(len(g)) for c, _ in cols], color=['0.85', '0.35'][i], edgecolor='black', lw=0.5, capsize=1.2,
               label=f'B = {B}')
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in cols], fontsize=6, rotation=30, ha='right'); ax.set_ylabel('value captured'); ax.set_ylim(0.5, 1.0)
    ax.legend(loc='upper right', fontsize=6.5, ncol=2)
    fig.savefig('figs/fig8_policy.png', dpi=300); plt.close(fig)


def fig_shift():
    E5 = pd.DataFrame(pickle.load(open('results/e5.pkl', 'rb')))
    shifts = ['none', 'dark', 'occlusion', 'blur', 'scale']
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2)); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.27, top=0.89, wspace=0.22)
    variants = [('crossbloom', False, 'CROSSBLOOM', '0.25'), ('crossbloom', True, 'CROSSBLOOM, re-centred', '0.55'), ('lr_joint', False, 'joint probe', '0.85')]
    for ax, B in zip(axs, [0, 160]):
        x = np.arange(len(shifts)); w = 0.26
        for i, (m, rc, lab, col) in enumerate(variants):
            ys = []
            for sh in shifts:
                g = E5[(E5.B == B) & (E5['shift'] == sh) & (E5.method == m) & (E5.recentre == (rc and sh != 'none'))]
                ys.append(g.vc.mean())
            ax.bar(x + (i - 1) * w, ys, w, color=col, edgecolor='black', lw=0.5, label=lab)
        ax.set_xticks(x); ax.set_xticklabels(shifts); ax.set_ylim(0.8, 0.97); ax.set_ylabel('value captured'); ax.set_title(f'({"a" if B == 0 else "b"}) B = {B}', fontsize=8)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=3, fontsize=6.5)
    fig.savefig('figs/fig9_shift.png', dpi=300); plt.close(fig)


def fig_space():
    sys.path.insert(0, '.')
    from exp_c import prepare, src, split
    from crossbloom import stage_subspace
    D = prepare(); s, c = 'apple', 'peach'
    Zs, ys = src(D, [s]); Zp, yp, Zt, yt = split(D, c)
    A = stage_subspace(Zs, ys); Xs = Zs @ A; Xt = Zt @ A
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True, sharey=True); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.25, top=0.9, wspace=0.08)
    rng = np.random.default_rng(0)
    for ax, X, y, t in [(axs[0], Xs, ys, '(a) source crop (apple)'), (axs[1], Xt, yt, '(b) target crop (peach), no labels used')]:
        idx = rng.choice(len(X), min(500, len(X)), replace=False)
        for k in range(5):
            m = idx[y[idx] == k]
            ax.scatter(X[m, 0], X[m, 1], s=5, marker=MK[k], facecolor='none' if k % 2 else GR[k], edgecolor=GR[k] if k % 2 else 'none', lw=0.5, label=STAGES[k])
        ms = np.stack([Xs[ys == k].mean(0) for k in range(5)])
        ax.plot(ms[:, 0], ms[:, 1], color='black', lw=0.8, ls='--'); ax.scatter(ms[:, 0], ms[:, 1], s=28, marker='*', color='black', zorder=5)
        ax.set_title(t, fontsize=8); ax.set_xlabel('stage axis 1')
    axs[0].set_ylabel('stage axis 2')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=5, fontsize=6.5, markerscale=1.8)
    fig.savefig('figs/fig10_space.png', dpi=300); plt.close(fig)


def fig_conf():
    C = pickle.load(open('results/conf.pkl', 'rb'))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7)); fig.subplots_adjust(left=0.1, right=0.94, bottom=0.2, top=0.9, wspace=0.45)
    lab = ['bud', 'balloon', 'open', 'ageing', 'p. fall']
    for ax, B in zip(axs, [0, 320]):
        M = np.array(C[B]['conf'])
        im = ax.imshow(M, cmap='Greys', vmin=0, vmax=1)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6.5, color='white' if M[i, j] > 0.55 else 'black')
        ax.set_xticks(range(5)); ax.set_xticklabels(lab, fontsize=6.5); ax.set_yticks(range(5)); ax.set_yticklabels(lab, fontsize=6.5)
        ax.set_xlabel('predicted stage'); ax.set_ylabel('true stage'); ax.set_title(f'({"a" if B == 0 else "b"}) B = {B}', fontsize=8)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03); cb.ax.tick_params(labelsize=6)
    fig.savefig('figs/fig11_conf.png', dpi=300); plt.close(fig)


def fig_evpi():
    d = pd.DataFrame(pickle.load(open('results/evpi.pkl', 'rb')))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True); fig.subplots_adjust(left=0.08, right=0.99, bottom=0.3, top=0.9, wspace=0.08)
    lab = ['bud', 'balloon', 'open', 'ageing', 'p. fall']
    for ax, m, t in [(axs[0], 'crossbloom', '(a) CROSSBLOOM'), (axs[1], 'lr_joint', '(b) joint probe')]:
        g = d[(d.B == 0) & (d.m == m)].groupby('k')[['evpi', 'regret']].mean()
        x = np.arange(5); w = 0.36
        ax.bar(x - w / 2, g.evpi, w, color='0.8', edgecolor='black', lw=0.5, label='predicted EVPI')
        ax.bar(x + w / 2, g.regret, w, color='0.3', edgecolor='black', lw=0.5, label='realised regret')
        ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlabel('true stage'); ax.set_title(t, fontsize=8)
    axs[0].set_ylabel('utility units per flower')
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, fontsize=6.8)
    fig.savefig('figs/fig12_evpi.png', dpi=300); plt.close(fig)


if __name__ == '__main__':
    for f in sys.argv[1:]:
        globals()['fig_' + f](); print('fig', f)
