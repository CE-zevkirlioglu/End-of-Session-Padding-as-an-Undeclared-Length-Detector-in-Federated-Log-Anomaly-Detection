"""Draws Figures 1-4 of the manuscript.
usage: make_figures.py <HDFS sessions.parquet> <BGL sessions.parquet> <tables dir> <protocols_per_client.csv> <out dir>
Colours: blue = masked protocol, orange = padding-inclusive protocol (second encoding: marker shape or hatching)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
hdfs_pq, bgl_pq, tdir, client_csv, out = sys.argv[1:6]
BLUE, ORANGE, AQUA, INK, INK2, GRID = '#257de0', '#f47230', '#00896f', '#191919', '#666666', '#dddddd'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': INK2, 'axes.linewidth': .6,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.major.width': .6, 'ytick.major.width': .6, 'hatch.linewidth': .6, 'pdf.fonttype': 42})
def save(fig, name):
    fig.savefig(f'{out}/{name}.png', dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(f'{out}/{name}.pdf', bbox_inches='tight', facecolor='white'); plt.close(fig)

# ---------------------------------------------------------------- Figure 1: the two protocols
def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.75))
    bw, bh, gap = 1.0, .8, .12
    def box(ax, x, y, txt, fc='white', ec=INK, ls='-', hatch=None, tc=INK, lw=.8):
        ax.add_patch(Rectangle((x, y), bw, bh, fc=fc, ec=ec, ls=ls, lw=lw, hatch=hatch))
        ax.text(x + bw / 2, y + bh / 2, txt, ha='center', va='center', fontsize=7.5, color=tc)
    def sample(ax, y, ctx, tgt, padded, last=False):
        for i, c in enumerate(ctx):
            x = i * (bw + gap)
            if c is None:
                if padded: box(ax, x, y, 'PAD', fc='#e6e6e6', ec=INK2, tc=INK2)
                else: box(ax, x, y, '', fc='white', ec='#aaaaaa', ls=(0, (2, 2)))
            else: box(ax, x, y, c)
        x0 = 5 * (bw + gap)
        ax.add_patch(FancyArrowPatch((x0 - .02, y + bh / 2), (x0 + .75, y + bh / 2), arrowstyle='-|>', mutation_scale=8, lw=.8, color=INK))
        xt = x0 + .85
        if last: box(ax, xt, y, 'PAD', fc='#fbd5c1', ec=ORANGE, hatch='////', lw=1.2)
        else: box(ax, xt, y, tgt, fc='#d3e5f9' if not padded else '#fbd5c1', ec=BLUE if not padded else ORANGE, lw=1.2)
    for ax, padded, title in [(axes[0], False, '(a) Masked protocol'), (axes[1], True, '(b) Padding-inclusive protocol')]:
        ax.set_xlim(-.2, 7.8); ax.set_ylim(-1.75, 4.5); ax.axis('off'); ax.set_aspect('equal')
        ax.text(-.1, 4.25, title, fontsize=8.5, fontweight='bold', va='top')
        ax.text(0, 3.25, 'context (W = 5)', fontsize=7, color=INK2); ax.text(6.45, 3.25, 'target', fontsize=7, color=INK2)
        sample(ax, 2.2, [None, None, None, None, 'e1'], 'e2', padded)
        sample(ax, 1.1, [None, None, None, 'e1', 'e2'], 'e3', padded)
        if padded:
            sample(ax, 0.0, [None, None, 'e1', 'e2', 'e3'], None, padded, last=True)
            ax.text(0, -.55, 'End-of-session sample: created only when L ≤ W.\nPAD is an ordinary symbol in input, loss and ranking.',
                    fontsize=7, va='top', color=INK)
        else:
            ax.text(0, .55, 'No end-of-session sample.', fontsize=7, va='top', color=INK)
            ax.text(0, -.55, 'Empty slots are excluded from the model input,\nthe loss, the ranking and every metric.', fontsize=7, va='top', color=INK)
    fig.subplots_adjust(wspace=.05)
    save(fig, 'fig1_protocols')

# ---------------------------------------------------------------- Figure 2: session length by label
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, pq, name in [(axes[0], hdfs_pq, 'HDFS'), (axes[1], bgl_pq, 'BGL')]:
        s = pd.read_parquet(pq, columns=['label', 'split', 'length']); s = s[s.split == 'test']; share = {}
        for lab, col, ls, txt in [(0, INK2, '-', 'normal'), (1, AQUA, (0, (4, 1.5)), 'anomalous')]:
            L = np.sort(s.length[s.label == lab].values); y = 100 * np.arange(1, len(L) + 1) / len(L)
            ax.step(L, y, where='post', color=col, lw=1.6, ls=ls)
            at10 = 100 * (L <= 10).mean()
            ax.plot([10], [at10], marker='o' if lab == 0 else 's', ms=4.5, color=col, mec='white', mew=.8, zorder=5)
            share[lab] = at10
        ax.text(.97, .30, f'Sessions with L ≤ 10\nanomalous: {share[1]:.1f}%\nnormal: {share[0]:.1f}%', transform=ax.transAxes, ha='right', va='top', fontsize=7.5, linespacing=1.5)
        ax.axvline(10, color=INK, lw=.7, ls=':'); ax.text(10, 103, 'W = 10', ha='center', fontsize=7.5)
        ax.set_xscale('log'); ax.set_xlim(.8 if name == 'BGL' else .9, None); ax.set_xlabel('Session length L (events, log scale)'); ax.set_title(name + ' test set', fontsize=8.5, loc='left', pad=14)
        ax.set_ylim(0, 100); ax.grid(axis='y', color=GRID, lw=.5); ax.set_axisbelow(True)
        for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    axes[0].set_ylabel('Sessions with length ≤ L (%)')
    h = [plt.Line2D([], [], color=INK2, lw=1.6, label='normal sessions'), plt.Line2D([], [], color=AQUA, lw=1.6, ls=(0, (4, 1.5)), label='anomalous sessions')]
    fig.legend(handles=h, loc='upper center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, 1.12))
    fig.subplots_adjust(wspace=.08)
    save(fig, 'fig2_session_length')

# ---------------------------------------------------------------- Figure 3: Delta_pad with 95% intervals
CENTRAL = {'HDFS': [9.248662695533327, 8.938982283353125, 8.528693528693532, 8.561797299294782, 10.51769997573998],
           'BGL': [-0.3771553616652157, -0.8287158549625806, 1.4303585262703367, 0.6572130711364199, -0.6543882138043133]}
def fig3():
    from scipy import stats
    R = pd.read_csv(tdir + '/fed_delta_pad.csv'); R = R[R.arrangement == 'plain']
    rows = []
    for ds in ['HDFS', 'BGL']:
        v = np.array(CENTRAL[ds]); se = v.std(ddof=1) / np.sqrt(5); tc = stats.t.ppf(.975, 4)
        rows.append((ds, 'Centralised training', v.mean(), v.mean() - tc * se, v.mean() + tc * se, True))
        for _, r in R[R.dataset == ds].iterrows():
            rows.append((ds, f'{r.partition} · {r.method}', r.delta, r.ci_lo, r.ci_hi, False))
    fig, ax = plt.subplots(figsize=(6.6, 5.4)); y = 0; yt, yl = [], []
    for ds in ['HDFS', 'BGL']:
        ax.text(-4.9, y - .05, ds, fontweight='bold', fontsize=8.5, va='center'); y += 1
        for d_, lab, mu, lo, hi, cen in [r for r in rows if r[0] == ds]:
            ax.plot([lo, hi], [y, y], color=INK, lw=1.1, solid_capstyle='butt')
            ax.plot([mu], [y], marker='D' if cen else 'o', ms=5 if cen else 4.5, color=INK if cen else 'white', mec=INK, mew=1.1, zorder=3)
            ax.text(12.3, y, f'{mu:+.2f}  [{lo:.2f}, {hi:.2f}]'.replace('-', '−'), va='center', fontsize=7.5, family='DejaVu Sans Mono')
            yt.append(y); yl.append(lab); y += 1
        y += .6
    ax.axvline(0, color=INK2, lw=.8, ls='--'); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7.5); ax.tick_params(axis='y', length=0)
    ax.set_ylim(y - .8, -.8); ax.set_xlim(-5, 12); ax.set_xticks(range(-4, 13, 2))
    ax.set_xlabel('Δpad = F1 (padding-inclusive) − F1 (masked), percentage points'); ax.grid(axis='x', color=GRID, lw=.5); ax.set_axisbelow(True)
    ax.text(12.3, -.2, 'mean  [95% interval]', fontsize=7.5, color=INK2, va='center')
    for sp in ['top', 'right', 'left']: ax.spines[sp].set_visible(False)
    save(fig, 'fig3_delta_pad')

# ---------------------------------------------------------------- Figure 4: client-level view on HDFS
def fig4():
    c = pd.read_csv(client_csv); c = c[c.d == 'HDFS']
    R = pd.read_csv(tdir + '/fed_delta_pad.csv'); R = R[(R.arrangement == 'plain') & (R.dataset == 'HDFS')]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9), gridspec_kw={'width_ratios': [1, 1.25]})
    ax = axes[0]; rng = np.random.default_rng(0)
    for i, (sc, lab) in enumerate([('iid', 'IID'), ('dir0.1', 'Dir(0.1)')]):
        v = c.delta_f1[c.sc == sc].dropna().values
        ax.scatter(v, i + rng.uniform(-.22, .22, len(v)), s=7, color=INK2, alpha=.45, lw=0)
        ax.plot([np.median(v)] * 2, [i - .33, i + .33], color=INK, lw=1.6)
        ax.text(34.5, i - .38, f'n = {len(v)}, median {np.median(v):+.1f}\nrange {v.min():+.1f} to {v.max():+.1f}'.replace('-', '−'), fontsize=7, ha='right', va='bottom')
    ax.axvline(0, color=INK2, lw=.8, ls='--'); ax.set_yticks([0, 1]); ax.set_yticklabels(['IID', 'Dir(0.1)']); ax.set_ylim(1.6, -.85)
    ax.set_xlim(-6, 36); ax.set_xlabel('Client-level Δpad (points)'); ax.set_title('(a) Δpad of individual clients', fontsize=8.5, loc='left')
    ax.grid(axis='x', color=GRID, lw=.5); ax.set_axisbelow(True); ax.tick_params(axis='y', length=0)
    ax = axes[1]; yt, yl = [], []
    for i, (_, r) in enumerate(R.iterrows()):
        y = i + (0.5 if r.partition != 'IID' else 0)
        ax.plot([r.worst_masked, r.worst_padded], [y, y], color='#bbbbbb', lw=1.4, zorder=1)
        ax.plot(r.worst_masked, y, 'o', ms=5.5, color=BLUE, mec='white', mew=.7); ax.plot(r.worst_padded, y, 's', ms=5.5, color=ORANGE, mec='white', mew=.7)
        ax.text(r.worst_masked - 1.1, y, f'{r.worst_masked:.1f}', ha='right', va='center', fontsize=7)
        ax.text(r.worst_padded + 1.1, y, f'{r.worst_padded:.1f}', ha='left', va='center', fontsize=7)
        yt.append(y); yl.append(f'{r.partition} · {r.method}')
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7); ax.set_ylim(8.2, -1.6); ax.set_xlim(62, 100); ax.tick_params(axis='y', length=0)
    ax.set_xlabel('F1 of the worst client (%), mean of five seeds'); ax.set_title('(b) Worst-client F1 under the two protocols', fontsize=8.5, loc='left')
    ax.grid(axis='x', color=GRID, lw=.5); ax.set_axisbelow(True)
    h = [plt.Line2D([], [], marker='o', ls='', ms=5.5, color=BLUE, label='masked'), plt.Line2D([], [], marker='s', ls='', ms=5.5, color=ORANGE, label='padding-inclusive')]
    ax.legend(handles=h, loc='upper center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, 1.0), handletextpad=.2, columnspacing=1.2)
    for a in axes:
        for sp in ['top', 'right', 'left']: a.spines[sp].set_visible(False)
    fig.subplots_adjust(wspace=.62)
    save(fig, 'fig4_clients')
fig1(); fig2(); fig3(); fig4(); print('ok')
