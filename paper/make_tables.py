"""Recomputes every federated table of the manuscript from the per-run result file.
Input : protocols_per_run.csv (one row per run x cell x decision arrangement)
Output: CSV files under tables/ (means, sample SD with divisor n-1, 95% t intervals, paired t-tests, Holm)."""
import sys, pandas as pd, numpy as np
from scipy import stats
src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
M = {'head_sharing-r6': 'Head sharing', 'fedavg-r6': 'FedAvg-6', 'fedavg-r50': 'FedAvg-50', 'local-r6': 'Local only'}
S = {'iid': 'IID', 'dir0.1': 'Dir(0.1)', 'natural': 'Natural'}
OM = list(M); OS = list(S)
def cell(ds, sc, m, h, dz):
    return d[(d.d == ds) & (d.sc == sc) & (d.method == m) & (d.cell == h) & (d.arrangement == dz)].sort_values('seed')
def holm(p):
    p = np.asarray(p); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0
    for i, idx in enumerate(o):
        run = max(run, (n - i) * p[idx]); adj[idx] = min(1, run)
    return adj
def paired(b, a):
    df = b - a; n = len(df); se = df.std(ddof=1) / np.sqrt(n); tc = stats.t.ppf(.975, n - 1)
    p = stats.ttest_rel(b, a).pvalue if df.std() > 0 else np.nan
    return df.mean(), df.std(ddof=1), df.mean() - tc * se, df.mean() + tc * se, p, int((df > 0).sum())
combos = [(ds, sc, m) for ds in ['HDFS', 'BGL'] for sc in OS for m in OM if len(cell(ds, sc, m, 'mm', 'plain'))]
# 1) Delta_pad, plain and calibrated arrangement
rows = []
for dz, name in [('plain', 'plain'), ('calibrated', 'calibrated')]:
    for ds, sc, m in combos:
        a = cell(ds, sc, m, 'mm', dz); b = cell(ds, sc, m, 'pp', dz)
        assert list(a.seed) == list(b.seed) == [0, 1, 2, 3, 4]
        fa, fb = 100 * a.f1.values, 100 * b.f1.values
        mu, sd, lo, hi, p, pos = paired(fb, fa)
        wa, wb = 100 * a.worst.values, 100 * b.worst.values
        wmu, wsd, wlo, whi, wp, wpos = paired(wb, wa)
        rows.append(dict(arrangement=name, dataset=ds, partition=S[sc], method=M[m],
                         f1_masked=fa.mean(), f1_masked_sd=fa.std(ddof=1), f1_padded=fb.mean(), f1_padded_sd=fb.std(ddof=1),
                         delta=mu, delta_sd=sd, ci_lo=lo, ci_hi=hi, p=p, positive_seeds=pos,
                         recall_masked=100 * a.recall.mean(), recall_padded=100 * b.recall.mean(),
                         precision_masked=100 * a.precision.mean(), precision_padded=100 * b.precision.mean(),
                         fpr_masked=100 * a.fpr.mean(), fpr_padded=100 * b.fpr.mean(),
                         worst_masked=wa.mean(), worst_masked_sd=wa.std(ddof=1), worst_padded=wb.mean(), worst_padded_sd=wb.std(ddof=1),
                         worst_delta=wmu, worst_delta_sd=wsd, worst_ci_lo=wlo, worst_ci_hi=whi, worst_p=wp))
R = pd.DataFrame(rows)
for name in ['plain', 'calibrated']:
    k = R.arrangement == name; R.loc[k, 'p_holm'] = holm(R.loc[k, 'p'].values)
R.to_csv(out + '/fed_delta_pad.csv', index=False)
# 2) train x evaluation cells
rows = []
for dz, name in [('plain', 'plain'), ('calibrated', 'calibrated')]:
    for ds, sc, m in combos:
        r = dict(arrangement=name, dataset=ds, partition=S[sc], method=M[m])
        for h in ['mm', 'mp', 'pm', 'pp']:
            x = cell(ds, sc, m, h, dz)
            r[h] = 100 * x.f1.mean() if len(x) else np.nan
            r[h + '_sd'] = 100 * x.f1.std(ddof=1) if len(x) else np.nan
            r[h + '_n'] = len(x)
        a = cell(ds, sc, m, 'mm', dz); b = cell(ds, sc, m, 'pm', dz)
        mu, sd, lo, hi, p, pos = paired(100 * b.f1.values, 100 * a.f1.values)
        r.update(pm_minus_mm=mu, pm_minus_mm_sd=sd, pm_minus_mm_p=p)
        rows.append(r)
pd.DataFrame(rows).to_csv(out + '/fed_train_eval.csv', index=False)
# 3) declared length channel
rows = []
for ds, sc, m in combos:
    a = cell(ds, sc, m, 'mm', 'calibrated'); k = cell(ds, sc, m, 'mm', 'calibrated+short'); b = cell(ds, sc, m, 'pp', 'calibrated')
    mu, sd, lo, hi, p, pos = paired(100 * b.f1.values, 100 * k.f1.values)
    rows.append(dict(dataset=ds, partition=S[sc], method=M[m], masked_cal=100 * a.f1.mean(), masked_cal_sd=100 * a.f1.std(ddof=1),
                     masked_cal_bound=100 * k.f1.mean(), masked_cal_bound_sd=100 * k.f1.std(ddof=1),
                     padded_cal=100 * b.f1.mean(), padded_cal_sd=100 * b.f1.std(ddof=1), diff=mu, diff_sd=sd, ci_lo=lo, ci_hi=hi, p=p))
pd.DataFrame(rows).to_csv(out + '/declared_channel.csv', index=False)
# 4) method differences under the two protocols
rows = []
for dz, name in [('plain', 'plain'), ('calibrated', 'calibrated')]:
    for ds in ['HDFS', 'BGL']:
        for sc in OS:
            if not len(cell(ds, sc, OM[0], 'mm', dz)): continue
            h0m = 100 * cell(ds, sc, OM[0], 'mm', dz).f1.values; h0p = 100 * cell(ds, sc, OM[0], 'pp', dz).f1.values
            for m in OM[1:]:
                xm = 100 * cell(ds, sc, m, 'mm', dz).f1.values; xp = 100 * cell(ds, sc, m, 'pp', dz).f1.values
                dm, dp = h0m - xm, h0p - xp
                pm_ = stats.ttest_1samp(dm, 0).pvalue; pp_ = stats.ttest_1samp(dp, 0).pvalue; pdd = stats.ttest_1samp(dp - dm, 0).pvalue
                rows.append(dict(arrangement=name, dataset=ds, partition=S[sc], comparison='Head sharing - ' + M[m],
                                 diff_masked=dm.mean(), p_masked=pm_, diff_padded=dp.mean(), p_padded=pp_,
                                 diff_of_diff=(dp - dm).mean(), diff_of_diff_sd=(dp - dm).std(ddof=1), p_diff_of_diff=pdd))
D = pd.DataFrame(rows); D.to_csv(out + '/method_differences.csv', index=False)
print('max |diff of diff| %.2f' % D.diff_of_diff.abs().max(), 'p<0.05:', int((D.p_diff_of_diff < .05).sum()), 'of', len(D),
      'min p %.4f' % D.p_diff_of_diff.min(), 'Bonferroni thr %.4f' % (.05 / len(D)),
      'sig flips:', int(((D.p_masked < .05) != (D.p_padded < .05)).sum()), 'sign flips:', int((np.sign(D.diff_masked) != np.sign(D.diff_padded)).sum()))
