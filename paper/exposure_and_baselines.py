"""Model-free checks that need only the session files.
usage: exposure_and_baselines.py <HDFS sessions.parquet> <BGL sessions.parquet> <out dir>
Writes exposure_by_window.csv (Table 7) and hdfs_baselines.txt (frequency rule, short-session bound, length-only detector)."""
import sys, numpy as np, pandas as pd
hdfs_pq, bgl_pq, out = sys.argv[1:4]
rows = []
for ds, pq in [('HDFS', hdfs_pq), ('BGL', bgl_pq)]:
    df = pd.read_parquet(pq, columns=['label', 'split', 'length']); df['split'] = df['split'].astype(str)
    te = df[df.split == 'test']; tr = df[(df.split == 'train') & (df.label == 0)]
    for W in [2, 3, 5, 8, 10, 12, 13, 15, 20, 30, 50]:
        a = int(((te.length <= W) & (te.label == 1)).sum()); n = int(((te.length <= W) & (te.label == 0)).sum()); t = int((tr.length <= W).sum())
        rows.append(dict(dataset=ds, W=W, T_W=t, A_W=a, N_W=n, anomalous_share_of_short_test=round(100 * a / max(a + n, 1), 2),
                         exposed=bool(t == 0 and n == 0 and a > 0), shortest_normal_training_session=int(tr.length.min())))
pd.DataFrame(rows).to_csv(out + '/exposure_by_window.csv', index=False)
df = pd.read_parquet(hdfs_pq); df['split'] = df['split'].astype(str)
tr = df[(df.split == 'train') & (df.label == 0)]; te = df[df.split == 'test'].copy()
freq = np.bincount(np.concatenate(tr.events.values), minlength=64).astype(float)
order = np.argsort(-freq, kind='stable'); rank = np.empty(len(freq), dtype=int); rank[order] = np.arange(len(freq)); rank[freq == 0] = 10000; rank[1] = 10000
g = 10                                                       # value selected on the validation set
te['rule'] = [rank[np.asarray(e)].max() >= g for e in te.events.values]
def prf(flag):
    tp = int((flag & (te.label == 1)).sum()); fp = int((flag & (te.label == 0)).sum()); fn = int((~flag & (te.label == 1)).sum())
    P = tp / max(tp + fp, 1); R = tp / (tp + fn); return f'TP {tp} FP {fp} FN {fn} | P {100*P:.2f} R {100*R:.2f} F1 {200*P*R/(P+R):.2f}'
sh = te[(te.length <= 10) & (te.label == 1)]
L = ['HDFS test set, frequency rule with g = 10',
     'rule, masked protocol            : ' + prf(te.rule),
     'rule, padding-inclusive (L <= 10): ' + prf(te.rule | (te.length <= 10)),
     'rule + short-session bound (L<13): ' + prf(te.rule | (te.length < 13)),
     'length only (L < 13)             : ' + prf(te.length < 13),
     f'short anomalous test sessions: {len(sh)}, flagged by the rule: {int(sh.rule.sum())}, not flagged: {int((~sh.rule).sum())}',
     'lengths of the short anomalous sessions that the rule does not flag: ' + str(sh[~sh.rule].length.value_counts().to_dict()),
     'lengths of all short anomalous test sessions: ' + str(sh.length.value_counts().sort_index().to_dict()),
     f'anomalous sessions with fewer than 10 events in the whole dataset: {int(((df.label == 1) & (df.length < 10)).sum())} of {int((df.label == 1).sum())}']
open(out + '/hdfs_baselines.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
