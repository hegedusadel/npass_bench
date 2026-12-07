"""Per-infant score normalisation, evaluated leave-one-subject-out.

    python tools/norm_eval.py runs/<run>/scores.csv
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.metrics import roc_auc, otsu_threshold, binary_report

s = pd.read_csv(sys.argv[1]); s = s[s.label.isin(['pain', 'calm'])].copy()
SUBS = ['0AA1', '20EN', 'DAA1', 'LAA1']
s = s[s.subject.isin(SUBS + ['QAA1'])]

def zscore(df):  # label-free: each infant's own score distribution
    g = df.groupby(['config_id', 'subject'])['p_pain']
    return (df['p_pain'] - g.transform('mean')) / g.transform('std').replace(0, np.nan)

def baseline(df, n=5):  # first n calm clips of the infant = its own resting level (removed from test)
    out = df.copy(); out['p_norm'] = np.nan; keep = np.ones(len(df), bool)
    for (c, sub), g in df.groupby(['config_id', 'subject']):
        calm = g[g.label == 'calm'].sort_values(['segment_id', 'clip_idx'])
        if len(calm) < n + 2:
            continue
        base = calm.head(n)
        mu, sd = base.p_pain.mean(), max(base.p_pain.std(), 1e-3)
        out.loc[g.index, 'p_norm'] = (g.p_pain - mu) / sd
        keep[df.index.get_indexer(base.index)] = False
    return out['p_norm'], keep

s['z'] = zscore(s)
s['b'], keep_b = baseline(s)

def loso(flt, col, thr_mode, mask=None):
    df = s if mask is None else s[mask]
    rows = []
    for h in SUBS:
        tr, te = df[df.subject != h], df[df.subject == h]
        cands = [c for c in df.config_id.unique() if flt(c)]
        best = max(cands, key=lambda c: roc_auc(tr[tr.config_id == c].label == 'pain', tr[tr.config_id == c][col]))
        t = te[te.config_id == best]
        if thr_mode == 'otsu_train':
            thr = otsu_threshold(tr[tr.config_id == best][col])
        elif thr_mode == 'otsu_self':  # label-free threshold on the infant's own scores
            thr = otsu_threshold(t[col])
        else:
            thr = 0.0
        r = binary_report(t.label == 'pain', t[col] >= thr)
        rows.append((roc_auc(t.label == 'pain', t[col]), r['balanced_acc'], 1 - r['specificity'], r['recall']))
    a = np.array(rows, float)
    return np.round(np.nanmean(a, 0), 2), np.round(a[:, 1], 2)

fams = {'CLIP': lambda c: c.startswith('clip|'), 'X-CLIP': lambda c: c.startswith('xclip'), 'önlab': lambda c: c.startswith('clip_legacy')}
variants = [
    ('nyers pontszám, Otsu a többi babán', 'p_pain', 'otsu_train', None),
    ('nyers pontszám, Otsu a saját videón', 'p_pain', 'otsu_self', None),
    ('z-score babánként, küszöb 0', 'z', 'zero', None),
    ('z-score babánként, Otsu a többi babán', 'z', 'otsu_train', None),
    ('alapszint (első 5 nyugodt klip), Otsu a többi babán', 'b', 'otsu_train', keep_b),
]
print('módszer | változat | AUC, bal.acc, téves riasztás, recall (átlag 4 babán) | bal.acc babánként 0AA1,20EN,DAA1,LAA1')
for fn, flt in fams.items():
    for name, col, mode, mask in variants:
        m, per = loso(flt, col, mode, mask)
        print(f'{fn:7s}| {name:52s}| {m} | {per}')
