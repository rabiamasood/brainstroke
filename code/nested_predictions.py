"""Nested cross-validation as in improve_v2.py (--nested-only --tune), saving every held-out prediction.

Usage:  python nested_predictions.py <folder with fused_clinical_ct.csv> <all|1> <stages> <tag>
Example: python nested_predictions.py D:\\Rabia_phd\\outputs all 1,2,3,4,4b,5 all
         python nested_predictions.py D:\\Rabia_phd\\outputs 1   1,2,3,4,4b,5 c1
Writes pred_<tag>.csv next to that folder. The file holds patient outcomes: do not publish it.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["OMP_NUM_THREADS"] = "1"
D, centre, stages, tag = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
sys.argv = ["improve_v2.py", D, "--nested-only", "--tune"] + (["--centre", centre] if centre != "all" else [])
import numpy as np, pandas as pd, improve_v2 as iv
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
y, mrs, df = iv.y, iv.mrs, iv.df; idx = np.arange(len(y)); rows = []
for st, cols in iv.STAGES.items():
    if st.split()[0] not in stages: continue
    for r in range(5):
        for k, (otr, ote) in enumerate(StratifiedKFold(5, shuffle=True, random_state=100 + r).split(idx, y)):
            best, ba, bi = None, -1, None
            for m, f in iv.MODELS.items():
                inner = iv.cv_scores(cols, f, otr, 2, seed0=200); a = np.mean([roc_auc_score(y[otr], s) for s in inner])
                if a > ba: best, ba, bi = m, a, inner
            f = iv.MODELS[best](cols, df.loc[otr, cols], y[otr], mrs[otr]); s_te, s_tr = f(df.loc[ote, cols]), f(df.loc[otr, cols])
            pp = (s_te >= np.quantile(s_tr, 1 - y[otr].mean())).astype(int); sh = np.linspace(.30, .90, 61)
            acc = [np.mean([accuracy_score(y[otr], (si >= np.quantile(si, 1 - q)).astype(int)) for si in bi]) for q in sh]
            pt = (s_te >= np.quantile(s_tr, 1 - sh[int(np.argmax(acc))])).astype(int)
            for i, s, a1, a2 in zip(ote, s_te, pp, pt): rows.append((st.split()[0], r, k, int(i), int(y[i]), s, a1, a2, best))
    print("done", tag, st, flush=True)
pd.DataFrame(rows, columns="stage rep fold patient good score pred_ratio pred_acc model".split()).to_csv(os.path.join(os.path.dirname(D), f"pred_{tag}.csv"), index=False)
