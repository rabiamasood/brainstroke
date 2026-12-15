"""Confidence intervals and stage comparisons from the predictions saved by nested_predictions.py.

Usage:  python stage_statistics.py pred_all.csv [output.csv]
  * AUC: mean over the 25 outer folds. 95% CI: 2,000 patient-level bootstrap resamples (stratified by outcome).
  * Stage comparisons: corrected resampled t-test (Nadeau and Bengio, 2003) on the 25 paired folds,
    unadjusted and Holm-corrected for the seven comparisons.
  * Accuracy: at the threshold that matches the class ratio of the training fold (column pred_ratio).
"""
import sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

PAIRS = [("2", "1"), ("3", "1"), ("3", "2"), ("4", "3"), ("4b", "4"), ("5", "4"), ("5", "1")]


def fold_auc(p):
    return pd.Series({k: roc_auc_score(g.good, g.score) for k, g in p.groupby(["rep", "fold"])})


def bootstrap(p, n_boot=2000, seed=1):
    n = p.patient.max() + 1
    good = p.drop_duplicates("patient").set_index("patient").good.sort_index().values
    folds = []
    for _, g in p.groupby(["rep", "fold"]):
        a, b = g[g.good == 1], g[g.good == 0]
        d = a.score.values[:, None] - b.score.values[None]
        folds.append((a.patient.values, b.patient.values, (d > 0) + 0.5 * (d == 0)))
    rng, out = np.random.RandomState(seed), []
    for _ in range(n_boot):
        w = np.zeros(n)
        for c in (0, 1):
            i = np.where(good == c)[0]; np.add.at(w, rng.choice(i, len(i)), 1)
        v = [w[a] @ k @ w[b] / (w[a].sum() * w[b].sum()) for a, b, k in folds if w[a].sum() * w[b].sum()]
        out.append(np.mean(v))
    return np.percentile(out, [2.5, 97.5])


def corrected_t(d):
    j = len(d); se = np.sqrt(d.var(ddof=1) * (1 / j + 0.25)); q = stats.t.ppf(0.975, j - 1)   # test/train = 1/4
    return 2 * stats.t.sf(abs(d.mean() / se), j - 1), d.mean() - q * se, d.mean() + q * se


if __name__ == "__main__":
    p = pd.read_csv(sys.argv[1], dtype={"stage": str}); rows, auc = [], {}
    for s, g in p.groupby("stage"):
        auc[s] = fold_auc(g); lo, hi = bootstrap(g)
        acc = np.mean([(f.good == f.pred_ratio).mean() for _, f in g.groupby(["rep", "fold"])])
        rows.append(dict(item=f"stage {s}", value=auc[s].mean(), ci_low=lo, ci_high=hi, accuracy=acc))
    pairs = [(a, b) for a, b in PAIRS if a in auc and b in auc]; res = [corrected_t(auc[a] - auc[b]) for a, b in pairs]
    pv = np.array([r[0] for r in res]); holm, m = np.empty(len(pv)), 0
    for k, i in enumerate(np.argsort(pv)):
        m = max(m, min(1, pv[i] * (len(pv) - k))); holm[i] = m
    for (a, b), (pr, lo, hi), h in zip(pairs, res, holm):
        rows.append(dict(item=f"stage {a} minus stage {b}", value=(auc[a] - auc[b]).mean(), ci_low=lo, ci_high=hi, p=pr, p_holm=h))
    out = pd.DataFrame(rows).round(4); print(out.to_string(index=False))
    if len(sys.argv) > 2:
        out.to_csv(sys.argv[2], index=False)
