"""
Step 1 (final): EHR-only stroke model on brain_stroke.csv.

What it does (all preprocessing fitted inside training folds, patient = row so no row leakage):
  1. Repeated stratified CV of logistic regression (and age-only baseline).
  2. Operating threshold chosen on TRAINING-fold out-of-fold predictions (target sensitivity),
     then applied to the held-out fold -> honest sensitivity / specificity / precision at that threshold.
  3. Calibration (Brier score + 5-bin table) from out-of-fold predictions.
  4. Permutation importance on held-out folds (+ logistic coefficients on the final model).
  5. Optional SHAP summary if the 'shap' package is installed (pip install shap).
  6. Fits the final model on all rows and saves it (joblib) with a results CSV.

Run:  python ehr_final.py --csv brain_stroke.csv --out_dir ehr_results
Install: pip install scikit-learn pandas numpy joblib   (optional: shap matplotlib)
"""
import argparse, os, warnings
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="brain_stroke.csv")
ap.add_argument("--label", default="stroke")
ap.add_argument("--target_sens", type=float, default=0.80)
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--repeats", type=int, default=10)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out_dir", default="ehr_results")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

df = pd.read_csv(a.csv)
y = df[a.label].astype(int).values
X = df.drop(columns=[a.label])
num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
cat = [c for c in X.columns if c not in num]
print(f"rows={len(df)} positives={y.sum()} ({y.mean():.1%})")

def make(cols_num, cols_cat):
    t = []
    if cols_num: t.append(("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), cols_num))
    if cols_cat: t.append(("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                                          ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cols_cat))
    return Pipeline([("p", ColumnTransformer(t)), ("m", LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000))])

def pick_threshold(p_train, y_train, target):
    """highest threshold whose sensitivity on the training OOF predictions is >= target"""
    ths = np.unique(np.round(p_train, 4))[::-1]
    for th in ths:
        if ((p_train >= th) & (y_train == 1)).sum() / max((y_train == 1).sum(), 1) >= target:
            return th
    return ths[-1]

variants = {"Age only": (make(["age"], []), ["age"]), "Logistic regression (all)": (make(num, cat), None)}
cv = RepeatedStratifiedKFold(n_splits=a.folds, n_repeats=a.repeats, random_state=a.seed)
inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=a.seed)
rows, oof_store, raw_store = [], {}, {}
for name, (pipe, cols) in variants.items():
    Xm = X[cols] if cols else X
    res = {k: [] for k in ["auc", "pr_auc", "brier", "sens", "spec", "ppv", "acc", "f1"]}
    oof_sum, oof_n = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in cv.split(Xm, y):
        pipe.fit(Xm.iloc[tr], y[tr])
        p = pipe.predict_proba(Xm.iloc[te])[:, 1]
        p_in = cross_val_predict(pipe, Xm.iloc[tr], y[tr], cv=inner, method="predict_proba")[:, 1]
        th = pick_threshold(p_in, y[tr], a.target_sens)
        pred = (p >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
        res["auc"].append(roc_auc_score(y[te], p)); res["pr_auc"].append(average_precision_score(y[te], p))
        res["brier"].append(brier_score_loss(y[te], p))
        res["sens"].append(tp / max(tp + fn, 1)); res["spec"].append(tn / max(tn + fp, 1)); res["ppv"].append(tp / max(tp + fp, 1))
        res["acc"].append((tp + tn) / len(te)); res["f1"].append(2 * tp / max(2 * tp + fp + fn, 1))
        oof_sum[te] += p; oof_n[te] += 1
    oof_store[name] = oof_sum / np.maximum(oof_n, 1)
    raw_store[name] = res
    f = lambda v: f"{np.mean(v):.3f} +/- {np.std(v):.3f}"
    rows.append({"model": name, **{k: f(v) for k, v in res.items()}})

out = pd.DataFrame(rows)
print(f"\n{a.folds}-fold x {a.repeats} repeats; threshold picked on training folds for sensitivity >= {a.target_sens}\n")
print(out.to_string(index=False))
print(f"\nPR-AUC of a random model = {y.mean():.3f}; Brier of 'always predict the base rate' = {y.mean()*(1-y.mean()):.3f}")
out.to_csv(os.path.join(a.out_dir, "ehr_cv_results.csv"), index=False)

# bar chart: accuracy, precision, recall, F1 (mean +/- SD over all CV folds)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
mets = [("acc", "Accuracy"), ("ppv", "Precision"), ("sens", "Recall"), ("f1", "F1-score")]
models = list(raw_store.keys()); colors = ["#9aa5b1", "#2a6fdb"]
fig, ax = plt.subplots(figsize=(8, 4.8)); w = 0.36; xs = np.arange(len(mets))
for i, m in enumerate(models):
    means = [np.mean(raw_store[m][k]) for k, _ in mets]; sds = [np.std(raw_store[m][k]) for k, _ in mets]
    bars = ax.bar(xs + (i - 0.5) * w, means, w, yerr=sds, capsize=4, label=m, color=colors[i % 2])
    for b, v, s in zip(bars, means, sds):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 0.02, f"{v:.2f}", ha="center", fontsize=9)
ax.set_xticks(xs); ax.set_xticklabels([l for _, l in mets]); ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
ax.set_title(f"Stroke prediction, {a.folds}-fold x {a.repeats} CV (threshold for recall >= {a.target_sens})")
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, loc="upper right")
plt.tight_layout(); plt.savefig(os.path.join(a.out_dir, "ehr_metrics_bar.png"), dpi=150); plt.close()
print("\nMetrics chart saved: ehr_metrics_bar.png")

# calibration table (out-of-fold, logistic regression)
p_oof = oof_store["Logistic regression (all)"]
bins = pd.qcut(p_oof, 5, duplicates="drop")
cal = pd.DataFrame({"p": p_oof, "y": y, "bin": bins}).groupby("bin", observed=True).agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"), n=("y", "size")).round(3)
print("\nCalibration (out-of-fold quintiles). The model uses class_weight='balanced', so predicted probabilities are inflated vs. real risk; use them for ranking, not as absolute risk.")
print(cal.to_string())
cal.to_csv(os.path.join(a.out_dir, "ehr_calibration.csv"))

# permutation importance, held-out folds of one repeat
pipe = variants["Logistic regression (all)"][0]
imps = []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=a.seed).split(X, y):
    pipe.fit(X.iloc[tr], y[tr])
    r = permutation_importance(pipe, X.iloc[te], y[te], scoring="roc_auc", n_repeats=20, random_state=a.seed)
    imps.append(r.importances_mean)
imp = pd.Series(np.mean(imps, axis=0), index=X.columns).sort_values(ascending=False).round(4)
print("\nPermutation importance (drop in AUC when the column is shuffled, held-out folds):")
print(imp.to_string())
imp.to_csv(os.path.join(a.out_dir, "ehr_permutation_importance.csv"), header=["auc_drop"])

# final model on all rows
pipe.fit(X, y)
joblib.dump(pipe, os.path.join(a.out_dir, "ehr_logreg_final.joblib"))
names = pipe.named_steps["p"].get_feature_names_out()
coef = pd.Series(pipe.named_steps["m"].coef_[0], index=names).sort_values(key=np.abs, ascending=False).round(3)
print("\nFinal logistic-regression coefficients (standardised inputs; top 8):\n" + coef.head(8).to_string())
coef.to_csv(os.path.join(a.out_dir, "ehr_coefficients.csv"), header=["coef"])

try:
    import shap, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Xt = pipe.named_steps["p"].transform(X)
    ex = shap.LinearExplainer(pipe.named_steps["m"], Xt)
    sv = ex.shap_values(Xt)
    shap.summary_plot(sv, Xt, feature_names=names, show=False)
    plt.tight_layout(); plt.savefig(os.path.join(a.out_dir, "ehr_shap_summary.png"), dpi=150)
    print("\nSHAP summary saved.")
except Exception as e:
    print(f"\nSHAP skipped ({type(e).__name__}); run 'pip install shap matplotlib' and re-run to get the plot.")
print(f"\nSaved results to {a.out_dir}/")