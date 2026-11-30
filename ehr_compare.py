"""
EHR-only stroke prediction on brain_stroke.csv: compare several models and save every results graph.

Models: Age-only baseline, Logistic regression, Random forest, Gradient boosting, K-nearest neighbours.
Evaluation (same for every model, all preprocessing fitted inside training folds):
  - Repeated stratified K-fold CV (default 5 x 10).
  - Operating threshold picked on TRAINING-fold out-of-fold predictions so recall >= target (default 0.80),
    then applied to the held-out fold -> accuracy, precision, recall, specificity, F1.
  - AUC, PR-AUC, Brier score per fold.

Graphs saved to --out_dir:
  01_metrics_bar.png          accuracy / precision / recall / specificity / F1 for every model
  02_auc_boxplot.png          ROC-AUC and PR-AUC spread across all CV folds
  03_roc_curves.png           ROC curves (out-of-fold predictions)
  04_pr_curves.png            precision-recall curves (out-of-fold predictions)
  05_calibration.png          calibration curves (out-of-fold predictions)
  06_confusion_matrices.png   confusion matrix per model (summed over folds, averaged per repeat)
  07_permutation_importance.png  feature importance (drop in AUC) for each multi-feature model
  08_logreg_coefficients.png  logistic-regression coefficients (final model)

Run:     python ehr_compare.py --csv brain_stroke.csv --out_dir ehr_results
Install: pip install scikit-learn pandas numpy matplotlib joblib
"""
import argparse, os, warnings, time
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix,
                             roc_curve, precision_recall_curve)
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


def prep(cols_num, cols_cat):
    t = []
    if cols_num: t.append(("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), cols_num))
    if cols_cat: t.append(("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                                          ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cols_cat))
    return ColumnTransformer(t)


def model(clf, cols_num=num, cols_cat=cat):
    return Pipeline([("p", prep(cols_num, cols_cat)), ("m", clf)])


def pick_threshold(p_train, y_train, target):
    """highest threshold whose recall on the training out-of-fold predictions is >= target"""
    ths = np.unique(np.round(p_train, 4))[::-1]
    for th in ths:
        if ((p_train >= th) & (y_train == 1)).sum() / max((y_train == 1).sum(), 1) >= target:
            return th
    return ths[-1]


S = a.seed
MODELS = {
    "Age only (LR)": (model(LogisticRegression(class_weight="balanced", max_iter=2000), ["age"], []), ["age"]),
    "Logistic regression": (model(LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000)), None),
    "Random forest": (model(RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                                                   class_weight="balanced_subsample", n_jobs=-1, random_state=S)), None),
    "Gradient boosting": (model(HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                               l2_regularization=1.0, class_weight="balanced",
                                                               random_state=S)), None),
    "KNN (k=50)": (model(KNeighborsClassifier(n_neighbors=50, weights="distance")), None),
}
# fixed categorical order (blue, orange, aqua, yellow); the age-only baseline is neutral gray
COLORS = {"Age only (LR)": "#8a8a85", "Logistic regression": "#2a78d6", "Random forest": "#eb6834",
          "Gradient boosting": "#1baf7a", "KNN (k=50)": "#eda100"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e6e5e0"
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})

cv = RepeatedStratifiedKFold(n_splits=a.folds, n_repeats=a.repeats, random_state=S)
inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=S)
KEYS = ["auc", "pr_auc", "brier", "acc", "ppv", "sens", "spec", "f1"]
raw, oof, cms, rows = {}, {}, {}, []

for name, (pipe, cols) in MODELS.items():
    t0 = time.time()
    Xm = X[cols] if cols else X
    res = {k: [] for k in KEYS}
    oof_sum, oof_n, cm_sum = np.zeros(len(y)), np.zeros(len(y)), np.zeros((2, 2))
    for tr, te in cv.split(Xm, y):
        pipe.fit(Xm.iloc[tr], y[tr])
        p = pipe.predict_proba(Xm.iloc[te])[:, 1]
        p_in = cross_val_predict(pipe, Xm.iloc[tr], y[tr], cv=inner, method="predict_proba")[:, 1]
        th = pick_threshold(p_in, y[tr], a.target_sens)
        cm = confusion_matrix(y[te], (p >= th).astype(int), labels=[0, 1]); cm_sum += cm
        tn, fp, fn, tp = cm.ravel()
        res["auc"].append(roc_auc_score(y[te], p)); res["pr_auc"].append(average_precision_score(y[te], p))
        res["brier"].append(brier_score_loss(y[te], p)); res["acc"].append((tp + tn) / len(te))
        res["ppv"].append(tp / max(tp + fp, 1)); res["sens"].append(tp / max(tp + fn, 1))
        res["spec"].append(tn / max(tn + fp, 1)); res["f1"].append(2 * tp / max(2 * tp + fp + fn, 1))
        oof_sum[te] += p; oof_n[te] += 1
    raw[name], oof[name], cms[name] = res, oof_sum / np.maximum(oof_n, 1), cm_sum / a.repeats
    rows.append({"model": name, **{k: f"{np.mean(v):.3f} +/- {np.std(v):.3f}" for k, v in res.items()}})
    print(f"  {name:22s} AUC={np.mean(res['auc']):.3f}  F1={np.mean(res['f1']):.3f}  ({time.time()-t0:.0f}s)")

out = pd.DataFrame(rows)
print(f"\n{a.folds}-fold x {a.repeats} repeats; threshold picked on training folds for recall >= {a.target_sens}\n")
print(out.rename(columns={"acc": "accuracy", "ppv": "precision", "sens": "recall", "spec": "specificity"}).to_string(index=False))
print(f"\nPR-AUC of a random model = {y.mean():.3f}; Brier of 'always predict the base rate' = {y.mean()*(1-y.mean()):.3f}")
out.to_csv(os.path.join(a.out_dir, "cv_results_all_models.csv"), index=False)

names = list(MODELS)
sub = f"{a.folds}-fold x {a.repeats} repeated CV, n={len(y)}, stroke rate {y.mean():.1%}"


def save(fig, fn):
    fig.savefig(os.path.join(a.out_dir, fn), dpi=150, bbox_inches="tight"); plt.close(fig); print("saved", fn)


# 01 metrics bar
mets = [("acc", "Accuracy"), ("ppv", "Precision"), ("sens", "Recall"), ("spec", "Specificity"), ("f1", "F1-score")]
fig, ax = plt.subplots(figsize=(11, 5)); w = 0.8 / len(names); xs = np.arange(len(mets))
for i, m in enumerate(names):
    mu = [np.mean(raw[m][k]) for k, _ in mets]; sd = [np.std(raw[m][k]) for k, _ in mets]
    bars = ax.bar(xs + (i - (len(names) - 1) / 2) * w, mu, w * 0.92, yerr=sd, capsize=2, label=m,
                  color=COLORS[m], error_kw={"elinewidth": 1, "ecolor": INK})
    for b, v, s in zip(bars, mu, sd):
        ax.text(b.get_x() + b.get_width() / 2, v + s + 0.015, f"{v:.2f}", ha="center", fontsize=7, color=INK)
ax.set_xticks(xs); ax.set_xticklabels([l for _, l in mets]); ax.set_ylim(0, 1.08); ax.set_ylabel("Score (mean ± SD over folds)")
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title(f"Classification metrics at threshold for recall ≥ {a.target_sens}\n{sub}", loc="left")
ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
save(fig, "01_metrics_bar.png")

# 02 AUC / PR-AUC boxplots
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, k, lab, ref in [(axs[0], "auc", "ROC-AUC", 0.5), (axs[1], "pr_auc", "PR-AUC", y.mean())]:
    bp = ax.boxplot([raw[m][k] for m in names], patch_artist=True, widths=0.6, medianprops={"color": INK})
    for patch, m in zip(bp["boxes"], names): patch.set_facecolor(COLORS[m]); patch.set_alpha(0.85)
    ax.axhline(ref, ls="--", color=MUTED, lw=1); ax.text(len(names) + 0.4, ref, "chance", va="bottom", ha="right", color=MUTED, fontsize=8)
    ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels([n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_title(f"{lab} across {a.folds * a.repeats} folds", loc="left"); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, "02_auc_boxplot.png")

# 03 ROC and 04 PR curves (pooled out-of-fold predictions)
fig, ax = plt.subplots(figsize=(6, 6))
for m in names:
    fpr, tpr, _ = roc_curve(y, oof[m]); ax.plot(fpr, tpr, lw=2, color=COLORS[m], label=f"{m} (AUC {roc_auc_score(y, oof[m]):.3f})")
ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1)
ax.set_xlabel("False positive rate (1 − specificity)"); ax.set_ylabel("True positive rate (recall)")
ax.set_title("ROC curves (out-of-fold)", loc="left"); ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, "03_roc_curves.png")

fig, ax = plt.subplots(figsize=(6, 6))
for m in names:
    pr, rc, _ = precision_recall_curve(y, oof[m]); ax.plot(rc, pr, lw=2, color=COLORS[m], label=f"{m} (AP {average_precision_score(y, oof[m]):.3f})")
ax.axhline(y.mean(), ls="--", color=MUTED, lw=1); ax.text(0.99, y.mean() + 0.01, f"chance = {y.mean():.3f}", ha="right", color=MUTED, fontsize=8)
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1)
ax.set_title("Precision-recall curves (out-of-fold)", loc="left"); ax.legend(frameon=False, loc="upper right", fontsize=8)
ax.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, "04_pr_curves.png")

# 05 calibration
fig, ax = plt.subplots(figsize=(6, 6))
for m in names:
    fo, mp = calibration_curve(y, oof[m], n_bins=8, strategy="quantile")
    ax.plot(mp, fo, marker="o", ms=5, lw=2, color=COLORS[m], label=f"{m} (Brier {brier_score_loss(y, oof[m]):.3f})")
ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="Perfect calibration")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed stroke rate")
ax.set_title("Calibration (out-of-fold, quantile bins)", loc="left"); ax.legend(frameon=False, loc="upper left", fontsize=8)
ax.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, "05_calibration.png")

# 06 confusion matrices
fig, axs = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.4))
for ax, m in zip(axs, names):
    cm = cms[m]; ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            frac = cm[i, j] / cm[i].sum()
            ax.text(j, i, f"{cm[i, j]:.0f}\n({frac:.0%})", ha="center", va="center", fontsize=9,
                    color="white" if frac > 0.55 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No stroke", "Stroke"]); ax.set_yticks([0, 1]); ax.set_yticklabels([])
    ax.set_xlabel("Predicted"); ax.set_title(m, fontsize=10, loc="left")
axs[0].set_yticklabels(["No stroke", "Stroke"]); axs[0].set_ylabel("Actual")
fig.suptitle(f"Confusion matrices (counts per full pass of the data; row %), threshold for recall ≥ {a.target_sens}",
             x=0.01, ha="left", fontweight="bold")
save(fig, "06_confusion_matrices.png")

# 07 permutation importance (held-out folds of one 5-fold pass) for the multi-feature models
imp_models = [m for m in names if MODELS[m][1] is None]
imp_tab = {}
for m in imp_models:
    pipe = MODELS[m][0]; imps = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=S).split(X, y):
        pipe.fit(X.iloc[tr], y[tr])
        imps.append(permutation_importance(pipe, X.iloc[te], y[te], scoring="roc_auc", n_repeats=10,
                                           random_state=S, n_jobs=-1).importances_mean)
    imp_tab[m] = np.mean(imps, axis=0)
imp_df = pd.DataFrame(imp_tab, index=X.columns)
imp_df = imp_df.loc[imp_df.mean(axis=1).sort_values().index]
imp_df.round(4).to_csv(os.path.join(a.out_dir, "permutation_importance_all_models.csv"))
fig, ax = plt.subplots(figsize=(9, 6)); h = 0.8 / len(imp_models); ys = np.arange(len(imp_df))
for i, m in enumerate(imp_models):
    ax.barh(ys + (i - (len(imp_models) - 1) / 2) * h, imp_df[m], h * 0.9, color=COLORS[m], label=m)
ax.set_yticks(ys); ax.set_yticklabels(imp_df.index); ax.axvline(0, color=MUTED, lw=1)
ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled"); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_title("Permutation feature importance (held-out folds)", loc="left"); ax.legend(frameon=False, loc="lower right")
save(fig, "07_permutation_importance.png")

# 08 final logistic regression: coefficients + saved models
final = {}
for m in names:
    pipe, cols = MODELS[m]; pipe.fit(X[cols] if cols else X, y); final[m] = pipe
joblib.dump(final, os.path.join(a.out_dir, "final_models.joblib"))
lr = final["Logistic regression"]
coef = pd.Series(lr.named_steps["m"].coef_[0], index=lr.named_steps["p"].get_feature_names_out())
coef.index = [c.split("__", 1)[1] for c in coef.index]
coef.sort_values(key=np.abs, ascending=False).round(3).to_csv(os.path.join(a.out_dir, "logreg_coefficients.csv"), header=["coef"])
coef = coef.reindex(coef.abs().sort_values().index)
fig, ax = plt.subplots(figsize=(8, 6.5))
ax.barh(coef.index, coef.values, color=[COLORS["Logistic regression"] if v > 0 else "#eb6834" for v in coef.values])
ax.axvline(0, color=MUTED, lw=1); ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_xlabel("Coefficient (log-odds per SD / vs. other categories)")
ax.set_title("Logistic regression coefficients (final model)\nblue = raises stroke risk, orange = lowers it", loc="left")
save(fig, "08_logreg_coefficients.png")

print(f"\nAll results saved to {a.out_dir}/")
