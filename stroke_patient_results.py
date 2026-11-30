"""
How does the model do on the actual stroke patients in brain_stroke.csv?

Honest (out-of-fold) predictions: each patient is scored by a model that never saw them, with the
cut-off chosen on that model's training data (recall >= 0.80). Also shows the score the Flutter app
(final model, trained on everyone) gives each patient, for checking the app.

Outputs (in --out_dir):
  stroke_patients_predictions.csv   every stroke patient: inputs, scores, YES/NO, caught/missed
  stroke_patients_summary.png       detection rate by age group + score distribution
Run: python stroke_patient_results.py --csv brain_stroke.csv
"""
import argparse, os, warnings, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="brain_stroke.csv")
ap.add_argument("--target_sens", type=float, default=0.80)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out_dir", default="stroke_patient_results")
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

df = pd.read_csv(a.csv)
y = df["stroke"].astype(int).values
NUM = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
CAT = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
X = df[NUM + CAT]


def make():
    pre = ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), NUM),
        ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                        ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)])
    return Pipeline([("p", pre), ("m", LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000))])


def pick_threshold(p, yy, target):
    for th in np.unique(np.round(p, 4))[::-1]:
        if ((p >= th) & (yy == 1)).sum() / max((yy == 1).sum(), 1) >= target:
            return th
    return p.min()


# out-of-fold scores and decisions
oof_p, oof_th = np.zeros(len(y)), np.zeros(len(y))
inner = StratifiedKFold(5, shuffle=True, random_state=a.seed)
for tr, te in StratifiedKFold(5, shuffle=True, random_state=a.seed).split(X, y):
    pipe = make().fit(X.iloc[tr], y[tr])
    oof_p[te] = pipe.predict_proba(X.iloc[te])[:, 1]
    oof_th[te] = pick_threshold(cross_val_predict(make(), X.iloc[tr], y[tr], cv=inner, method="predict_proba")[:, 1], y[tr], a.target_sens)
oof_yes = oof_p >= oof_th

# what the app's final model shows (trained on everyone, so optimistic for these patients)
final = make().fit(X, y)
app_th = pick_threshold(cross_val_predict(make(), X, y, cv=inner, method="predict_proba")[:, 1], y, a.target_sens)
app_p = final.predict_proba(X)[:, 1]

res = df.copy()
res["score_cv"] = oof_p.round(3); res["cutoff_cv"] = oof_th.round(3)
res["prediction_cv"] = np.where(oof_yes, "Stroke: YES", "Stroke: NO")
res["score_app"] = app_p.round(3); res["prediction_app"] = np.where(app_p >= app_th, "Stroke: YES", "Stroke: NO")
sp = res[y == 1].copy()
sp["result"] = np.where(sp["prediction_cv"] == "Stroke: YES", "Caught", "Missed")
sp.sort_values("score_cv", ascending=False).to_csv(os.path.join(a.out_dir, "stroke_patients_predictions.csv"), index_label="row")

n, caught = len(sp), (sp["result"] == "Caught").sum()
print(f"Stroke patients: {n}")
print(f"Caught (predicted YES): {caught} ({caught/n:.1%})   Missed (predicted NO): {n-caught} ({(n-caught)/n:.1%})")
print(f"False alarms among the {int((y==0).sum())} non-stroke patients: {int(oof_yes[y==0].sum())} ({oof_yes[y==0].mean():.1%})")
print(f"App (final model, cut-off {app_th:.3f}) flags {(sp['prediction_app']=='Stroke: YES').sum()} of {n} stroke patients")

bins = [0, 40, 50, 60, 70, 83]; lab = ["<40", "40-49", "50-59", "60-69", "70+"]
sp["age_group"] = pd.cut(sp["age"], bins, labels=lab, right=False)
by_age = sp.groupby("age_group", observed=False).agg(patients=("result", "size"), caught=("result", lambda s: (s == "Caught").sum()))
by_age["detection_rate"] = (by_age["caught"] / by_age["patients"].replace(0, np.nan)).round(3)
print("\nDetection by age group:\n" + by_age.to_string())

cmp = sp.groupby("result").agg(patients=("age", "size"), mean_age=("age", "mean"), hypertension=("hypertension", "mean"),
                               heart_disease=("heart_disease", "mean"), mean_glucose=("avg_glucose_level", "mean"),
                               mean_bmi=("bmi", "mean")).round(2)
print("\nCaught vs missed stroke patients (means; hypertension/heart disease = share of patients):\n" + cmp.to_string())
by_age.to_csv(os.path.join(a.out_dir, "detection_by_age.csv")); cmp.to_csv(os.path.join(a.out_dir, "caught_vs_missed.csv"))

# figure
INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e6e5e0"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "font.size": 10})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
a1.bar(lab, by_age["patients"], color="#d6d5cf", width=0.7, label="Stroke patients")
a1.bar(lab, by_age["caught"], color="#2a78d6", width=0.7, label="Caught by model")
for i, r in enumerate(by_age.itertuples()):
    if r.patients:
        a1.text(i, r.patients + 2, f"{r.caught}/{r.patients}\n({r.caught / r.patients:.0%})", ha="center", fontsize=9, color=INK)
a1.set_ylim(0, by_age["patients"].max() * 1.25); a1.set_xlabel("Age group"); a1.set_ylabel("Patients")
a1.set_title(f"Stroke patients caught: {caught}/{n} ({caught/n:.0%})", loc="left"); a1.legend(frameon=False, loc="upper left")
a1.yaxis.grid(True, color=GRID); a1.set_axisbelow(True)
b = np.linspace(0, 1, 26)
a2.hist(oof_p[y == 0], bins=b, density=True, alpha=0.75, color="#8a8a85", label=f"No stroke (n={int((y==0).sum())})")
a2.hist(oof_p[y == 1], bins=b, density=True, alpha=0.75, color="#e34948", label=f"Stroke (n={n})")
a2.axvline(np.median(oof_th), color=INK, ls="--", lw=1.2); a2.text(np.median(oof_th) + 0.01, a2.get_ylim()[1] * 0.55, "cut-off", color=INK, fontsize=9)
a2.set_xlabel("Model risk score (out-of-fold)"); a2.set_ylabel("Density")
a2.set_title("Risk scores: stroke vs no-stroke patients", loc="left"); a2.legend(frameon=False, loc="upper center")
plt.tight_layout(); fig.savefig(os.path.join(a.out_dir, "stroke_patients_summary.png"), dpi=150); plt.close(fig)

print("\nLowest-scoring stroke patients (hardest cases):")
print(sp.sort_values("score_cv")[["age", "gender", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "smoking_status", "score_cv", "result"]].head(8).to_string())
print(f"\nSaved to {a.out_dir}/")
