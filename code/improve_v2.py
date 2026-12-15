"""Model improvement experiments for the ISLES'24 stroke twin (3-month mRS 0-2 vs 3-6).

Usage:  python improve_v2.py D:\\Rabia\\outputs                         (exploratory CV + nested CV)
        python improve_v2.py D:\\Rabia\\outputs --nested-only           (nested CV only)
        python improve_v2.py D:\\Rabia\\outputs --nested-only --centre 1 (centre 1 only, complete variables)
        add --fast to any of these to leave CatBoost out (about 10x faster)
        add --tune for a wider grid of regularisation strengths (logistic C, ridge alpha)
        add --only 1,1b to run only those stages (first word of the stage name)
If perfusion_features.csv (from perfusion_features.py) is in the same folder, it is merged automatically.
Reads fused_clinical_ct.csv (+ segmentation/oof_predictions.csv if present).
Writes improve_v2_results.csv next to the input.

What it adds over the earlier scripts:
  1. Time columns fixed: values are seconds (HH:MM:SS parsed to seconds) -> minutes.
  2. Informative-missingness flags: TICI missing = no thrombectomy; 24h scores missing.
  3. Log transforms for skewed labs and infarct volume.
  4. Compact clinical feature set (small n favours fewer features).
  5. Ordinal model: regress full mRS 0-6, use the predicted score as risk.
  6. Soft-vote ensemble (logistic + CatBoost + ordinal ridge, rank-averaged).
  7. Nested CV for the final honest estimate (model choice made inside each outer fold).
  8. Lab values capped at the 1st/99th percentile of the training fold (Winsor).
  9. "Acc(tuned thr)": decision threshold chosen to maximise accuracy in the inner folds only.
 10. Image embeddings are harmonised per centre (SiteStd) before PCA, so they cannot encode the scanner/centre.
     PCA components: 2 by default (--pca 8 to change); 2 worked best in a sensitivity check on 2/4/8/16/32.
"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score, recall_score, precision_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
try:
    from catboost import CatBoostClassifier
except ImportError:                      # pip install catboost  (falls back to scikit-learn if missing)
    from sklearn.ensemble import HistGradientBoostingClassifier
    class CatBoostClassifier(HistGradientBoostingClassifier):
        def __init__(self, iterations=300, depth=3, learning_rate=0.03, l2_leaf_reg=8,
                     auto_class_weights="Balanced", verbose=0, random_seed=0):
            self.iterations, self.depth, self.l2_leaf_reg = iterations, depth, l2_leaf_reg
            self.auto_class_weights, self.verbose, self.random_seed = auto_class_weights, verbose, random_seed
            super().__init__(max_iter=iterations, max_depth=depth, learning_rate=learning_rate,
                             l2_regularization=l2_leaf_reg, class_weight="balanced", random_state=random_seed)
    print("catboost not installed - using scikit-learn HistGradientBoosting instead")
warnings.filterwarnings("ignore")

def _find_base():
    """Folder holding fused_clinical_ct.csv: the first argument, else ./outputs next to this script, else here."""
    here = os.path.dirname(os.path.abspath(__file__))
    skip = {sys.argv[sys.argv.index(f) + 1] for f in ("--centre", "--pca", "--only") if f in sys.argv[:-1]}
    args = [a for a in sys.argv[1:] if not a.startswith("--") and a not in skip]
    for cand in ([args[0]] if args else []) + [os.path.join(here, "outputs"), here, os.getcwd()]:
        if os.path.isfile(os.path.join(cand, "fused_clinical_ct.csv")):
            return cand
    sys.exit("fused_clinical_ct.csv not found. Run:  python improve_v2.py D:\\Rabia_phd\\outputs")

base = _find_base()
print("data folder:", base)
df = pd.read_csv(os.path.join(base, "fused_clinical_ct.csv"))
df = df[df["mRS 3 months"].notna()].reset_index(drop=True)
if "--centre" in sys.argv:                  # e.g. --centre 1 : analyse one centre only (complete variables)
    _c = float(sys.argv[sys.argv.index("--centre") + 1])
    df = df[df["Center"] == _c].reset_index(drop=True)
    print(f"single-centre analysis: Center == {_c:g}")
mrs = df["mRS 3 months"].astype(float).values
y = (mrs <= 2).astype(int)

# 1. time units: the OLD data_loader stored HH:MM:SS as seconds; the fixed one stores minutes.
#    Detect: median door-to-groin above 300 means seconds (5 h door-to-groin is not plausible).
_dg = pd.to_numeric(df.get("Door to groin_min"), errors="coerce")
TIME_DIV = 60.0 if (_dg is not None and _dg.median() > 300) else 1.0
print("time columns in", "seconds -> converting to minutes" if TIME_DIV == 60 else "minutes already")
for c in [c for c in df.columns if c.endswith("_min")]:
    v = pd.to_numeric(df[c], errors="coerce").astype(float) / TIME_DIV
    cap = 7 * 24 * 60 if ("Onset" in c or "Alert" in c) else 24 * 60
    df[c] = np.where((v < 0) | (v > cap), np.nan, v)

# 2. missingness flags (informative in this data)
df["EVT_done"] = df["tici_encoded"].notna().astype(float)
df["tici_or_0"] = df["tici_encoded"].fillna(-1)          # -1 = no thrombectomy
df["has_24h_scores"] = df["NIHSS 24h"].notna().astype(float)
# 3. transforms
for c in ["CRP", "Glucose", "Leucocytes"]:
    df[f"log_{c}"] = np.log1p(pd.to_numeric(df[c], errors="coerce").clip(lower=0))
df["log_vol"] = np.log1p(df["final_infarct_volume_ml"])
df["d_NIHSS_24"] = df["NIHSS 24h"] - df["NIHSS at admission"]
df["has_discharge"] = df["mRS discharge"].notna().astype(float)

ADM_FULL = ["Center", "Age", "sex_encoded", "Atrial fibrillation", "Hypertension", "Diabetes", "Hyperlipidemia",
            "Anticoagulation", "Lipid lowering drugs", "PAIs", "Glucose", "Leucocytes", "CRP", "INR", "Wake-up",
            "Referral", "NIHSS at admission", "mRS at admission", "mRS premorbid", "Onset to door_min",
            "Door to imaging_min"]
ADM_COMPACT = ["Age", "sex_encoded", "mRS premorbid", "NIHSS at admission", "mRS at admission",
               "log_Glucose", "log_CRP", "log_Leucocytes", "INR", "Atrial fibrillation", "Diabetes", "Wake-up"]
# Centre 2 of ISLES'24 recorded no TICI, 24 h or discharge scores, so "missing" flags and the Center
# column mostly identify the centre (88% good outcomes) rather than the patient. They are left out.
POST = ["tici_encoded"]
H24 = ["NIHSS 24h", "mRS 24h", "d_NIHSS_24"]
FU = ["log_vol"]
EMB = [c for c in df.columns if c.startswith("ct_emb_")]

# optional: out-of-fold infarct volume predicted from admission CTP by nnU-Net (ctp_nnunet.py)
CTPV = []
_cv_path = os.path.join(base, "ctp_oof_volumes.csv")
if os.path.isfile(_cv_path):
    _cv = pd.read_csv(_cv_path)
    df = df.merge(_cv, on="subject_id", how="left")
    df["log_ctp_vol"] = np.log1p(df["ctp_pred_vol_ml"].clip(lower=0))
    CTPV = ["log_ctp_vol"]
    print(f"CTP-predicted infarct volumes merged for {int(df['log_ctp_vol'].notna().sum())} patients")

# optional: automatic lesion volume from the ISLES'22-trained nnU-Net (isles22_to_isles24_nnunet.py)
AUTO = []
_av_path = os.path.join(base, "auto_lesion_volumes_isles22model.csv")
if os.path.isfile(_av_path):
    _av = pd.read_csv(_av_path)
    df = df.merge(_av, on="subject_id", how="left")
    df["log_auto_vol"] = np.log1p(df["auto_lesion_vol_ml"].clip(lower=0))
    AUTO = ["log_auto_vol"]
    print(f"automatic lesion volumes merged for {int(df['log_auto_vol'].notna().sum())} patients")

# optional: out-of-fold fine-tuned CT embeddings from train_ct_encoder.py
FT = []
_ft_path = os.path.join(base, "ct_embeddings_finetuned_oof.csv")
if os.path.isfile(_ft_path):
    _ft = pd.read_csv(_ft_path)
    df = df.merge(_ft, on="subject_id", how="left")
    FT = [c for c in _ft.columns if c.startswith("ctft_emb_")]
    print(f"fine-tuned CT embeddings merged for {int(df[FT[0]].notna().sum())} patients")

# optional: NCCT embeddings from the encoder fine-tuned on AISD (train_ct_encoder_aisd.py)
AISDE = []
_ae_path = os.path.join(base, "ct_embeddings_aisd.csv")
if os.path.isfile(_ae_path):
    _ae = pd.read_csv(_ae_path)
    df = df.merge(_ae, on="subject_id", how="left")
    AISDE = [c for c in _ae.columns if c.startswith("ctaisd_emb_")]
    print(f"AISD-tuned CT embeddings merged for {int(df[AISDE[0]].notna().sum())} patients")

# optional: pre-stroke vascular risk score from a separate EHR dataset (ehr_risk_score.py; frozen model, no ISLES labels)
EHRR = []
_er_path = os.path.join(base, "ehr_risk_scores.csv")
if os.path.isfile(_er_path):
    df = df.merge(pd.read_csv(_er_path)[["subject_id", "ehr_risk_logit"]], on="subject_id", how="left")
    EHRR = ["ehr_risk_logit"]
    print(f"EHR risk score merged for {int(df['ehr_risk_logit'].notna().sum())} patients")

# optional: perfusion features from perfusion_features.py (admission-time imaging)
# the five admission perfusion features: core, penumbra, mismatch ratio, HIR, occlusion volume
PERF = []
try:
    pf = pd.read_csv(os.path.join(base, "perfusion_features.csv"))
    for c in ["core_ml", "penumbra_ml", "mismatch_ratio", "occlusion_ml"]:
        if c in pf.columns:
            pf[f"log_{c}"] = np.log1p(pf[c].clip(lower=0))
    keep = [c for c in ["log_core_ml", "log_penumbra_ml", "log_mismatch_ratio", "hir", "log_occlusion_ml"]
            if c in pf.columns]
    df = df.merge(pf[["subject_id"] + keep], on="subject_id", how="left")
    # a feature missing in many patients (or only in one centre) would act as a centre proxy -> drop it
    for c in list(keep):
        have = df.groupby("Center")[c].apply(lambda v: v.notna().mean()) if "Center" in df else df[c].notna().mean()
        if np.min(have) < 0.8:
            print(f"  dropping {c}: available for only {np.round(np.atleast_1d(have), 2)} of patients per centre")
            keep.remove(c)
    PERF = keep
    print("perfusion features merged:", PERF)
except FileNotFoundError:
    print("perfusion_features.csv not found - running without perfusion features")

STAGES = {
    "1 Admission (clinical)":            ADM_COMPACT,
    "1b Admission (clinical + NCCT emb)": ADM_COMPACT + EMB + ["Center"],
}
if CTPV:
    STAGES["1f Admission (clinical + CTP infarct)"] = ADM_COMPACT + CTPV
if FT:
    STAGES["1e Admission (clinical + fine-tuned NCCT)"] = ADM_COMPACT + FT + ["Center"]
if AISDE:
    STAGES["1g Admission (clinical + AISD-tuned NCCT)"] = ADM_COMPACT + AISDE + ["Center"]
if EHRR:
    STAGES["1h Admission (clinical + EHR risk score)"] = ADM_COMPACT + EHRR
    STAGES["1i Admission (clinical + NCCT emb + EHR risk score)"] = STAGES["1b Admission (clinical + NCCT emb)"] + EHRR
if PERF:
    STAGES["1c Admission (clinical + perfusion)"] = ADM_COMPACT + PERF
    STAGES["1d Admission (clinical + perfusion + NCCT emb)"] = ADM_COMPACT + PERF + EMB + ["Center"]
P = []  # later stages stay as in the paper; perfusion is tested at admission only
STAGES |= {
    "2 After treatment":                 ADM_COMPACT + P + POST,
    "3 24 hours":                        ADM_COMPACT + P + POST + H24,
    "4 Follow-up MRI":                   ADM_COMPACT + P + POST + H24 + FU,
    **({"4b Follow-up MRI (automatic volume)": ADM_COMPACT + P + POST + H24 + AUTO} if AUTO else {}),
    "5 Discharge":                       ADM_COMPACT + P + POST + H24 + FU + ["NIHSS discharge", "mRS discharge"],
}
if "--only" in sys.argv:                    # e.g. --only 1,1b : run just these stages (first word of the stage name)
    _keep = sys.argv[sys.argv.index("--only") + 1].split(",")
    STAGES = {k: v for k, v in STAGES.items() if k.split()[0] in _keep}
    print("--only: stages", list(STAGES))

from sklearn.base import BaseEstimator, TransformerMixin


class Winsor(BaseEstimator, TransformerMixin):
    """Cap each numeric column at its 1st/99th percentile, learned on the training fold only."""
    def __init__(self, q=0.01):
        self.q = q

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_ = np.nanquantile(X, self.q, axis=0); self.hi_ = np.nanquantile(X, 1 - self.q, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


class SiteStd(BaseEstimator, TransformerMixin):
    """Harmonise image embeddings: standardise them WITHIN each centre, with means/SDs learned on the
    training fold only. Without this, CT embeddings identify the hospital's scanner (centre AUC 0.92-0.999)
    and the model learns "centre 2 = good outcome" instead of stroke information.
    The LAST input column must be the centre code; it is not passed on as a feature."""
    def fit(self, X, y=None):
        X = np.asarray(X, float); c, E = X[:, -1], X[:, :-1]
        self.g_ = (np.nanmean(E, 0), np.nanstd(E, 0) + 1e-6)
        self.s_ = {k: (np.nanmean(E[c == k], 0), np.nanstd(E[c == k], 0) + 1e-6) for k in np.unique(c) if (c == k).sum() >= 5}
        return self

    def transform(self, X):
        X = np.asarray(X, float); c, E = X[:, -1], X[:, :-1].copy()
        for k in np.unique(c):                       # same result as row by row, much faster for wide embeddings
            mu, sd = self.s_.get(k, self.g_)
            E[c == k] = (E[c == k] - mu) / sd
        return E


N_PCA = int(sys.argv[sys.argv.index("--pca") + 1]) if "--pca" in sys.argv else 2


def pre(cols, n_pca=None):
    emb = [c for c in cols if "emb_" in c]; oth = [c for c in cols if c not in emb and c != "Center"]
    n_pca = n_pca or N_PCA
    t = [("o", Pipeline([("w", Winsor()), ("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), oth)]
    if emb:
        if "Center" in cols:      # harmonise per centre, then reduce
            t.append(("e", Pipeline([("i", SimpleImputer(strategy="median")), ("h", SiteStd()),
                                     ("p", PCA(n_pca, random_state=0))]), emb + ["Center"]))
        else:
            t.append(("e", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                                     ("p", PCA(n_pca, random_state=0))]), emb))
    return ColumnTransformer(t)

# each model: fit(Xtr, ytr, mrs_tr) -> score function (higher = more likely good outcome)
def m_logreg(C):
    def fit(cols, X, yy, mm):
        p = Pipeline([("pre", pre(cols)), ("m", LogisticRegression(C=C, class_weight="balanced", max_iter=5000))]).fit(X, yy)
        return lambda Z: p.predict_proba(Z)[:, 1]
    return fit

def m_catboost():
    def fit(cols, X, yy, mm):
        p = Pipeline([("pre", pre(cols)), ("m", CatBoostClassifier(iterations=300, depth=3, learning_rate=0.03,
                      l2_leaf_reg=8, auto_class_weights="Balanced", verbose=0, random_seed=0))]).fit(X, yy)
        return lambda Z: p.predict_proba(Z)[:, 1]
    return fit

def m_ordinal(alpha):  # regress mRS 0-6; lower predicted mRS = better
    def fit(cols, X, yy, mm):
        p = Pipeline([("pre", pre(cols)), ("m", Ridge(alpha=alpha))]).fit(X, mm)
        return lambda Z: -p.predict(Z)
    return fit

def m_ensemble(parts=None):
    parts = parts or [m_logreg(0.1), m_catboost(), m_ordinal(10.0)]
    def fit(cols, X, yy, mm):
        fs = [f(cols, X, yy, mm) for f in parts]
        return lambda Z: np.mean([rankdata(f(Z)) / len(Z) for f in fs], axis=0)
    return fit

MODELS = {"LogReg C=0.1": m_logreg(0.1), "LogReg C=0.03": m_logreg(0.03), "CatBoost": m_catboost(),
          "Ordinal ridge": m_ordinal(10.0), "Ensemble": m_ensemble()}
if "--tune" in sys.argv:                    # wider hyperparameter grid; nested CV still picks inside training folds
    MODELS = {f"LogReg C={c}": m_logreg(c) for c in (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)}
    MODELS.update({f"Ordinal ridge a={a}": m_ordinal(a) for a in (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)})
    MODELS["Ensemble"] = m_ensemble([m_logreg(0.03), m_ordinal(10.0)])
    print("--tune: grid of", len(MODELS), "candidate models (CatBoost left out)")
if "--fast" in sys.argv:                    # skip CatBoost (slowest, weakest here): about 10x faster
    MODELS = {"LogReg C=0.1": m_logreg(0.1), "LogReg C=0.03": m_logreg(0.03), "Ordinal ridge": m_ordinal(10.0),
              "Ensemble": m_ensemble([m_logreg(0.1), m_ordinal(10.0)])}
    print("--fast: CatBoost left out")

def cv_scores(cols, fitter, idx, reps, seed0=0):
    """Out-of-fold scores on rows idx, repeated."""
    X = df.loc[idx, cols]; yy = y[idx]; mm = mrs[idx]
    out = []
    for r in range(reps):
        s = np.zeros(len(idx))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed0 + r).split(X, yy):
            f = fitter(cols, X.iloc[tr], yy[tr], mm[tr]); s[te] = f(X.iloc[te])
        out.append(s)
    return out

def summarize(scores, yy):
    aucs = [roc_auc_score(yy, s) for s in scores]
    # accuracy at a threshold chosen to match class balance would leak; use rank median split on prevalence
    accs, baccs, prec = [], [], []
    for s in scores:
        thr = np.quantile(s, 1 - yy.mean())        # predict 'good' for the top share = training prevalence
        pred = (s >= thr).astype(int)
        accs.append(accuracy_score(yy, pred)); baccs.append(balanced_accuracy_score(yy, pred))
        prec.append(recall_score(yy, pred, pos_label=0))
    return np.mean(aucs), np.std(aucs), np.mean(accs), np.mean(baccs), np.mean(prec)

def main():
    rows = []
    all_idx = np.arange(len(y))
    print(f"n={len(y)}  good={y.mean():.1%}\n")
    print("=== A. Plain repeated CV (5x5-fold) per stage x model — exploratory, slightly optimistic for the best ===")
    SKIP_A = "--nested-only" in sys.argv
    for stage, cols in ({} if SKIP_A else STAGES).items():
        for mname, fitter in MODELS.items():
            a, sd, acc, bacc, rp = summarize(cv_scores(cols, fitter, all_idx, 5), y)
            rows.append(dict(part="A_cv", stage=stage, model=mname, auc=round(a, 3), auc_sd=round(sd, 3),
                             acc=round(acc, 3), bal_acc=round(bacc, 3), poor_recall=round(rp, 3)))
            print(f"{stage:36s} {mname:14s} AUC={a:.3f}±{sd:.3f} Acc={acc:.3f} BalAcc={bacc:.3f} PoorRecall={rp:.3f}", flush=True)

    print("\n=== B. Nested CV (outer 5-fold x 5 repeats; model chosen inside each outer training fold) ===")
    print("    AUC = mean of per-fold AUCs (scores from different models are not pooled)")
    for stage, cols in STAGES.items():
        fold_aucs, fold_accs, fold_accs_t, chosen = [], [], [], []
        fold_rec, fold_prec, fold_f1 = [], [], []   # poor outcome (mRS 3-6) as the positive class, tuned threshold
        fold_rec_p, fold_prec_p, fold_f1_p = [], [], []   # same, at the prevalence threshold (column "Acc")
        fold_f1good_p, fold_mf1_p = [], []   # good-outcome F1 and macro-F1 at the prevalence threshold
        fold_rec_f, fold_prec_f, fold_f1_f, fold_acc_f, fold_mf1_f = [], [], [], [], []   # threshold tuned for poor-outcome F1
        for r in range(5):
            for otr, ote in StratifiedKFold(5, shuffle=True, random_state=100 + r).split(all_idx, y):
                best, best_auc, best_inner = None, -1, None
                for mname, fitter in MODELS.items():
                    inner = cv_scores(cols, fitter, otr, 2, seed0=200)
                    a = np.mean([roc_auc_score(y[otr], s) for s in inner])
                    if a > best_auc: best, best_auc, best_inner = mname, a, inner
                chosen.append(best)
                f = MODELS[best](cols, df.loc[otr, cols], y[otr], mrs[otr])
                s_te, s_tr = f(df.loc[ote, cols]), f(df.loc[otr, cols])
                thr = np.quantile(s_tr, 1 - y[otr].mean())          # threshold fixed on the training fold
                fold_aucs.append(roc_auc_score(y[ote], s_te))
                pred_p = (s_te >= thr).astype(int)
                fold_accs.append(accuracy_score(y[ote], pred_p))
                fold_rec_p.append(recall_score(y[ote], pred_p, pos_label=0, zero_division=0))
                fold_prec_p.append(precision_score(y[ote], pred_p, pos_label=0, zero_division=0))
                fold_f1_p.append(f1_score(y[ote], pred_p, pos_label=0, zero_division=0))
                fold_f1good_p.append(f1_score(y[ote], pred_p, pos_label=1, zero_division=0))
                fold_mf1_p.append(f1_score(y[ote], pred_p, average="macro", zero_division=0))
                # tuned threshold: share predicted "good" that maximises accuracy in the INNER folds only
                shares = np.linspace(0.30, 0.90, 61)
                inner_acc = [np.mean([accuracy_score(y[otr], (si >= np.quantile(si, 1 - sh)).astype(int)) for si in best_inner])
                             for sh in shares]
                sh_best = shares[int(np.argmax(inner_acc))]
                pred_t = (s_te >= np.quantile(s_tr, 1 - sh_best)).astype(int)
                fold_accs_t.append(accuracy_score(y[ote], pred_t))
                fold_rec.append(recall_score(y[ote], pred_t, pos_label=0, zero_division=0))
                fold_prec.append(precision_score(y[ote], pred_t, pos_label=0, zero_division=0))
                fold_f1.append(f1_score(y[ote], pred_t, pos_label=0, zero_division=0))
                # F1-tuned threshold: share predicted "good" that maximises poor-outcome F1 in the INNER folds only
                inner_f1 = [np.mean([f1_score(y[otr], (si >= np.quantile(si, 1 - sh)).astype(int), pos_label=0, zero_division=0)
                                     for si in best_inner]) for sh in shares]
                sh_f1 = shares[int(np.argmax(inner_f1))]
                pred_f = (s_te >= np.quantile(s_tr, 1 - sh_f1)).astype(int)
                fold_rec_f.append(recall_score(y[ote], pred_f, pos_label=0, zero_division=0))
                fold_prec_f.append(precision_score(y[ote], pred_f, pos_label=0, zero_division=0))
                fold_f1_f.append(f1_score(y[ote], pred_f, pos_label=0, zero_division=0))
                fold_acc_f.append(accuracy_score(y[ote], pred_f))
                fold_mf1_f.append(f1_score(y[ote], pred_f, average="macro", zero_division=0))
        pick = pd.Series(chosen).value_counts().to_dict()
        a, sd, acc, acc_t = np.mean(fold_aucs), np.std(fold_aucs), np.mean(fold_accs), np.mean(fold_accs_t)
        rec, prec, f1v = np.mean(fold_rec), np.mean(fold_prec), np.mean(fold_f1)
        rec_p, prec_p, f1_p = np.mean(fold_rec_p), np.mean(fold_prec_p), np.mean(fold_f1_p)
        f1good_p, mf1_p = np.mean(fold_f1good_p), np.mean(fold_mf1_p)
        rec_f, prec_f, f1_f, acc_f, mf1_f = (np.mean(v) for v in (fold_rec_f, fold_prec_f, fold_f1_f, fold_acc_f, fold_mf1_f))
        rows.append(dict(part="B_nested", stage=stage, model=str(pick), auc=round(a, 3), auc_sd=round(sd, 3), acc=round(acc, 3),
                         acc_tuned=round(acc_t, 3), poor_recall=round(rec, 3), poor_precision=round(prec, 3), poor_f1=round(f1v, 3),
                         poor_recall_prev=round(rec_p, 3), poor_precision_prev=round(prec_p, 3), poor_f1_prev=round(f1_p, 3),
                         poor_recall_f1thr=round(rec_f, 3), poor_precision_f1thr=round(prec_f, 3), poor_f1_f1thr=round(f1_f, 3),
                         good_f1_prev=round(f1good_p, 3), macro_f1_prev=round(mf1_p, 3),
                         acc_f1thr=round(acc_f, 3), macro_f1_f1thr=round(mf1_f, 3)))
        print(f"{stage:36s} nested AUC={a:.3f} (fold SD {sd:.3f}) Acc={acc:.3f} Acc(tuned thr)={acc_t:.3f}  chosen={pick}", flush=True)
        print(f"{'':36s}   poor outcome, prevalence thr: Recall={rec_p:.3f} Precision={prec_p:.3f} F1={f1_p:.3f} | "
              f"tuned thr: Recall={rec:.3f} Precision={prec:.3f} F1={f1v:.3f}", flush=True)
        print(f"{'':36s}   prevalence thr: good-outcome F1={f1good_p:.3f} macro-F1={mf1_p:.3f}", flush=True)
        print(f"{'':36s}   poor outcome, F1-tuned thr:  Recall={rec_f:.3f} Precision={prec_f:.3f} F1={f1_f:.3f} "
              f"Acc={acc_f:.3f} macro-F1={mf1_f:.3f}", flush=True)

    tag = f"_centre{sys.argv[sys.argv.index('--centre') + 1]}" if "--centre" in sys.argv else ""
    if "--only" in sys.argv:                 # never overwrite the full results file with a partial run
        tag += "_only-" + sys.argv[sys.argv.index("--only") + 1].replace(",", "-")
    out = os.path.join(base, f"improve_v2_results{tag}.csv")
    pd.DataFrame(rows).to_csv(out, index=False); print("\nsaved", out)


if __name__ == "__main__":
    main()
