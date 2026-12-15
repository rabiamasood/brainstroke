"""Frozen-model cross-centre validation on ISLES'24: train on centre 1, freeze, test once on centre 2.

Usage (same folder as improve_v2.py):
    python frozen_cross_centre.py D:\\Rabia_phd\\outputs

Design
  * Only variables recorded in BOTH centres are used (centre 2 has no TICI, 24 h, discharge,
    premorbid/admission mRS, CRP, leucocytes or INR).
  * Train direction is centre 1 -> centre 2 only: centre 2 has just 5 poor outcomes, too few to train on.
  * Everything is chosen inside centre 1: model and regularisation (inner 5-fold CV x 3 repeats over the
    same 13-model grid as improve_v2 --tune), and the decision threshold (share predicted good that
    maximises inner accuracy). The model is then fitted on all of centre 1, saved, and applied ONCE to centre 2.
  * CT embeddings are standardised within each centre using that centre's own images (label-free
    test-time harmonisation), so the model cannot use the scanner signature.
  * For comparison, the same feature sets are also scored by nested CV inside centre 1 (internal estimate).

Outputs (next to the input):  cross_centre_frozen_results.csv,  frozen_models/stage_<A-D>.joblib
  Load later with joblib.load(...) and score new patients with score_frozen(saved, X[saved['features']]).
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if "--tune" not in sys.argv:
    sys.argv.append("--tune")                     # use the same 13-model grid as the paper
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

import improve_v2 as iv

df, y, mrs, MODELS = iv.df.copy(), iv.y, iv.mrs, iv.MODELS
base = iv.base
centre = df["Center"].values
TR, TE = np.where(centre == 1)[0], np.where(centre == 2)[0]

# ---- label-free per-centre harmonisation of the CT embedding (each centre uses only its own images)
EMB = [c for c in df.columns if c.startswith("ct_emb_")]
for c_id in (1, 2):
    m = centre == c_id
    block = df.loc[m, EMB].astype(float)
    df.loc[m, EMB] = ((block - block.mean()) / (block.std() + 1e-6)).values

SHARED = ["Age", "sex_encoded", "NIHSS at admission", "log_Glucose", "Atrial fibrillation", "Diabetes", "Wake-up"]
STAGES = {
    "A Admission (shared clinical)": SHARED,
    "B Admission + NCCT": SHARED + EMB,
    "C Follow-up MRI (shared clinical + infarct volume)": SHARED + ["log_vol"],
    "D Follow-up MRI + NCCT": SHARED + ["log_vol"] + EMB,
}
if "ehr_risk_logit" in df.columns:             # pre-stroke risk score from the frozen EHR model (ehr_risk_score.py)
    STAGES["E Admission + EHR risk"] = SHARED + ["ehr_risk_logit"]
    STAGES["F Admission + NCCT + EHR risk"] = SHARED + EMB + ["ehr_risk_logit"]
SHARES = np.linspace(0.30, 0.90, 61)


def freeze(fitted):
    """Pull the trained sklearn pipelines out of a fitted scorer so they can be saved with joblib."""
    from sklearn.linear_model import LogisticRegression, Ridge
    parts, stack = [], [fitted]
    while stack:
        f = stack.pop()
        for cell in (f.__closure__ or []):
            obj = cell.cell_contents
            if hasattr(obj, "steps"):
                last = obj.steps[-1][1]
                parts.append(("proba" if isinstance(last, LogisticRegression) else "neg_pred", obj))
            elif isinstance(obj, list) and obj and callable(obj[0]):
                stack.extend(obj)
    return parts


def score_frozen(saved, X):
    """Score new patients with a saved frozen model (rank-average if it is an ensemble)."""
    from scipy.stats import rankdata
    outs = [p.predict_proba(X)[:, 1] if kind == "proba" else -p.predict(X) for kind, p in saved["parts"]]
    return outs[0] if len(outs) == 1 else np.mean([rankdata(o) / len(o) for o in outs], axis=0)


def iv_cv(cols, fitter, idx, reps, seed0):
    X, yy, mm = df.loc[idx, cols], y[idx], mrs[idx]
    out = []
    for r in range(reps):
        s = np.zeros(len(idx))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed0 + r).split(X, yy):
            f = fitter(cols, X.iloc[tr], yy[tr], mm[tr]); s[te] = f(X.iloc[te])
        out.append(s)
    return out


def select(cols, idx, reps=3, seed0=500):
    """Pick model and threshold share inside the given patients only."""
    best, best_auc, best_oof = None, -1, None
    for name, fitter in MODELS.items():
        oof = iv_cv(cols, fitter, idx, reps, seed0)
        a = np.mean([roc_auc_score(y[idx], s) for s in oof])
        if a > best_auc:
            best, best_auc, best_oof = name, a, oof
    acc = [np.mean([accuracy_score(y[idx], (s >= np.quantile(s, 1 - sh)).astype(int)) for s in best_oof]) for sh in SHARES]
    return best, best_auc, float(SHARES[int(np.argmax(acc))])


def internal_nested(cols, idx, reps=3):
    aucs = []
    for r in range(reps):
        for otr, ote in StratifiedKFold(5, shuffle=True, random_state=700 + r).split(idx, y[idx]):
            a_tr, a_te = idx[otr], idx[ote]
            name, _, _ = select(cols, a_tr, reps=1, seed0=800)
            f = MODELS[name](cols, df.loc[a_tr, cols], y[a_tr], mrs[a_tr])
            aucs.append(roc_auc_score(y[a_te], f(df.loc[a_te, cols])))
    return float(np.mean(aucs)), float(np.std(aucs))


def boot_ci(yt, s, n=2000, seed=1):
    rng, vals = np.random.RandomState(seed), []
    pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]
    for _ in range(n):                                   # stratified: keeps the 5 poor outcomes represented
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(roc_auc_score(yt[i], s[i]))
    return np.percentile(vals, [2.5, 97.5])


os.makedirs(os.path.join(base, "frozen_models"), exist_ok=True)
rows = []
print(f"\ntrain: centre 1 (n={len(TR)}, poor={int((y[TR] == 0).sum())}) | test: centre 2 (n={len(TE)}, poor={int((y[TE] == 0).sum())})\n")
for stage, cols in STAGES.items():
    name, inner_auc, share = select(cols, TR)
    fitted = MODELS[name](cols, df.loc[TR, cols], y[TR], mrs[TR])          # FROZEN from here on
    s_tr = fitted(df.loc[TR, cols]); thr = float(np.quantile(s_tr, 1 - share))
    saved = dict(stage=stage, model=name, features=cols, threshold=thr, share_good=share, parts=freeze(fitted))
    path = os.path.join(base, "frozen_models", f"stage_{stage.split()[0]}.joblib")
    joblib.dump(saved, path)
    saved = joblib.load(path)                                               # test the SAVED model, not the in-memory one
    s_te = score_frozen(saved, df.loc[TE, cols])                            # applied once
    assert np.allclose(s_te, fitted(df.loc[TE, cols])) or len(saved["parts"]) > 1
    auc = roc_auc_score(y[TE], s_te); lo, hi = boot_ci(y[TE], s_te)
    pred = (s_te >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y[TE], pred, labels=[0, 1]).ravel()   # class 0 = poor outcome
    int_auc, int_sd = internal_nested(cols, TR)
    rows.append(dict(stage=stage, model=name, internal_centre1_nested_auc=round(int_auc, 3), internal_sd=round(int_sd, 3),
                     external_centre2_auc=round(auc, 3), ci_low=round(lo, 3), ci_high=round(hi, 3),
                     external_accuracy=round(accuracy_score(y[TE], pred), 3),
                     poor_detected=f"{tn} of {tn + fp}", good_detected=f"{tp} of {tp + fn}"))
    print(f"{stage:52s} internal(c1) {int_auc:.3f}±{int_sd:.3f} | frozen on centre 2: AUC {auc:.3f} "
          f"(95% CI {lo:.2f}-{hi:.2f}) acc {accuracy_score(y[TE], pred):.3f} poor caught {tn}/{tn + fp}  [{name}]", flush=True)

out = os.path.join(base, "cross_centre_frozen_results.csv")
pd.DataFrame(rows).to_csv(out, index=False)
print("\nsaved", out)
print("NOTE: centre 2 has only 5 poor outcomes, so each external AUC rests on 5 x 35 = 175 patient pairs; read the CI, not the point value.")
