# ===== LEAK-FREE PREPROCESSING for the EHR stroke-risk model =====
# One function learns every preprocessing value from the TRAINING rows only (fit_prep);
# one function applies them to ANY rows: train, validation, test and the external file (transform).
# Nothing is ever re-fitted on validation, test or external data.
#
# HOW TO USE
#   Training notebook (replace the old cleaning / encoding / binning cells):
#       train_raw, val_raw, test_raw = ...            # your raw split, BEFORE any preprocessing
#       PREP = fit_prep(train_raw)
#       X_train, y_train = transform(train_raw, PREP)
#       X_val,   y_val   = transform(val_raw,   PREP)
#       X_test,  y_test  = transform(test_raw,  PREP)
#       ... SMOTE on X_train only, train models, choose threshold on X_val ...
#       save_prep(PREP, "/content/drive/MyDrive/dataset/prep_ehr.joblib")
#
#   External-validation notebook (or later cell):
#       PREP = load_prep("/content/drive/MyDrive/dataset/prep_ehr.joblib")
#       X_ext, y_ext = transform(load_raw(EXT_PATH), PREP)
#       ext_probs = fitted_models["Stacking Ensemble"].predict_proba(X_ext)[:, 1]
#
# The model must be RE-TRAINED once on X_train from transform(), so that training and external
# data pass through exactly the same steps. Results from the old pipeline are not comparable.

import numpy as np
import pandas as pd
import joblib

CAT_COLS = ["work_type", "Residence_type", "smoking_status"]
ONEHOT_COLS = ["gender", "ever_married"]
BIN_COLS = {"age_bin": "age", "glucose_bin": "avg_glucose_level", "bmi_bin": "bmi"}


def load_raw(path):
    """Read a raw CSV and apply only row-level cleaning (no statistics are learned here)."""
    d = pd.read_csv(path)
    d["bmi"] = pd.to_numeric(d["bmi"], errors="coerce")            # "N/A" text -> NaN
    d = d[d["gender"].astype(str).str.lower() != "other"].reset_index(drop=True)
    d["smoking_status"] = d["smoking_status"].fillna("Unknown").astype(str)
    return d


def fit_prep(train_raw):
    """Learn every preprocessing value from the training rows only."""
    prep = {"bmi_median": float(train_raw["bmi"].median())}
    bmi = train_raw["bmi"].fillna(prep["bmi_median"])
    prep["bin_edges"] = {}
    for name, col in BIN_COLS.items():
        values = bmi if col == "bmi" else train_raw[col]
        _, edges = pd.cut(values, bins=5, retbins=True)
        edges[0], edges[-1] = -np.inf, np.inf                       # values outside the training range go to the end bins
        prep["bin_edges"][name] = edges.tolist()
    prep["codes"] = {c: {v: i for i, v in enumerate(sorted(train_raw[c].astype(str).unique()))} for c in CAT_COLS}
    prep["onehot_levels"] = {c: sorted(train_raw[c].astype(str).unique()) for c in ONEHOT_COLS}
    prep["columns"] = None                                          # filled by the first transform() call
    X, _ = transform(train_raw, prep)
    prep["columns"] = list(X.columns)
    return prep


def transform(raw, prep):
    """Apply the training-learned preprocessing to any rows. Returns (X, y)."""
    d = raw.copy()
    if "id" in d.columns:
        d = d.drop(columns=["id"])
    d["bmi"] = d["bmi"].fillna(prep["bmi_median"])
    for c in ONEHOT_COLS:                                           # fixed training levels, so columns always match
        for level in prep["onehot_levels"][c]:
            d[f"{c}_{level}"] = (d[c].astype(str) == level).astype(int)
        d = d.drop(columns=[c])
    for c in CAT_COLS:                                              # training codes; a category unseen in training -> -1
        d[c] = d[c].astype(str).map(prep["codes"][c]).fillna(-1).astype(int)
    d["age2"] = d["age"] ** 2
    d["glucose2"] = d["avg_glucose_level"] ** 2
    d["bmi2"] = d["bmi"] ** 2
    d["age_glucose"] = d["age"] * d["avg_glucose_level"]
    d["age_bmi"] = d["age"] * d["bmi"]
    d["glucose_bmi"] = d["avg_glucose_level"] * d["bmi"]
    d["risk_score"] = ((d["age"] >= 65).astype(int) * 3 + d["hypertension"] * 2
                       + d["heart_disease"].astype(int) * 2 + (d["avg_glucose_level"] > 140).astype(int) * 2
                       + (d["bmi"] > 30).astype(int) + (d["avg_glucose_level"] > 200).astype(int))
    for name, col in BIN_COLS.items():                              # TRAINING bin edges, never re-cut
        d[name] = pd.cut(d[col], bins=prep["bin_edges"][name], labels=False)
    y = d["stroke"].astype(int) if "stroke" in d.columns else None
    X = d.drop(columns=["stroke"], errors="ignore")
    if prep.get("columns"):
        X = X.reindex(columns=prep["columns"], fill_value=0)       # same columns, same order as training
    return X, y


def save_prep(prep, path):
    joblib.dump(prep, path)


def load_prep(path):
    return joblib.load(path)


if __name__ == "__main__":
    # self-check on synthetic data: external rows must get the TRAINING bins and codes
    rng = np.random.RandomState(0)
    def fake(n, age_hi, cats):
        return pd.DataFrame({"id": range(n), "gender": rng.choice(["Male", "Female"], n),
                             "age": rng.uniform(1, age_hi, n), "hypertension": rng.binomial(1, .1, n),
                             "heart_disease": rng.binomial(1, .05, n), "ever_married": rng.choice(["Yes", "No"], n),
                             "work_type": rng.choice(cats, n), "Residence_type": rng.choice(["Urban", "Rural"], n),
                             "avg_glucose_level": rng.uniform(55, 270, n), "bmi": rng.normal(28, 7, n),
                             "smoking_status": rng.choice(["never smoked", "smokes", "Unknown"], n),
                             "stroke": rng.binomial(1, .05, n)})
    tr = fake(500, 82, ["Private", "Govt_job", "children", "Never_worked"])
    ex = fake(300, 60, ["Private", "Govt_job"])                     # narrower age range, fewer job categories
    P = fit_prep(tr)
    Xt, _ = transform(tr, P); Xe, _ = transform(ex, P)
    assert list(Xt.columns) == list(Xe.columns)
    same_age = (pd.cut(ex["age"], bins=P["bin_edges"]["age_bin"], labels=False) == Xe["age_bin"]).all()
    old_way = pd.cut(ex["age"], bins=5, labels=False)               # the leaky way: re-cut on external data
    print("columns match:", True, "| training age bins used:", bool(same_age),
          "| rows the old leaky bins would change:", int((old_way != Xe["age_bin"]).sum()), "of", len(ex))
    print("work_type codes (training):", P["codes"]["work_type"],
          "| old LabelEncoder on external would give:", {v: i for i, v in enumerate(sorted(ex["work_type"].unique()))})
