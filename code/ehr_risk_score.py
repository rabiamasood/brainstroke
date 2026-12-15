"""Pre-stroke risk score from a separate EHR dataset, applied frozen to ISLES'24.

Usage:  python ehr_risk_score.py <folder with fused_clinical_ct.csv> <brain_stroke.csv>
Writes ehr_risk_scores.csv (subject_id, ehr_risk_logit) into the first folder. improve_v2.py and
frozen_cross_centre.py pick it up automatically.

Model: logistic regression with balanced class weights on the five features both datasets share
(age, sex, hypertension, heart disease = atrial fibrillation in ISLES'24, log glucose). Imputation
(median), scaling and the model are fitted on the EHR data only. No ISLES'24 outcome is used.
A glucose of 0 in ISLES'24 is a recording error and is treated as missing.

Note: rebuilt on 15 December 2026, because the first version of this script was lost. It gives the same
risk scores (to two decimals) for the ten patients listed in the November 2026 draft, and the same
nested cross-validation results for the "T0 + EHR risk score" row of Table II.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["age", "sex_male", "hypertension", "heart_disease_or_af", "log_glucose"]


def log_glucose(v):
    v = np.asarray(v, float)
    return np.log(np.where(v > 0, v, np.nan))


def main(base, ehr_csv):
    e = pd.read_csv(ehr_csv)
    X = np.c_[e["age"], (e["gender"] == "Male").astype(float), e["hypertension"], e["heart_disease"],
              log_glucose(e["avg_glucose_level"])]
    y = e["stroke"].values
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    auc = cross_val_score(model, X, y, scoring="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=42))
    print(f"EHR data: {len(y)} people, {int(y.sum())} strokes | 5-fold AUC {auc.mean():.3f}")
    model.fit(X, y)                                                  # frozen from here on
    print("standardized coefficients:", dict(zip(FEATURES, model[-1].coef_[0].round(2))))

    d = pd.read_csv(os.path.join(base, "fused_clinical_ct.csv"))
    Z = np.c_[d["Age"], d["sex_encoded"], d["Hypertension"], d["Atrial fibrillation"], log_glucose(d["Glucose"])].astype(float)
    out = pd.DataFrame({"subject_id": d["subject_id"], "ehr_risk_logit": model.decision_function(Z)})
    path = os.path.join(base, "ehr_risk_scores.csv")
    out.to_csv(path, index=False)
    print("saved", path, len(out), "patients")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
