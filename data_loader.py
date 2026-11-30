"""Load clinical data, NCCT paths, and lesion masks from ISLES'24 BIDS layout."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import pandas as pd

from config import ISLES_ROOT


def _time_to_minutes(val) -> float:
    """Convert HH:MM:SS or numeric values to minutes."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if re.match(r"^\d+:\d{2}(:\d{2})?$", s):
        parts = [float(p) for p in s.split(":")]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    try:
        return float(s)
    except ValueError:
        return np.nan


def _encode_sex(val) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).upper().strip()
    if s in ("M", "MALE", "1"):
        return 1.0
    if s in ("F", "FEMALE", "0"):
        return 0.0
    return np.nan


def _encode_tici(val) -> float:
    """Ordinal encoding for TICI scores (higher = better recanalization)."""
    if pd.isna(val):
        return np.nan
    mapping = {"0": 0, "1": 1, "2a": 2, "2b": 3, "2c": 4, "3": 5}
    return float(mapping.get(str(val).lower().strip(), np.nan))


TIME_COLUMNS = [
    "Onset to door",
    "Alert to door",
    "Door to imaging",
    "Door to groin",
    "Door to first series",
    "Time of intervention",
    "Door to recanalization",
]


def load_clinical(subject_id: str, root: Path = ISLES_ROOT) -> dict:
    """Load baseline + outcome clinical variables for one subject."""
    clinical: dict = {"subject_id": subject_id}
    pheno_dir = root / "phenotype" / subject_id

    baseline_path = pheno_dir / "ses-01" / f"{subject_id}_ses-01_demographic_baseline.xlsx"
    outcome_path = pheno_dir / "ses-02" / f"{subject_id}_ses-02_outcome.xlsx"

    if baseline_path.exists():
        row = pd.read_excel(baseline_path).iloc[0].to_dict()
        clinical.update(row)

    if outcome_path.exists():
        row = pd.read_excel(outcome_path).iloc[0].to_dict()
        clinical.update(row)

    # Normalize column names for modeling
    clinical["sex_encoded"] = _encode_sex(clinical.get("Sex"))
    clinical["tici_encoded"] = _encode_tici(clinical.get("TICI postinterventional"))

    for col in TIME_COLUMNS:
        if col in clinical:
            clinical[f"{col}_min"] = _time_to_minutes(clinical[col])

    return clinical


def find_ncct(subject_id: str, root: Path = ISLES_ROOT) -> Optional[Path]:
    """Locate raw NCCT scan (ses-01)."""
    raw_dir = root / "raw_data" / subject_id
    patterns = [
        f"ses-01/{subject_id}_ses-01_ncct.nii.gz",
        f"ses-01/*ncct*.nii.gz",
        "**/*ncct*.nii.gz",
    ]
    for pat in patterns:
        matches = sorted(raw_dir.glob(pat))
        if matches:
            return matches[0]
    return None


def find_lesion_mask(subject_id: str, root: Path = ISLES_ROOT) -> Optional[Path]:
    """Locate follow-up lesion mask in derivatives (ses-02)."""
    deriv_dir = root / "derivatives" / subject_id
    patterns = [
        f"ses-02/{subject_id}_ses-02_space-ncct_lesion-msk.nii.gz",
        "ses-02/*lesion-msk*.nii.gz",
        "**/*lesion-msk*.nii.gz",
    ]
    for pat in patterns:
        matches = sorted(deriv_dir.glob(pat))
        if matches:
            return matches[0]
    return None


def compute_infarct_volume_ml(mask_path: Path) -> float:
    """Compute lesion volume in mL from binary NIfTI mask."""
    img = nib.load(str(mask_path))
    data = img.get_fdata()
    voxel_vol_mm3 = np.prod(img.header.get_zooms()[:3])
    n_voxels = np.sum(data > 0)
    return float(n_voxels * voxel_vol_mm3 / 1000.0)


def list_subjects(root: Path = ISLES_ROOT) -> list[str]:
    """Return sorted subject IDs present in phenotype folder."""
    pheno = root / "phenotype"
    return sorted(
        d.name for d in pheno.iterdir()
        if d.is_dir() and d.name.startswith("sub-")
    )


def clinical_to_features(clinical: dict) -> dict:
    """Extract numeric modeling features from raw clinical dict."""
    numeric_cols = [
        "Center", "Age",
        "Atrial fibrillation", "Hypertension", "Diabetes", "Hyperlipidemia",
        "Anticoagulation", "Lipid lowering drugs", "PAIs",
        "Glucose", "Leucocytes", "CRP", "INR",
        "Wake-up", "In-House", "Referral",
        "NIHSS at admission", "mRS at admission", "mRS premorbid",
        "NIHSS 24h", "mRS 24h", "NIHSS discharge", "mRS discharge", "mRS 3 months",
        "sex_encoded", "tici_encoded",
    ]
    time_min_cols = [f"{c}_min" for c in TIME_COLUMNS]

    features = {}
    for col in numeric_cols + time_min_cols:
        if col in clinical:
            val = clinical[col]
            features[col] = float(val) if pd.notna(val) else np.nan

    features["final_infarct_volume_ml"] = clinical.get("final_infarct_volume_ml", np.nan)
    features["subject_id"] = clinical["subject_id"]
    return features
