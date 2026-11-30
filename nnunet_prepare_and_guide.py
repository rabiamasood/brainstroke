# -*- coding: utf-8 -*-
"""
Converts ISLES CT and MRI data into nnU-Net's required raw-data format, as
TWO SEPARATE datasets (one per modality) so each gets its own independent
nnU-Net run -- comparable to the ViT model's separate per-modality runs in
vit_unetr_segmentation.py.

IMPORTANT: this script only prepares the data. It does NOT run nnU-Net
training itself. Real nnU-Net (the actual point of comparing against it) is
a self-configuring pipeline -- it inspects your dataset's spacing, size, and
class balance and picks its own architecture, patch size, and training
schedule. Reimplementing that logic by hand would not be "nnU-Net" anymore
and would undermine the comparison. Install and run the official package
(commands printed at the bottom of this script, and again after you run it).

Install first:
    pip install nnunetv2

nnU-Net also needs three environment variables set (raw data, preprocessed
data, and trained model output directories) -- see the printed instructions.
"""

import shutil
import json
from pathlib import Path
import numpy as np
import nibabel as nib
from sklearn.model_selection import train_test_split

# =====================================================================
# 0. Configuration
# =====================================================================
ISLES_ROOT = Path(r"D:\Rabia_phd\train")
RAW_DIR = ISLES_ROOT / "raw_data"
DERIV_DIR = ISLES_ROOT / "derivatives"

# nnU-Net's own workspace -- separate from ISLES_ROOT, this is where the
# converted datasets, preprocessed data, and trained models will live.
NNUNET_RAW = Path(r"D:\nnunet_workspace\nnUNet_raw")

SEED = 42

# nnU-Net dataset IDs -- must be unique 3-digit numbers, referenced in every
# CLI command below
CT_DATASET_ID = 1
MRI_DATASET_ID = 2
CT_DATASET_NAME = f"Dataset{CT_DATASET_ID:03d}_ISLES_CT"
MRI_DATASET_NAME = f"Dataset{MRI_DATASET_ID:03d}_ISLES_MRI"


def find_mask(sid: str):
    p = DERIV_DIR / sid / "ses-02" / f"{sid}_ses-02_lesion-msk.nii.gz"
    if p.exists():
        return p
    candidates = list((DERIV_DIR / sid / "ses-02").glob("*lesion*msk*.nii.gz")) if \
        (DERIV_DIR / sid / "ses-02").exists() else []
    return candidates[0] if candidates else None


def find_image(sid: str, modality: str):
    if modality == "ct":
        p = RAW_DIR / sid / "ses-01" / f"{sid}_ses-01_ncct.nii.gz"
    else:
        p = DERIV_DIR / sid / "ses-02" / f"{sid}_ses-02_space-ncct_dwi.nii.gz"
    return p if p.exists() else None


def build_nnunet_dataset(modality: str, dataset_name: str):
    """
    nnU-Net's required layout:
        Dataset00X_Name/
            imagesTr/   {case_id}_0000.nii.gz   (modality index 0000 -- we
                                                   only have one channel per
                                                   modality here)
            labelsTr/   {case_id}.nii.gz         (integer mask: 0=background,
                                                   1=lesion)
            dataset.json
    Binary masks are cast to int8 (0/1) -- nnU-Net expects integer label
    maps, not float probability-like masks.
    """
    subject_ids = sorted([d.name for d in RAW_DIR.iterdir() if d.is_dir() and d.name.startswith("sub-")])

    out_root = NNUNET_RAW / dataset_name
    (out_root / "imagesTr").mkdir(parents=True, exist_ok=True)
    (out_root / "labelsTr").mkdir(parents=True, exist_ok=True)

    n_cases = 0
    skipped = 0
    for sid in subject_ids:
        img_path = find_image(sid, modality)
        mask_path = find_mask(sid)
        if img_path is None or mask_path is None:
            skipped += 1
            continue

        case_id = sid.replace("sub-", "")  # nnU-Net case naming convention, no "sub-" prefix needed

        # Copy image as-is (nnU-Net does its own preprocessing/resampling later)
        shutil.copy(img_path, out_root / "imagesTr" / f"{case_id}_0000.nii.gz")

        # Cast mask to int8 binary label map
        mask_img = nib.load(str(mask_path))
        mask_data = (mask_img.get_fdata() > 0.5).astype(np.uint8)
        mask_out = nib.Nifti1Image(mask_data, mask_img.affine, mask_img.header)
        nib.save(mask_out, out_root / "labelsTr" / f"{case_id}.nii.gz")

        n_cases += 1

    dataset_json = {
        "channel_names": {"0": modality.upper()},
        "labels": {"background": 0, "lesion": 1},
        "numTraining": n_cases,
        "file_ending": ".nii.gz",
    }
    with open(out_root / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)

    print(f"[{modality}] {dataset_name}: {n_cases} cases converted, {skipped} skipped (missing image or mask)")
    return n_cases


def main():
    print("Converting CT dataset...")
    n_ct = build_nnunet_dataset("ct", CT_DATASET_NAME)
    print("\nConverting MRI dataset...")
    n_mri = build_nnunet_dataset("mri", MRI_DATASET_NAME)

    print("\n" + "=" * 70)
    print("Conversion done. nnU-Net workspace at:", NNUNET_RAW.parent)
    print("=" * 70)
    print(f"""
NEXT STEPS -- run these in order, in a terminal (not in this script -- real
nnU-Net training needs its own preprocessing pass and meaningful GPU time,
typically hours per dataset, so it doesn't belong in an automated script):

1. Install nnU-Net (if not already):
     pip install nnunetv2

2. Set the three required environment variables (Windows PowerShell syntax
   -- adjust paths to match NNUNET_RAW above):
     $env:nnUNet_raw = "{NNUNET_RAW}"
     $env:nnUNet_preprocessed = "{NNUNET_RAW.parent / 'nnUNet_preprocessed'}"
     $env:nnUNet_results = "{NNUNET_RAW.parent / 'nnUNet_results'}"

3. Plan and preprocess EACH dataset (this is the self-configuring step --
   nnU-Net inspects your data and picks its own architecture/patch size here,
   this is the actual point of comparing against it):
     nnUNetv2_plan_and_preprocess -d {CT_DATASET_ID} --verify_dataset_integrity
     nnUNetv2_plan_and_preprocess -d {MRI_DATASET_ID} --verify_dataset_integrity

4. Train EACH dataset (2D configuration, since your ViT model is also
   per-slice -- fair comparison. -f 0 trains fold 0 only; use "all" or loop
   0-4 for full 5-fold CV matching the rest of your pipeline):
     nnUNetv2_train {CT_DATASET_ID} 2d 0
     nnUNetv2_train {MRI_DATASET_ID} 2d 0

5. Run inference on your held-out validation cases (same subject split you
   used for the ViT model -- see run_kfold split logic, or hold out the
   same val_ids for a fair comparison):
     nnUNetv2_predict -i <path_to_val_imagesTr> -o <output_folder> -d {CT_DATASET_ID} -c 2d -f 0
     nnUNetv2_predict -i <path_to_val_imagesTr> -o <output_folder> -d {MRI_DATASET_ID} -c 2d -f 0

6. Once you have predicted masks from step 5, run compare_segmentation_results.py
   (companion script) pointing at nnU-Net's prediction folders and the ViT
   model's saved checkpoints -- it computes Dice for both models against the
   same ground truth and builds the final CT/MRI x ViT/nnU-Net table.

Note on step 4/5's held-out set: for the comparison to be fair, BOTH models
need to be evaluated on the exact same validation subjects. nnU-Net's
internal 5-fold split is its own random split, not necessarily the same
subjects as ViT's train_test_split(random_state={SEED}) -- either re-run the
ViT script with matching subject IDs, or evaluate nnU-Net on a subject list
you fix yourself via a custom split file (nnU-Net supports this via
splits_final.json in the preprocessed folder -- ask if you want help wiring
that up, since it's the difference between a fair comparison and an
apples-to-oranges one).
""")


if __name__ == "__main__":
    main()
