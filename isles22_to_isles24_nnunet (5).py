# -*- coding: utf-8 -*-
"""
Train nnU-Net on ISLES'22 (MRI: DWI + ADC), freeze it, and test it on ISLES'24 follow-up MRI.

Why: ISLES'22 is a different dataset (250 public training cases, 3 centres) with the same
sequences as ISLES'24 follow-up MRI (DWI b=1000 + ADC). A model trained only on ISLES'22 and
tested on ISLES'24 gives an EXTERNAL segmentation result, and its predicted lesion volume lets
the twin's follow-up stage run on hospitals that have no hand-drawn masks.
Caveat to state in the thesis: TU Munich contributed to both datasets, so a few patients may overlap.

Three steps, run one at a time (Windows PowerShell):

  1) prepare  - converts ISLES'22 into nnU-Net format (Dataset003) and ISLES'24 into a test folder
     python isles22_to_isles24_nnunet.py prepare --isles22 D:\\ISLES22 --isles24 D:\\Rabia_phd\\train --nnunet D:\\nnunet_workspace

  2) train + predict with the official nnU-Net (commands are printed by step 1)

  3) evaluate - Dice and volumes on ISLES'24, and a volume file the twin can use
     python isles22_to_isles24_nnunet.py evaluate --isles24 D:\\Rabia_phd\\train --nnunet D:\\nnunet_workspace --out D:\\Rabia_phd\\outputs

Install:  pip install nnunetv2 nibabel pandas scipy
"""
import argparse
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

DATASET_ID = 3
DATASET_NAME = f"Dataset{DATASET_ID:03d}_ISLES22_DWIADC"
TEST_DIR_NAME = "ISLES24_followup_test"


# ------------------------------------------------------------------ file finding
def first(folder, patterns):
    folder = Path(folder)
    if not folder.exists():
        return None
    for p in patterns:
        hits = sorted(folder.rglob(p))
        if hits:
            return hits[0]
    return None


def isles22_case(root, sid):
    """ISLES'22 BIDS: rawdata/<sid>/ses-0001/dwi/*_dwi.nii.gz, *_adc.nii.gz; derivatives/<sid>/ses-0001/*_msk.nii.gz"""
    raw = root / "rawdata" / sid
    dwi = first(raw, ["*_dwi.nii.gz"])
    adc = first(raw, ["*_adc.nii.gz"])
    msk = first(root / "derivatives" / sid, ["*_msk.nii.gz", "*msk*.nii.gz"])
    return dwi, adc, msk


def isles24_case(root, sid):
    """ISLES'24 follow-up MRI, registered to NCCT space, and its lesion mask (same space)."""
    d = root / "derivatives" / sid / "ses-02"
    dwi = first(d, [f"{sid}_ses-02_space-ncct_dwi.nii.gz", "*space-ncct*dwi*.nii.gz", "*dwi*.nii.gz"])
    adc = first(d, [f"{sid}_ses-02_space-ncct_adc.nii.gz", "*space-ncct*adc*.nii.gz", "*adc*.nii.gz"])
    msk = first(d, [f"{sid}_ses-02_lesion-msk.nii.gz", "*lesion*msk*.nii.gz"])
    return dwi, adc, msk


def save_binary(src, dst):
    img = nib.load(str(src))
    data = (np.asanyarray(img.dataobj) > 0.5).astype(np.uint8)
    out = nib.Nifti1Image(data, img.affine, img.header)
    out.set_data_dtype(np.uint8)
    nib.save(out, str(dst))


# ------------------------------------------------------------------ step 1
def sub_of(path):
    for part in path.parts:
        if part.startswith("sub-"):
            return part
    return None


def index_isles22(i22):
    """Finds ISLES'22 cases anywhere under i22, whatever the folder layout (with or without 'rawdata').
    Returns {sid: (dwi, adc, mask)}; the mask may be None."""
    if not i22.is_dir():
        raise SystemExit(f"\nFolder {i22} does not exist.")
    cases = {}
    for f in i22.rglob("*.nii*"):
        sid = sub_of(f.relative_to(i22)); name = f.name.lower()
        if sid is None:
            continue
        d, adc, msk = cases.get(sid, (None, None, None))
        if "msk" in name or "mask" in name or "lesion" in name:
            msk = msk or f
        elif "derivatives" in (x.lower() for x in f.parts):
            continue
        elif name.endswith(("_dwi.nii.gz", "_dwi.nii")):
            d = d or f
        elif name.endswith(("_adc.nii.gz", "_adc.nii")):
            adc = adc or f
        cases[sid] = (d, adc, msk)
    cases = {k: v for k, v in cases.items() if v[0] is not None}
    if not cases:
        archives = [x.name for x in i22.rglob("*") if x.suffix.lower() in (".zip", ".gz", ".tar", ".7z")
                    and not x.name.endswith(".nii.gz")]
        msg = f"\nNo ISLES'22 DWI images (sub-strokecase..._dwi.nii.gz) found under {i22}."
        if archives:
            msg += f"\n  Archives found: {archives[:5]} -> unzip them first, then run this again."
        else:
            msg += "\n  Check this is the ISLES'22 dataset (DWI, ADC, FLAIR + masks), not ATLAS or another dataset."
        raise SystemExit(msg)
    print(f"ISLES'22 found under {i22}: {len(cases)} cases with DWI, {sum(v[2] is not None for v in cases.values())} with a mask")
    return cases


def prepare(a):
    c22, i24, ws = index_isles22(Path(a.isles22)), Path(a.isles24), Path(a.nnunet)
    s22 = sorted(c22)
    s24 = sorted(d.name for d in (i24 / "raw_data").iterdir() if d.is_dir() and d.name.startswith("sub-"))

    # use ADC only if BOTH datasets have it for (nearly) every case; channels must match
    have_adc22 = sum(c22[s][1] is not None for s in s22)
    have_adc24 = sum(isles24_case(i24, s)[1] is not None for s in s24)
    use_adc = have_adc22 >= 0.95 * len(s22) and have_adc24 >= 0.95 * len(s24) and not a.dwi_only
    channels = {"0": "DWI", "1": "ADC"} if use_adc else {"0": "DWI"}
    print(f"ISLES'22: {len(s22)} cases ({have_adc22} with ADC) | ISLES'24: {len(s24)} cases ({have_adc24} with ADC)")
    print("channels used:", list(channels.values()))

    out = ws / "nnUNet_raw" / DATASET_NAME
    (out / "imagesTr").mkdir(parents=True, exist_ok=True); (out / "labelsTr").mkdir(parents=True, exist_ok=True)
    n = 0
    for sid in s22:
        dwi, adc, msk = c22[sid]
        if dwi is None or msk is None or (use_adc and adc is None):
            print("  skip ISLES'22", sid); continue
        cid = "I22_" + sid.replace("sub-", "")
        shutil.copy(dwi, out / "imagesTr" / f"{cid}_0000.nii.gz")
        if use_adc:
            shutil.copy(adc, out / "imagesTr" / f"{cid}_0001.nii.gz")
        save_binary(msk, out / "labelsTr" / f"{cid}.nii.gz")
        n += 1
    json.dump({"channel_names": channels, "labels": {"background": 0, "lesion": 1},
               "numTraining": n, "file_ending": ".nii.gz"}, open(out / "dataset.json", "w"), indent=2)
    print(f"training set: {n} ISLES'22 cases -> {out}")

    test = ws / TEST_DIR_NAME
    (test / "images").mkdir(parents=True, exist_ok=True); (test / "labels").mkdir(parents=True, exist_ok=True)
    m = 0
    for sid in s24:
        dwi, adc, msk = isles24_case(i24, sid)
        if dwi is None or msk is None or (use_adc and adc is None):
            print("  skip ISLES'24", sid); continue
        cid = sid.replace("sub-", "")
        shutil.copy(dwi, test / "images" / f"{cid}_0000.nii.gz")
        if use_adc:
            shutil.copy(adc, test / "images" / f"{cid}_0001.nii.gz")
        save_binary(msk, test / "labels" / f"{cid}.nii.gz")
        m += 1
    print(f"external test set: {m} ISLES'24 cases -> {test}  (NOT used for training)")

    raw, pre, res = ws / "nnUNet_raw", ws / "nnUNet_preprocessed", ws / "nnUNet_results"
    print(f"""
=====================================================================
NEXT: run these in PowerShell (a GPU is needed; each fold takes hours)

  $env:nnUNet_raw = "{raw}"
  $env:nnUNet_preprocessed = "{pre}"
  $env:nnUNet_results = "{res}"

  nnUNetv2_plan_and_preprocess -d {DATASET_ID} --verify_dataset_integrity

  # 5-fold training on ISLES'22 only (the standard nnU-Net way):
  nnUNetv2_train {DATASET_ID} 3d_fullres 0
  nnUNetv2_train {DATASET_ID} 3d_fullres 1
  nnUNetv2_train {DATASET_ID} 3d_fullres 2
  nnUNetv2_train {DATASET_ID} 3d_fullres 3
  nnUNetv2_train {DATASET_ID} 3d_fullres 4
  #   short on time? add  -tr nnUNetTrainer_250epochs  to each line (default is 1000 epochs)

  # frozen model -> ISLES'24 follow-up MRI (ensemble of the 5 folds):
  nnUNetv2_predict -i "{test / 'images'}" -o "{test / 'pred'}" -d {DATASET_ID} -c 3d_fullres -f 0 1 2 3 4

  # then:
  python isles22_to_isles24_nnunet.py evaluate --isles24 "{i24}" --nnunet "{ws}" --out <your outputs folder>
=====================================================================""")


# ------------------------------------------------------------------ step 3
def dice(a, b):
    s = a.sum() + b.sum()
    return np.nan if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def evaluate(a):
    ws, outdir = Path(a.nnunet), Path(a.out)
    test = ws / TEST_DIR_NAME
    preds = sorted((test / "pred").glob("*.nii.gz"))
    if not preds:
        raise SystemExit(f"no predictions in {test / 'pred'} - run nnUNetv2_predict first")
    rows = []
    for p in preds:
        cid = p.name.replace(".nii.gz", "")
        gt_path = test / "labels" / p.name
        if not gt_path.exists():
            continue
        pimg, gimg = nib.load(str(p)), nib.load(str(gt_path))
        pr, gt = np.asanyarray(pimg.dataobj) > 0, np.asanyarray(gimg.dataobj) > 0
        if pr.shape != gt.shape:
            print("  shape mismatch, skipped", cid); continue
        ml = float(np.prod(gimg.header.get_zooms()[:3])) / 1000.0
        rows.append(dict(subject_id="sub-" + cid, dice=dice(pr, gt), true_vol_ml=gt.sum() * ml, pred_vol_ml=pr.sum() * ml))
    r = pd.DataFrame(rows)
    r["abs_vol_diff_ml"] = (r.pred_vol_ml - r.true_vol_ml).abs()
    outdir.mkdir(parents=True, exist_ok=True)
    r.to_csv(outdir / "isles24_external_segmentation.csv", index=False)
    r[["subject_id", "pred_vol_ml"]].rename(columns={"pred_vol_ml": "auto_lesion_vol_ml"}) \
        .to_csv(outdir / "auto_lesion_volumes_isles22model.csv", index=False)

    from scipy.stats import pearsonr, spearmanr
    ok = r.dropna(subset=["dice"])
    print(f"\nExternal test on ISLES'24 follow-up MRI (model trained on ISLES'22 only), n={len(r)}")
    print(f"  Dice: mean {ok.dice.mean():.3f}, median {ok.dice.median():.3f}  (cases with an empty true and predicted mask excluded: {len(r) - len(ok)})")
    print(f"  Lesion volume: Pearson r {pearsonr(r.true_vol_ml, r.pred_vol_ml)[0]:.3f}, "
          f"Spearman rho {spearmanr(r.true_vol_ml, r.pred_vol_ml)[0]:.3f}, "
          f"median absolute difference {r.abs_vol_diff_ml.median():.1f} ml")
    print("saved:", outdir / "isles24_external_segmentation.csv")
    print("saved:", outdir / "auto_lesion_volumes_isles22model.csv", "-> improve_v2.py adds stage '4b Follow-up MRI (automatic volume)'")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:   # VS Code "Run" button: pick the step automatically with Rabia's folders
        ws_default = Path(r"D:\nnunet_workspace")
        if any((ws_default / TEST_DIR_NAME / "pred").glob("*.nii.gz")):
            sys.argv += ["evaluate", "--isles24", r"D:\Rabia_phd\train", "--nnunet", str(ws_default),
                         "--out", r"D:\Rabia_phd\outputs"]
        else:
            sys.argv += ["prepare", "--isles22", r"D:\Rabia_phd\isles22", "--isles24", r"D:\Rabia_phd\train", "--nnunet", str(ws_default)]
        print("no arguments given -> running:", " ".join(sys.argv[1:]))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare"); p1.add_argument("--isles22", required=True); p1.add_argument("--isles24", required=True)
    p1.add_argument("--nnunet", required=True); p1.add_argument("--dwi-only", action="store_true")
    p3 = sub.add_parser("evaluate"); p3.add_argument("--isles24", required=True); p3.add_argument("--nnunet", required=True)
    p3.add_argument("--out", required=True)
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else evaluate(a)
