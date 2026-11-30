# -*- coding: utf-8 -*-
"""
Early infarct prediction from admission CT perfusion (CTP) with nnU-Net, leak-free for the twin.

Inputs per patient (all ISLES'24 session 1, i.e. available at admission, all in NCCT space):
    channel 0  NCCT (raw HU; nnU-Net's own CT normalisation)
    channel 1-4  CTP maps CBF, CBV, MTT, Tmax  (each clipped to a window and scaled to 0..1, like the
                 ISLES'24 winners' "custom intensity windowing")
Label: final infarct from the follow-up MRI lesion mask (session 2, NCCT space).

Leakage control for the twin: nnU-Net's 5-fold training writes, for every patient, a prediction made
by the fold model that did NOT train on that patient (fold_k/validation). Only those out-of-fold
predictions are turned into the admission feature "predicted infarct volume", so no patient's
feature comes from a model that saw their own mask.

Steps (Windows PowerShell):
  1) python ctp_nnunet.py prepare --isles24 D:\\Rabia_phd\\train --nnunet D:\\nnunet_workspace
  2) run the nnU-Net commands that step 1 prints (GPU; hours per fold)
  3) python ctp_nnunet.py collect --isles24 D:\\Rabia_phd\\train --nnunet D:\\nnunet_workspace --out D:\\Rabia_phd\\outputs
     -> ctp_oof_predictions.csv (Dice, true and predicted volume per patient)
     -> ctp_oof_volumes.csv     (picked up by improve_v2.py as stage "1f Admission (clinical + CTP infarct)")

Install: pip install nnunetv2 nibabel pandas scipy
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

DATASET_ID = 4
DATASET_NAME = f"Dataset{DATASET_ID:03d}_ISLES24_CTP"
MAPS = ["cbf", "cbv", "mtt", "tmax"]


def first(folder, patterns):
    folder = Path(folder)
    if not folder.exists():
        return None
    for p in patterns:
        hits = sorted(folder.glob(p))
        if hits:
            return hits[0]
    return None


def case_files(root, sid):
    ncct = first(root / "raw_data" / sid / "ses-01", [f"{sid}_ses-01_ncct.nii.gz", "*ncct*.nii.gz"])
    pm = root / "derivatives" / sid / "ses-01" / "perfusion-maps"
    maps = {m: first(pm, [f"*space-ncct*{m}*.nii.gz", f"*{m}*.nii.gz"]) for m in MAPS}
    msk = first(root / "derivatives" / sid / "ses-02", [f"{sid}_ses-02_lesion-msk.nii.gz", "*lesion*msk*.nii.gz"])
    return ncct, maps, msk


def load(p):
    img = nib.load(str(p))
    return np.asanyarray(img.dataobj).astype(np.float32), img


# ------------------------------------------------------------------ step 1
def prepare(a):
    root, ws = Path(a.isles24), Path(a.nnunet)
    subs = sorted(d.name for d in (root / "raw_data").iterdir() if d.is_dir() and d.name.startswith("sub-"))
    cases = []
    for sid in subs:
        ncct, maps, msk = case_files(root, sid)
        if ncct is None or msk is None or any(v is None for v in maps.values()):
            print("  skip (missing file)", sid); continue
        cases.append((sid, ncct, maps, msk))
    print(f"{len(cases)} of {len(subs)} patients have NCCT, all four CTP maps and a lesion mask")

    # windows: 1st-99th percentile of non-zero voxels over ALL patients (uses no labels)
    windows = {}
    for m in MAPS:
        vals = []
        for _, _, maps, _ in cases:
            v, _ = load(maps[m]); v = v[np.isfinite(v) & (v > 0)]
            if v.size:
                vals.append(np.random.RandomState(0).choice(v, min(20000, v.size), replace=False))
        allv = np.concatenate(vals)
        windows[m] = [float(np.percentile(allv, 1)), float(np.percentile(allv, 99))]
    print("CTP windows (1st-99th percentile):", {k: [round(x, 2) for x in v] for k, v in windows.items()})

    out = ws / "nnUNet_raw" / DATASET_NAME
    (out / "imagesTr").mkdir(parents=True, exist_ok=True); (out / "labelsTr").mkdir(parents=True, exist_ok=True)
    n = 0
    for sid, ncct, maps, msk in cases:
        nv, nimg = load(ncct)
        mv, mimg = load(msk)
        if mv.shape != nv.shape:
            print("  skip (mask not in NCCT space)", sid); continue
        arrays = []
        for m in MAPS:
            v, _ = load(maps[m])
            if v.shape != nv.shape:
                arrays = None; break
            lo, hi = windows[m]
            v = np.nan_to_num(v, nan=0.0, posinf=hi, neginf=lo)
            arrays.append(((np.clip(v, lo, hi) - lo) / (hi - lo)).astype(np.float32))
        if arrays is None:
            print("  skip (CTP map not in NCCT space)", sid); continue
        cid = sid.replace("sub-", "")
        nib.save(nimg, str(out / "imagesTr" / f"{cid}_0000.nii.gz"))
        for k, arr in enumerate(arrays, start=1):
            nib.save(nib.Nifti1Image(arr, nimg.affine, nimg.header), str(out / "imagesTr" / f"{cid}_{k:04d}.nii.gz"))
        lab = nib.Nifti1Image((mv > 0.5).astype(np.uint8), mimg.affine, mimg.header); lab.set_data_dtype(np.uint8)
        nib.save(lab, str(out / "labelsTr" / f"{cid}.nii.gz"))
        n += 1
    channels = {"0": "CT", "1": "noNorm", "2": "noNorm", "3": "noNorm", "4": "noNorm"}  # maps are already windowed
    json.dump({"channel_names": channels, "labels": {"background": 0, "lesion": 1}, "numTraining": n,
               "file_ending": ".nii.gz"}, open(out / "dataset.json", "w"), indent=2)
    json.dump(windows, open(out / "ctp_windows.json", "w"), indent=2)
    print(f"converted {n} patients -> {out}")
    raw, pre, res = ws / "nnUNet_raw", ws / "nnUNet_preprocessed", ws / "nnUNet_results"
    print(f"""
=====================================================================
NEXT (PowerShell, GPU):
  $env:nnUNet_raw = "{raw}"
  $env:nnUNet_preprocessed = "{pre}"
  $env:nnUNet_results = "{res}"
  nnUNetv2_plan_and_preprocess -d {DATASET_ID} --verify_dataset_integrity
  nnUNetv2_train {DATASET_ID} 3d_fullres 0
  nnUNetv2_train {DATASET_ID} 3d_fullres 1
  nnUNetv2_train {DATASET_ID} 3d_fullres 2
  nnUNetv2_train {DATASET_ID} 3d_fullres 3
  nnUNetv2_train {DATASET_ID} 3d_fullres 4
  #   short on time? add  -tr nnUNetTrainer_250epochs  to each line
  # all 5 folds are needed: every patient is predicted by the one fold that did not train on them
then:
  python ctp_nnunet.py collect --isles24 "{root}" --nnunet "{ws}" --out <your outputs folder>
=====================================================================""")


# ------------------------------------------------------------------ step 3
def dice(p, g):
    s = p.sum() + g.sum()
    return np.nan if s == 0 else 2.0 * np.logical_and(p, g).sum() / s


def collect(a):
    ws, out = Path(a.nnunet), Path(a.out)
    res = ws / "nnUNet_results" / DATASET_NAME
    pat = f"{a.trainer}__*__3d_fullres" if getattr(a, "trainer", None) else "*__3d_fullres"
    folds = sorted(res.glob(f"{pat}/fold_*/validation"))
    if not getattr(a, "trainer", None) and len({f.parent.parent.name for f in folds}) > 1:
        raise SystemExit("validation folders from more than one trainer found - pass --trainer, "
                         "e.g. --trainer nnUNetTrainer_100epochs_save2")
    if not folds:
        raise SystemExit(f"no fold_*/validation folders under {res} - train all 5 folds first")
    labels = ws / "nnUNet_raw" / DATASET_NAME / "labelsTr"
    rows = []
    for fd in folds:
        for p in sorted(fd.glob("*.nii.gz")):
            cid = p.name.replace(".nii.gz", "")
            g_path = labels / p.name
            if not g_path.exists():
                continue
            pimg, gimg = nib.load(str(p)), nib.load(str(g_path))
            pr, gt = np.asanyarray(pimg.dataobj) > 0, np.asanyarray(gimg.dataobj) > 0
            ml = float(np.prod(gimg.header.get_zooms()[:3])) / 1000.0
            rows.append(dict(subject_id="sub-" + cid, fold=fd.parent.name, dice=dice(pr, gt),
                             true_vol_ml=gt.sum() * ml, ctp_pred_vol_ml=pr.sum() * ml))
    r = pd.DataFrame(rows).drop_duplicates("subject_id")
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "ctp_oof_predictions.csv", index=False)
    r[["subject_id", "ctp_pred_vol_ml"]].to_csv(out / "ctp_oof_volumes.csv", index=False)
    from scipy.stats import spearmanr
    ok = r.dropna(subset=["dice"])
    print(f"out-of-fold CTP infarct prediction, n={len(r)} patients from {len(folds)} folds")
    print(f"  Dice mean {ok.dice.mean():.3f}, median {ok.dice.median():.3f}  (ISLES'24 winner on the hidden test set: 0.285)")
    print(f"  volume: Spearman rho {spearmanr(r.true_vol_ml, r.ctp_pred_vol_ml)[0]:.3f}, "
          f"median absolute difference {(r.ctp_pred_vol_ml - r.true_vol_ml).abs().median():.1f} ml")
    print("saved", out / "ctp_oof_predictions.csv")
    print("saved", out / "ctp_oof_volumes.csv", "-> improve_v2.py adds stage '1f Admission (clinical + CTP infarct)'")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:   # VS Code "Run" button: pick the step automatically with Rabia's folders
        ws_default = Path(r"D:\nnunet_workspace")
        folds = list((ws_default / "nnUNet_results" / DATASET_NAME).glob("*__3d_fullres/fold_*/validation"))
        done = [f for f in folds if any(f.glob("*.nii.gz"))]
        if (ws_default / "nnUNet_raw" / DATASET_NAME / "dataset.json").exists() and len(done) < 5:
            raise SystemExit(f"CTP data is already prepared, and {len(done)} of 5 nnU-Net folds are finished.\n"
                             "Train the remaining folds first (nnUNetv2_train 4 3d_fullres <fold>), then run this again.")
        sys.argv += (["collect", "--isles24", r"D:\Rabia_phd\train", "--nnunet", str(ws_default), "--out", r"D:\Rabia_phd\outputs"]
                     if len(done) >= 5 else ["prepare", "--isles24", r"D:\Rabia_phd\train", "--nnunet", str(ws_default)])
        print("no arguments given -> running:", " ".join(sys.argv[1:]))
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare"); p1.add_argument("--isles24", required=True); p1.add_argument("--nnunet", required=True)
    p2 = sub.add_parser("collect"); p2.add_argument("--isles24", required=True); p2.add_argument("--nnunet", required=True)
    p2.add_argument("--out", required=True)
    p2.add_argument("--trainer", default=None, help="only use folds of this nnU-Net trainer")
    a = ap.parse_args()
    prepare(a) if a.cmd == "prepare" else collect(a)
