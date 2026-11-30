"""Extract admission-time perfusion features from ISLES'24 CTP maps (no training needed).

Usage:
    python perfusion_features.py --root D:\\Rabia\\train --out D:\\Rabia\\outputs\\perfusion_features.csv

Features per patient (all from ses-01, i.e. available at admission):
    tmax6_ml      hypoperfused tissue, Tmax > 6 s  (penumbra + core)
    tmax10_ml     severely hypoperfused tissue, Tmax > 10 s
    hir           hypoperfusion intensity ratio = tmax10 / tmax6 (collateral marker; high = poor collaterals)
    core_ml       ischemic core, relative CBF < 30% of the healthy hemisphere
    penumbra_ml   tmax6_ml - core_ml (salvageable tissue; also called mismatch volume)
    mismatch_ratio tmax6_ml / core_ml
    left_side     1 if the hypoperfusion is mostly in the left hemisphere (image-x lower half; check orientation)
    cbv_index     mean CBV inside Tmax>6 / mean CBV in healthy hemisphere
    occlusion_ml  volume of the CTA vessel-occlusion (lvo) mask; empty if the mask file is missing

Notes:
  - Thresholds follow common clinical software conventions (Tmax>6 s, rCBF<30%). Report them in the methods.
  - Hemisphere split uses the image x-midline in NCCT space. Check 3-4 cases visually; if your
    images are not centred, replace `midline` with a registered atlas midline.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib


def first(base, patterns):
    if not base.exists():
        return None
    for p in patterns:
        hits = sorted(base.glob(p))
        if hits:
            return hits[0]
    return None


def find_map(root, sid, name):
    pats = [f"ses-01/perfusion-maps/*space-ncct*{name}*.nii.gz", f"ses-01/perfusion-maps/*{name}*.nii.gz",
            f"**/*{name}*.nii.gz"]
    return first(root / "derivatives" / sid, pats) or first(root / "raw_data" / sid, pats)


def find_occlusion(root, sid):
    # ISLES'24 ships two CTA masks: lvo (vessel occlusion) and cow (Circle of Willis anatomy).
    # Only the lvo mask is wanted; never fall back to a generic *msk* pattern that could pick cow.
    return first(root / "derivatives" / sid, ["ses-01/*lvo*msk*.nii.gz", "**/*lvo*msk*.nii.gz",
                                               "ses-01/*occlusion*.nii.gz", "**/*lvo*.nii.gz"])


def load(p):
    img = nib.load(str(p))
    return np.asanyarray(img.get_fdata(), dtype=np.float32), float(np.prod(img.header.get_zooms()[:3])) / 1000.0


def features(root, sid):
    out = {"subject_id": sid}
    p_tmax, p_cbf, p_cbv = find_map(root, sid, "tmax"), find_map(root, sid, "cbf"), find_map(root, sid, "cbv")
    if p_tmax is None:
        return out
    tmax, ml = load(p_tmax)
    brain = np.isfinite(tmax) & (tmax > 0)
    t6, t10 = brain & (tmax > 6), brain & (tmax > 10)
    out["tmax6_ml"] = t6.sum() * ml
    out["tmax10_ml"] = t10.sum() * ml
    out["hir"] = out["tmax10_ml"] / out["tmax6_ml"] if out["tmax6_ml"] > 0 else 0.0

    midline = tmax.shape[0] // 2
    left = t6[:midline].sum(); right = t6[midline:].sum()
    out["left_side"] = float(left >= right)
    healthy = np.zeros_like(brain);
    if left >= right:
        healthy[midline:] = brain[midline:]
    else:
        healthy[:midline] = brain[:midline]
    healthy &= (tmax < 4)

    if p_cbf is not None:
        cbf, _ = load(p_cbf)
        if cbf.shape == tmax.shape and healthy.sum() > 100:
            ref = np.median(cbf[healthy & (cbf > 0)])
            core = brain & (cbf > 0) & (cbf < 0.30 * ref) & t6     # low flow inside the hypoperfused area
            out["core_ml"] = core.sum() * ml
            out["penumbra_ml"] = max(out["tmax6_ml"] - out["core_ml"], 0.0)
            out["mismatch_ratio"] = out["tmax6_ml"] / out["core_ml"] if out["core_ml"] > 0 else out["tmax6_ml"]
    if p_cbv is not None:
        cbv, _ = load(p_cbv)
        if cbv.shape == tmax.shape and healthy.sum() > 100 and t6.sum() > 0:
            ref = np.mean(cbv[healthy & (cbv > 0)])
            out["cbv_index"] = float(np.mean(cbv[t6]) / ref) if ref > 0 else np.nan

    p_occ = find_occlusion(root, sid)
    if p_occ is not None:
        occ, occ_ml = load(p_occ)
        out["occlusion_ml"] = float((occ > 0).sum() * occ_ml)
    else:
        out["occlusion_ml"] = np.nan   # missing file is NOT the same as "no occlusion"
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    # defaults = Rabia's folders, so the VS Code "Run" button also works
    ap.add_argument("--root", type=Path, default=Path(r"D:\Rabia_phd\train"))
    ap.add_argument("--out", type=Path, default=Path(r"D:\Rabia_phd\outputs\perfusion_features.csv"))
    a = ap.parse_args()
    print("ISLES'24 folder:", a.root, "| output:", a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    subs = sorted(d.name for d in (a.root / "raw_data").iterdir() if d.is_dir() and d.name.startswith("sub-"))
    rows = []
    for i, s in enumerate(subs, 1):
        try:
            rows.append(features(a.root, s))
        except Exception as e:
            print("  failed", s, type(e).__name__, e); rows.append({"subject_id": s})
        if i % 10 == 0:
            print(f"{i}/{len(subs)}")
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    for c in ["tmax6_ml", "core_ml", "penumbra_ml", "hir", "occlusion_ml"]:
        n = int(df[c].notna().sum()) if c in df else 0
        print(f"  {c:13s} available for {n} of {len(df)} patients")
    print(df.describe().T[["count", "mean", "50%"]].round(2).to_string())
    print("saved", a.out)
