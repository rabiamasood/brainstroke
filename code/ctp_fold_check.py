"""
Check one CTP nnU-Net fold beyond the mean Dice: per-patient Dice, misses, and how well the predicted
infarct VOLUME tracks the true volume (the volume is what the twin uses as a feature, not the mask).

Run (Run button works, default fold 0):
    python ctp_fold_check.py            or   python ctp_fold_check.py --fold 1
Reads fold_N\\validation\\summary.json; voxel size comes from each reference mask header. CPU only.
"""
import argparse, json
from pathlib import Path
import numpy as np

RES = Path(r"D:\nnunet_workspace\nnUNet_results\Dataset004_ISLES24_CTP\nnUNetTrainer_100epochs_save2__nnUNetPlans__3d_fullres")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--res", type=Path, default=RES)
    a = ap.parse_args()
    f = a.res / f"fold_{a.fold}" / "validation" / "summary.json"
    if not f.is_file():
        raise SystemExit(f"Not found: {f}")
    s = json.load(open(f))
    try:
        import nibabel as nib
    except ImportError:
        nib = None
    rows, converted = [], 0
    for c in s["metric_per_case"]:
        m = c["metrics"].get("1") or next(iter(c["metrics"].values()))
        ml = 1.0
        if nib is not None and Path(c["reference_file"]).is_file():
            ml = float(np.prod(nib.load(c["reference_file"]).header.get_zooms()[:3])) / 1000.0
            converted += 1
        rows.append((Path(c["reference_file"]).name.split(".")[0], m["Dice"], m["n_ref"] * ml, m["n_pred"] * ml))
    name, dice, ref, pred = zip(*rows)
    dice, ref, pred = np.array(dice, float), np.array(ref), np.array(pred)
    dice = np.nan_to_num(dice, nan=0.0)
    unit = "mL" if converted == len(rows) else "voxels"
    if unit == "voxels":
        print("  (reference masks not found, so volumes are in voxels, not mL)")
    print(f"fold {a.fold}: {len(rows)} validation patients")
    print(f"  Dice  mean {dice.mean():.3f}  median {np.median(dice):.3f}  IQR {np.percentile(dice, 25):.3f}-{np.percentile(dice, 75):.3f}")
    print(f"  patients with Dice < 0.10: {(dice < 0.10).sum()}   Dice >= 0.50: {(dice >= 0.50).sum()}")
    print(f"  true volume median {np.median(ref):.1f} {unit}; predicted median {np.median(pred):.1f} {unit}")
    ok = ref > 0
    ratio = pred[ok] / ref[ok]
    print(f"  predicted / true volume: median {np.median(ratio):.2f}  (1 = unbiased, >1 = over-segments)")
    lr, lp = np.log1p(ref), np.log1p(pred)
    print(f"  volume agreement: Spearman {spearman(ref, pred):.2f}   Pearson on log(1+vol) {np.corrcoef(lr, lp)[0, 1]:.2f}")
    small = ref < np.median(ref)
    print(f"  Dice, small lesions (below median) {dice[small].mean():.3f} vs large {dice[~small].mean():.3f}")
    print("\n  patient            Dice   true    pred")
    for n, d, r, p in sorted(zip(name, dice, ref, pred), key=lambda t: t[2]):
        print(f"  {n:16s} {d:5.2f} {r:7.1f} {p:7.1f}")


if __name__ == "__main__":
    main()
