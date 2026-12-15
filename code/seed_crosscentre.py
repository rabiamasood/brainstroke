"""Seed check for the frozen cross-centre test (run after ct_seed_check.py).

ct_seed_check.py made one folder per NCCT projection under outputs\\seedcheck (original, seed_0 ... seed_9).
This script runs frozen_cross_centre.py once in each folder and summarises the centre-2 AUC per stage,
so the paper can say whether the NCCT result in the cross-centre test depends on the random projection.

Run (from the folder that holds improve_v2.py and frozen_cross_centre.py):
    python seed_crosscentre.py D:\\Rabia_phd\\outputs\\seedcheck
Finished folders are skipped if you run it again.
"""
import os, subprocess, sys
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else r"D:\Rabia_phd\outputs\seedcheck"
here = os.path.dirname(os.path.abspath(__file__))
script = os.path.join(here, "frozen_cross_centre.py")
folders = ["original"] + [f"seed_{k}" for k in range(10)]
rows = []
for f in folders:
    d = os.path.join(root, f)
    res = os.path.join(d, "cross_centre_frozen_results.csv")
    if not os.path.isfile(os.path.join(d, "fused_clinical_ct.csv")):
        print("skip (no data):", d); continue
    if not os.path.isfile(res):
        print(f"\n=== {f}", flush=True)
        subprocess.run([sys.executable, script, d], check=True)
    r = pd.read_csv(res)
    for _, x in r.iterrows():
        rows.append(dict(variant=f, stage=x["stage"].split()[0], c1_nested=x["internal_centre1_nested_auc"],
                         c2_auc=x["external_centre2_auc"], ci=f"{x['ci_low']:.2f}-{x['ci_high']:.2f}",
                         poor=x["poor_detected"], acc=x["external_accuracy"]))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(root, "seed_crosscentre_summary.csv"), index=False)
print("\n" + S.pivot(index="variant", columns="stage", values="c2_auc").to_string())
seeds = S[S["variant"].str.startswith("seed")]
print("\nCentre-2 AUC over the 10 seeded projections (mean, SD, range) per stage:")
for st, g in seeds.groupby("stage"):
    print(f"  stage {st}: {g.c2_auc.mean():.3f} +/- {g.c2_auc.std():.3f}  ({g.c2_auc.min():.3f}-{g.c2_auc.max():.3f})"
          f"   centre-1 nested {g.c1_nested.mean():.3f}")
print("saved", os.path.join(root, "seed_crosscentre_summary.csv"))
