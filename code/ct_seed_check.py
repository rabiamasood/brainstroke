"""
Seed check for the NCCT embedding (fixes the "no seed" problem in ct_embedding.py).

The 128 ct_emb_ columns in fused_clinical_ct.csv came from ImageNet ResNet50 features (2,048 per slice)
passed through an untrained nn.Linear(2048, 128) that was created WITHOUT a seed, so those exact weights
are lost. This script shows whether the paper's NCCT result depends on that one random draw:

  1. extract  - recomputes the 2,048 ResNet50 features of every patient exactly as ct_embedding.py did
                (5 central axial slices, window -100..90 HU, 224 x 224, 3 channels, ImageNet normalisation)
                and averages them over the 5 slices.  -> ct_features_2048.csv
                Because the projection is linear, "project each slice, then average" (old code) equals
                "average, then project" (here), so nothing changes by averaging first.
                Also checks that the new features match the ones behind the old embedding.
  2. run      - builds new embeddings with SEEDED projections (seeds 0..9 by default), plus the original
                embedding and the 2,048 features with no projection, and runs improve_v2.py (nested CV,
                --tune, stage 1b) on each.  -> seedcheck/seedcheck_summary.csv

Nothing in D:\\Rabia_phd\\outputs is overwritten: every variant gets its own folder under outputs\\seedcheck.

Time: extract ~5 min on CPU; each seed ~3-5 min; the no-projection variant (2,048 columns) runs last and
takes ~30-40 min. Interrupted? Just run it again: finished variants are skipped.

Run (CPU is fine; the ISLES'22 training can keep the GPU):
    python ct_seed_check.py all --root D:\\Rabia_phd\\train --outputs D:\\Rabia_phd\\outputs
    python ct_seed_check.py run --outputs D:\\Rabia_phd\\outputs --centre 1     (centre 1 only, after "all")
Options: --seeds 0-9   --device cpu|cuda   --improve path\\to\\improve_v2.py (default: next to this script)
"""
import argparse, os, shutil, subprocess, sys, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=["extract", "run", "all"])
ap.add_argument("--root", default=r"D:\Rabia_phd\train", help="ISLES'24 train folder (raw_data, derivatives, phenotype)")
ap.add_argument("--outputs", default=r"D:\Rabia_phd\outputs", help="folder holding fused_clinical_ct.csv")
ap.add_argument("--seeds", default="0-9", help="e.g. 0-9 or 0,1,42")
ap.add_argument("--device", default="cpu")
ap.add_argument("--improve", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve_v2.py"))
ap.add_argument("--centre", default=None, help="pass --centre to improve_v2.py (e.g. 1)")
ap.add_argument("--no-pretrained", action="store_true", help="test only: random ResNet50 weights")
a = ap.parse_args()

FUSED = os.path.join(a.outputs, "fused_clinical_ct.csv")
FEATS = os.path.join(a.outputs, "ct_features_2048.csv")
SC_DIR = os.path.join(a.outputs, "seedcheck")
HU_WINDOW, IMG_SIZE, N_SLICES = (-100.0, 90.0), 224, 5          # as in config.py that made the fused CSV


def seeds():
    s = a.seeds.strip()
    if "-" in s and "," not in s:
        lo, hi = map(int, s.split("-")); return list(range(lo, hi + 1))
    return [int(x) for x in s.split(",")]


# ------------------------------------------------------------------ step 1: features
def find_ncct(sid):
    from pathlib import Path
    raw = Path(a.root) / "raw_data" / sid
    for pat in (f"ses-01/{sid}_ses-01_ncct.nii.gz", "ses-01/*ncct*.nii.gz", "**/*ncct*.nii.gz"):
        m = sorted(raw.glob(pat))
        if m: return m[0]
    return None


def load_slices(path):
    """Copy of ct_embedding._load_ncct_slices + _resize_slices (same slices, window and resize)."""
    import nibabel as nib
    from scipy.ndimage import zoom
    vol = nib.load(str(path)).get_fdata(dtype=np.float32)
    z = vol.shape[2]; c = z // 2; h = N_SLICES // 2
    idx = np.clip(np.arange(c - h, c - h + N_SLICES), 0, z - 1)
    lo, hi = HU_WINDOW
    out = []
    for k in idx:
        sl = np.rot90(vol[:, :, k])
        sl = (np.clip(sl, lo, hi) - lo) / (hi - lo + 1e-8)
        out.append(zoom(sl, (IMG_SIZE / sl.shape[0], IMG_SIZE / sl.shape[1]), order=1).astype(np.float32))
    return np.stack(out)


def extract():
    import torch, torch.nn as nn
    from torchvision import models, transforms
    df = pd.read_csv(FUSED)
    sids = df["subject_id"].tolist()
    w = None if a.no_pretrained else models.ResNet50_Weights.IMAGENET1K_V2
    net = models.resnet50(weights=w)
    backbone = nn.Sequential(*list(net.children())[:-1]).eval().to(a.device)
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    rows, missing, t0 = [], [], time.time()
    with torch.no_grad():
        for i, sid in enumerate(sids):
            p = find_ncct(sid)
            if p is None:
                missing.append(sid); continue
            sl = load_slices(p)
            x = torch.stack([norm(torch.from_numpy(s.copy()).unsqueeze(0).repeat(3, 1, 1)) for s in sl]).to(a.device)
            f = backbone(x).flatten(1).cpu().numpy()            # 5 x 2048
            rows.append([sid] + f.mean(0).tolist())
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(sids)} patients ({time.time() - t0:.0f} s)", flush=True)
    if missing:
        print(f"WARNING: no NCCT found for {len(missing)} patients, e.g. {missing[:5]} - check --root")
    F = pd.DataFrame(rows, columns=["subject_id"] + [f"f_{k}" for k in range(2048)])
    F.to_csv(FEATS, index=False)
    print(f"saved {FEATS}: {len(F)} patients x 2048 features")
    match_check(df, F)


def match_check(df, F):
    """The old embedding is a random linear projection of the old features: E = X W' + b. A random projection
    keeps the geometry of the data, so if the new features X are the same as the old ones, the patient-by-patient
    similarity matrix of the OLD embedding should match that of X as closely as a NEW random projection does."""
    import torch
    d = df.merge(F, on="subject_id")
    E = d[[c for c in d.columns if c.startswith("ct_emb_")]].values.astype(float)
    X = d[[c for c in F.columns if c.startswith("f_")]].values.astype(float)

    def gram_corr(A, B):
        A, B = A - A.mean(0), B - B.mean(0); GA, GB = A @ A.T, B @ B.T
        iu = np.triu_indices(len(A), 1)
        return np.corrcoef(GA[iu], GB[iu])[0, 1]

    ref = []
    for s in range(5):
        torch.manual_seed(1000 + s); lin = torch.nn.Linear(2048, 128)
        ref.append(gram_corr(X @ lin.weight.detach().numpy().T, X))
    r_old = gram_corr(E, X)
    print(f"\nMATCH CHECK (similarity between patients, 1 = identical geometry):")
    print(f"  old embedding vs new features:            {r_old:.3f}")
    print(f"  fresh random projection vs new features:  {np.mean(ref):.3f} (range {min(ref):.3f}-{max(ref):.3f})")
    if r_old >= min(ref) - 0.05:
        print("  -> MATCH: the new features are the same as the ones behind the paper's embedding.")
    else:
        print("  -> NO MATCH: the features differ (other slices, window, files or weights). Tell Claude before using the results.")


# ------------------------------------------------------------------ step 2: variants + improve_v2
def centre_auc(E, centre):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score, StratifiedKFold
    ok = ~np.isnan(centre)
    return cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
                           E[ok], (centre[ok] == centre[ok].min()).astype(int), scoring="roc_auc",
                           cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()


def run():
    import torch, torch.nn as nn
    if not os.path.isfile(FEATS):
        sys.exit(f"{FEATS} not found - run the extract step first")
    if not os.path.isfile(a.improve):
        sys.exit(f"improve_v2.py not found at {a.improve} - pass --improve")
    df = pd.read_csv(FUSED)
    F = pd.read_csv(FEATS)
    old_cols = [c for c in df.columns if c.startswith("ct_emb_")]
    base = df.drop(columns=old_cols)
    d = base[["subject_id"]].merge(F, on="subject_id", how="left")
    X = d[[c for c in F.columns if c.startswith("f_")]].values.astype(np.float32)

    variants = {"original (paper)": df[old_cols].values}
    for s in seeds():
        torch.manual_seed(s)
        lin = nn.Linear(2048, 128)                              # same layer and default initialisation as before
        W, b = lin.weight.detach().numpy(), lin.bias.detach().numpy()
        variants[f"seed {s}"] = X @ W.T + b
    variants["no projection (2,048 features)"] = X

    tag = f"_centre{a.centre}" if a.centre else ""
    rows = []
    for name, E in variants.items():
        folder = os.path.join(SC_DIR, name.split(" (")[0].replace(" ", "_"))
        os.makedirs(folder, exist_ok=True)
        res = os.path.join(folder, f"improve_v2_results{tag}_only-1b.csv")
        if not os.path.isfile(res):
            out = base.copy()
            out = pd.concat([out, pd.DataFrame(E, columns=[f"ct_emb_{k}" for k in range(E.shape[1])])], axis=1)
            out.to_csv(os.path.join(folder, "fused_clinical_ct.csv"), index=False)
            cmd = [sys.executable, a.improve, folder, "--nested-only", "--tune", "--only", "1b"]
            if a.centre: cmd += ["--centre", a.centre]
            print(f"\n=== {name}: {' '.join(cmd[1:])}", flush=True)
            subprocess.run(cmd, check=True)
        else:
            print(f"\n=== {name}: already done ({res})")
        r = pd.read_csv(res)
        r = r[(r["part"] == "B_nested") & r["stage"].str.startswith("1b")].iloc[0]
        ca = centre_auc(E, df["Center"].values.astype(float)) if not a.centre else np.nan
        rows.append(dict(variant=name, nested_auc=r["auc"], auc_sd=r["auc_sd"], acc_tuned=r["acc_tuned"],
                         poor_f1=r["poor_f1_prev"], centre_auc_raw=round(ca, 3)))
        print(f"    nested AUC {r['auc']:.3f} (SD {r['auc_sd']:.3f})  centre AUC from raw embedding {ca:.3f}", flush=True)

    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(SC_DIR, f"seedcheck_summary{tag}.csv"), index=False)
    print("\n" + S.to_string(index=False))
    sd = S[S["variant"].str.startswith("seed")]["nested_auc"]
    print(f"\nSeeded projections ({len(sd)} seeds): nested AUC mean {sd.mean():.3f}, SD {sd.std():.3f}, "
          f"range {sd.min():.3f}-{sd.max():.3f}")
    print(f"Paper (unseeded) value: {S.iloc[0]['nested_auc']:.3f}; clinical data alone (paper): 0.759")
    print(f"saved {os.path.join(SC_DIR, f'seedcheck_summary{tag}.csv')}")


if a.step in ("extract", "all"):
    extract()
if a.step in ("run", "all"):
    run()
