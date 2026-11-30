"""
ISLES'24 90-day mRS pipeline: CT-only, clinical-only and fusion on IDENTICAL cross-validation folds.

Input: manifest.csv from build_manifest.py (columns: patient_id, mri_path, label, <clinical columns>).
       label 1 = poor outcome (mRS 3-6), 0 = good (mRS 0-2).

Step 1 - extract one embedding per patient with a frozen pretrained ViT (GPU machine):
    python isles24_pipeline.py extract --manifest manifest_ct.csv --out embeddings.csv
    # optional: stack NCCT + perfusion maps as the 3 channels (add path columns to the manifest first)
    python isles24_pipeline.py extract --manifest manifest_ct.csv --img_cols mri_path tmax_path cbf_path --out embeddings_perf.csv

Step 2 - evaluate (CPU is fine):
    python isles24_pipeline.py evaluate --manifest manifest_ct.csv --embeddings embeddings.csv \
        --drop_cols "NIHSS 24h" "mRS discharge" final_infarct_volume_ml --nihss_col "NIHSS at admission"

The extractor STOPS with an error if any image cannot be read, an embedding contains NaN,
or the embeddings are (nearly) identical across patients (the earlier fused CSV had 128 all-zero columns).
Install: pip install torch timm nibabel scipy scikit-learn pandas numpy
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["extract", "evaluate"])
p.add_argument("--manifest", required=True)
p.add_argument("--out", default="embeddings.csv")
p.add_argument("--embeddings", default="embeddings.csv")
p.add_argument("--img_cols", nargs="+", default=["mri_path"], help="1 column (replicated to 3 channels) or 3 columns (stacked as channels)")
p.add_argument("--ct_window", type=float, nargs=2, default=[0.0, 80.0], metavar=("LO", "HI"),
               help="HU brain window applied to volumes that look like Hounsfield units (min < -200). Check your NCCT really is in HU.")
p.add_argument("--n_slices", type=int, default=16)
p.add_argument("--img_size", type=int, default=224)
p.add_argument("--backbone", default="vit_small_patch16_224")
p.add_argument("--weights_path", default=None, help="local .pth/.safetensors weights if the GPU machine has no internet")
p.add_argument("--no_pretrained", action="store_true", help="smoke test only: random weights")
p.add_argument("--batch", type=int, default=32)
p.add_argument("--drop_cols", nargs="*", default=[], help="clinical columns to exclude (post-treatment / leaking)")
p.add_argument("--nihss_col", default=None, help="admission NIHSS column, for an NIHSS-only reference model")
p.add_argument("--pca", type=int, default=20)
p.add_argument("--folds", type=int, default=5)
p.add_argument("--repeats", type=int, default=10)
p.add_argument("--seed", type=int, default=42)
a = p.parse_args()

# ------------------------------------------------------------------ preprocessing (numpy only)
def load_slices(path, n_slices, size):
    import nibabel as nib
    from scipy.ndimage import zoom
    vol = nib.as_closest_canonical(nib.load(path)).get_fdata().astype(np.float32)
    if vol.ndim == 4:
        vol = vol[..., 0]
    if not np.isfinite(vol).all():
        raise ValueError("non-finite values in volume")
    lo, hi = np.percentile(vol, [0.5, 99.5])
    if hi <= lo:
        raise ValueError("constant volume (all voxels equal)")
    clipped = np.clip(vol, lo, hi)
    mask = clipped > (lo + 0.25 * (hi - lo))                   # crude foreground (works for HU CT and MRI)
    if mask.sum() < 1000:
        raise ValueError("almost no foreground voxels")
    if lo < -200 and a.ct_window:                              # looks like Hounsfield units -> standard brain window
        w0, w1 = a.ct_window
        vol = (np.clip(vol, w0, w1) - w0) / (w1 - w0) * 4.0 - 2.0          # maps window to [-2, 2]
    else:                                                      # MRI / perfusion maps: z-score inside the foreground
        vol = np.clip((clipped - clipped[mask].mean()) / (clipped[mask].std() + 1e-6), -3, 3)
    frac = mask.reshape(-1, mask.shape[2]).mean(0)
    idx = np.where(frac > 0.05)[0]
    if idx.size == 0:
        raise ValueError("no slice contains enough brain")
    pick = idx[np.linspace(0, idx.size - 1, n_slices).round().astype(int)]
    out = np.stack([zoom(vol[:, :, k], (size / vol.shape[0], size / vol.shape[1]), order=1) for k in pick])
    return out.astype(np.float32)                              # K, size, size

def patient_tensor(row, cols, n_slices, size):
    chans = [load_slices(row[c], n_slices, size) for c in cols]
    if len(chans) == 1:
        chans = chans * 3
    if len(chans) != 3:
        raise ValueError("--img_cols must have 1 or 3 columns")
    return np.stack(chans, axis=1)                             # K, 3, H, W

# ------------------------------------------------------------------ extract
def run_extract():
    import torch, timm
    man = pd.read_csv(a.manifest)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev} | patients={len(man)} | backbone={a.backbone} | pretrained={not a.no_pretrained}")
    model = timm.create_model(a.backbone, pretrained=(not a.no_pretrained and a.weights_path is None), num_classes=0)
    if a.weights_path:
        sd = torch.load(a.weights_path, map_location="cpu")
        print("loaded local weights:", model.load_state_dict(sd, strict=False))
    model.eval().to(dev)
    embs, bad = [], []
    for i, row in man.iterrows():
        try:
            x = torch.from_numpy(patient_tensor(row, a.img_cols, a.n_slices, a.img_size))
            with torch.no_grad():
                z = torch.cat([model(x[j:j + a.batch].to(dev)).float().cpu() for j in range(0, len(x), a.batch)])
            embs.append(z.mean(0).numpy())
        except Exception as e:
            bad.append((row["patient_id"], f"{type(e).__name__}: {e}"))
            embs.append(None)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(man)}")
    if bad:
        print(f"\nFAILED on {len(bad)} patients:")
        for pid, msg in bad[:20]: print("  ", pid, msg)
        sys.exit("Stopping: fix the failed images (nothing was saved).")
    E = np.vstack(embs)
    if not np.isfinite(E).all():
        sys.exit("Stopping: embeddings contain NaN/inf.")
    sd_cols = E.std(0)
    if (E == 0).all() or sd_cols.mean() < 1e-6 or len(np.unique(E.round(5), axis=0)) < max(2, int(0.9 * len(E))):
        sys.exit("Stopping: embeddings are constant or duplicated across patients - the images were not really read.")
    df = pd.DataFrame(E, columns=[f"emb_{k}" for k in range(E.shape[1])])
    df.insert(0, "patient_id", man["patient_id"].values)
    df.to_csv(a.out, index=False)
    print(f"saved {a.out}: {E.shape[0]} patients x {E.shape[1]} dims; mean per-dim std across patients = {sd_cols.mean():.4f}")

# ------------------------------------------------------------------ evaluate
def run_evaluate():
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

    man = pd.read_csv(a.manifest)
    emb = pd.read_csv(a.embeddings)
    d = man.merge(emb, on="patient_id", how="inner")
    print(f"manifest {len(man)} | embeddings {len(emb)} | matched {len(d)}")
    if len(d) < len(man):
        print(f"WARNING: {len(man)-len(d)} patients have no embedding and are dropped")
    y = d["label"].astype(int).values
    ecols = [c for c in d.columns if c.startswith("emb_")]
    E = d[ecols].values.astype(float)
    if np.allclose(E.std(0), 0):
        sys.exit("Embeddings are constant - stop and re-extract.")
    skip = {"patient_id", "mri_path", "label"} | set(a.drop_cols) | set(ecols)
    cl_cols = [c for c in man.columns if c not in skip and not str(c).endswith("_path")]
    C = d[cl_cols].copy()
    num = [c for c in cl_cols if pd.api.types.is_numeric_dtype(C[c])]
    cat = [c for c in cl_cols if c not in num]
    C = C.replace([np.inf, -np.inf], np.nan)
    allnan = [c for c in cl_cols if C[c].isna().all()]
    num = [c for c in num if c not in allnan]; cat = [c for c in cat if c not in allnan]
    print(f"patients={len(d)} | poor outcome={y.sum()} ({y.mean():.0%}) | clinical features used ({len(num)+len(cat)}): {num+cat}")
    print(f"excluded by --drop_cols: {a.drop_cols}")

    def clin_pre(cols_num, cols_cat):
        t = []
        if cols_num: t.append(("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), cols_num))
        if cols_cat: t.append(("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                                              ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cols_cat))
        return ColumnTransformer(t)

    LR = lambda c: LogisticRegression(class_weight="balanced", C=c, max_iter=3000)
    ct_idx = list(range(E.shape[1]))
    Xall = pd.concat([C.reset_index(drop=True), pd.DataFrame(E, columns=ecols)], axis=1)

    def ct_block():  # standardise + PCA fitted inside the training fold
        return Pipeline([("s", StandardScaler()), ("p", PCA(n_components=a.pca, random_state=a.seed))])

    def make(kind, shuffled=False):
        if kind == "clin":
            return Pipeline([("p", ColumnTransformer([("c", clin_pre(num, cat), num + cat)])), ("m", LR(0.5))])
        if kind == "nihss":
            return Pipeline([("p", ColumnTransformer([("c", clin_pre([a.nihss_col], []), [a.nihss_col])])), ("m", LR(1.0))])
        if kind == "ct":
            return Pipeline([("p", ColumnTransformer([("e", ct_block(), ecols)])), ("m", LR(0.05))])
        if kind == "early":
            return Pipeline([("p", ColumnTransformer([("c", clin_pre(num, cat), num + cat), ("e", ct_block(), ecols)])), ("m", LR(0.1))])

    res = {k: [] for k in ["Clinical only", "CT only", "Early fusion", "Late fusion (mean of probs)", "Fusion, CT shuffled (control)"]
           + (["NIHSS only (reference)"] if a.nihss_col else []) + ["Majority class"]}
    rng = np.random.RandomState(a.seed)
    cv = RepeatedStratifiedKFold(n_splits=a.folds, n_repeats=a.repeats, random_state=a.seed)
    stats = {k: {"auc": [], "pr": [], "sens": [], "spec": []} for k in res}
    def add(k, yt, pr):
        pred = (pr >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        stats[k]["auc"].append(roc_auc_score(yt, pr) if len(set(yt)) > 1 else np.nan)
        stats[k]["pr"].append(average_precision_score(yt, pr))
        stats[k]["sens"].append(tp / max(tp + fn, 1)); stats[k]["spec"].append(tn / max(tn + fp, 1))
    for tr, te in cv.split(Xall, y):
        Xtr, Xte, ytr, yte = Xall.iloc[tr], Xall.iloc[te], y[tr], y[te]
        pc = make("clin").fit(Xtr, ytr).predict_proba(Xte)[:, 1]; add("Clinical only", yte, pc)
        pe = make("ct").fit(Xtr, ytr).predict_proba(Xte)[:, 1]; add("CT only", yte, pe)
        pf = make("early").fit(Xtr, ytr).predict_proba(Xte)[:, 1]; add("Early fusion", yte, pf)
        add("Late fusion (mean of probs)", yte, (pc + pe) / 2)
        Xs = Xtr.copy(); Xs[ecols] = Xtr[ecols].values[rng.permutation(len(Xtr))]      # shuffle CT embeddings among training patients
        ps = make("early").fit(Xs, ytr).predict_proba(Xte)[:, 1]; add("Fusion, CT shuffled (control)", yte, ps)
        if a.nihss_col: add("NIHSS only (reference)", yte, make("nihss").fit(Xtr, ytr).predict_proba(Xte)[:, 1])
        add("Majority class", yte, np.full(len(yte), ytr.mean()))
    rows = []
    for k, s in stats.items():
        f = lambda v: f"{np.nanmean(v):.3f} +/- {np.nanstd(v):.3f}"
        rows.append({"model": k, "AUC": f(s["auc"]), "PR-AUC": f(s["pr"]), "sensitivity": f(s["sens"]), "specificity": f(s["spec"])})
    out = pd.DataFrame(rows)
    print(f"\n{a.folds}-fold x {a.repeats} repeats, same folds for every model (mean +/- std over {a.folds*a.repeats} folds). PR-AUC of a random model = {y.mean():.3f}\n")
    print(out.to_string(index=False))
    for a_, b_ in [("Early fusion", "Clinical only"), ("Late fusion (mean of probs)", "Clinical only"), ("Early fusion", "CT only")]:
        diff = np.array(stats[a_]["auc"]) - np.array(stats[b_]["auc"])
        print(f"AUC difference {a_} - {b_}: mean {np.nanmean(diff):+.3f}, fusion better in {np.nanmean(diff > 0):.0%} of folds "
              f"(folds overlap, so treat as descriptive, not a significance test)")
    out.to_csv("isles24_cv_results.csv", index=False)
    print("\nsaved isles24_cv_results.csv")

run_extract() if a.mode == "extract" else run_evaluate()
